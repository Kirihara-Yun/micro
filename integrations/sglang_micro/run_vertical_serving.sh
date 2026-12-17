#!/usr/bin/env bash
# Matched-control serving experiment for one fixed A/B hot layout.
set -euo pipefail

: "${MICRO_PY:?Python with SGLang and Torch}"
: "${MICRO_CONTROL_MODEL:?Exported ordinary A/B checkpoint}"
: "${MICRO_CARRY_MODEL:?Exported carried A/B checkpoint}"
: "${MICRO_CONTROL_CHECKPOINT:?Original A/B training checkpoint for parity}"
: "${MICRO_CARRY_CHECKPOINT:?Carried A/B training checkpoint for parity}"
: "${MICRO_CONTROL_LAYOUT:?Global-budget layout fitted for the control model}"
: "${MICRO_CARRY_LAYOUT:?Global-budget layout fitted for the carried model}"
: "${MICRO_PROMPTS:?Validation token matrix}"
: "${MICRO_BENCH_OUTPUT:?New output directory}"
: "${MICRO_RESEARCH_SOURCE:?A/B runtime source directory}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$MICRO_BENCH_OUTPUT"
PORT="${MICRO_PORT:-31370}"
ROUNDS="${MICRO_ROUNDS:-7}"
TOKENS="${MICRO_NEW_TOKENS:-32}"
PROMPT_LENGTHS="${MICRO_PROMPT_LENGTHS:-32 128 256}"
BATCH_SIZES="${MICRO_BATCH_SIZES:-1 4}"
ROW_OFFSET="${MICRO_BENCH_ROW_OFFSET:-32}"
mkdir -p "$OUT"
exec 8> "$OUT/serving.lock"
flock -n 8 || { echo "Another serving run owns $OUT" >&2; exit 73; }
if [[ -e "$OUT/done" ]]; then
    echo "Output already marked complete: $OUT" >&2
    exit 73
fi

export PYTHONPATH="$(dirname "$HERE")${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_micro
export MICRO_SGLANG_POLICY=mapped-hot-fused-input
export MICRO_AB_HOST_CANDIDATE_LOAD=1 MICRO_AB_FUSED_INITIAL_LOAD=1
export MICRO_AB_EMPTY_CACHE_AFTER_LOAD=1 MICRO_AB_SHARED_STAGING=4
export MICRO_AB_SHARED_PREFILL=1 MICRO_AB_GROUPED_PREFILL=1 MICRO_AB_PREFILL_TILE=16
export MICRO_AB_TRITON_DECODE_MV=1 MICRO_AB_FUSED_DECODE_ROUTER=1
export MICRO_AB_FUSED_DECODE_EXCHANGE=1 OMP_NUM_THREADS=1
"$MICRO_PY" "$HERE/check_vertical_budget.py" \
    "$MICRO_CONTROL_MODEL" "$MICRO_CARRY_MODEL" \
    "$MICRO_CONTROL_LAYOUT" "$MICRO_CARRY_LAYOUT" > "$OUT/budget.json"

active= sampler=
stop() {
    if [[ -n "$sampler" ]]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        sampler=
    fi
    if [[ -n "$active" ]]; then
        kill "$active" 2>/dev/null || true
        wait "$active" 2>/dev/null || true
        active=
    fi
}
trap stop EXIT
trap 'exit 143' TERM INT

check_idle_gpu() {
    local pids
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
    if [[ -n "$pids" ]]; then
        echo "GPU has active compute PIDs; serving run waits for an idle slot: $pids" >&2
        return 75
    fi
}

for variant in control carry_late carry_early carry_early_repeat carry_late_repeat control_repeat; do
    check_idle_gpu
    if curl -fsS --max-time 1 "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
        echo "Port $PORT already has a model server" >&2
        exit 73
    fi
    model="$MICRO_CONTROL_MODEL"
    checkpoint="$MICRO_CONTROL_CHECKPOINT"
    layout="$MICRO_CONTROL_LAYOUT"
    early=0
    if [[ "$variant" == carry* ]]; then
        model="$MICRO_CARRY_MODEL"
        checkpoint="$MICRO_CARRY_CHECKPOINT"
        layout="$MICRO_CARRY_LAYOUT"
    fi
    if [[ "$variant" == carry_early* ]]; then early=1; fi
    printf '%s\t%s\t%s\t%s\n' "$variant" "$model" "$layout" "$early" \
        >> "$OUT/settings.tsv"
    MICRO_HOT_LAYOUT="$layout" MICRO_VERTICAL_EARLY_PREFETCH="$early" \
    "$MICRO_PY" -m sglang.launch_server \
        --model-path "$model" --skip-tokenizer-init --dtype bfloat16 \
        --mem-fraction-static 0.2 --max-total-tokens 8192 \
        --disable-radix-cache --disable-cuda-graph --max-running-requests 4 \
        --stream-interval 1 --host 127.0.0.1 --port "$PORT" \
        > "$OUT/${variant}_server.log" 2>&1 &
    active=$!
    ready=0
    for ((attempt=0; attempt<120; attempt++)); do
        kill -0 "$active" 2>/dev/null || break
        if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 2
    done
    if (( ready == 0 )); then
        tail -40 "$OUT/${variant}_server.log" >&2
        exit 1
    fi
    if [[ "$variant" != *_repeat ]]; then
        "$MICRO_PY" "$HERE/../../experiments/vertical_ours/check_serving_parity.py" \
            --checkpoint "$checkpoint" --prompts "$MICRO_PROMPTS" \
            --url "http://127.0.0.1:$PORT" --row-offset "$ROW_OFFSET" --bf16 \
            > "$OUT/${variant}_parity.json"
    fi
    allowed_pids="$(nvidia-smi --query-compute-apps=pid \
        --format=csv,noheader,nounits | sort -u)"
    if [[ -z "$allowed_pids" ]]; then
        echo "No serving worker appeared in GPU process accounting" >&2
        exit 1
    fi
    nvidia-smi --query-compute-apps=pid,used_gpu_memory \
        --format=csv,noheader,nounits --loop-ms=100 \
        > "$OUT/${variant}_gpu_memory.csv" &
    sampler=$!
    for prompt in $PROMPT_LENGTHS; do
        for batch in $BATCH_SIZES; do
            "$MICRO_PY" "$HERE/bench_ids.py" \
                --url "http://127.0.0.1:$PORT" --prompts "$MICRO_PROMPTS" \
                --prompt-len "$prompt" --row-offset "$ROW_OFFSET" \
                --batch "$batch" --tokens "$TOKENS" \
                --rounds "$ROUNDS" \
                > "$OUT/${variant}_p${prompt}_b${batch}.jsonl"
        done
    done
    stop
    observed_pids="$(cut -d, -f1 "$OUT/${variant}_gpu_memory.csv" | tr -d ' ' | \
        grep -E '^[0-9]+$' | sort -u || true)"
    while read -r pid; do
        [[ -z "$pid" ]] && continue
        if ! grep -qx "$pid" <<< "$allowed_pids"; then
            echo "A second GPU process appeared during $variant: PID $pid" >&2
            exit 75
        fi
    done <<< "$observed_pids"
    for ((attempt=0; attempt<80; attempt++)); do
        if check_idle_gpu >/dev/null 2>&1; then break; fi
        sleep 0.25
    done
    check_idle_gpu
done

"$MICRO_PY" "$HERE/summarize_vertical_serving.py" "$OUT" \
    --rounds "$ROUNDS" --prompts $PROMPT_LENGTHS --batches $BATCH_SIZES \
    > "$OUT/summary.json"
touch "$OUT/done"
