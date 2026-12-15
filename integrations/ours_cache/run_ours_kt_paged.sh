#!/usr/bin/env bash
# Matched serving harness for ours, KT, and paged on the 12-layer fixtures.
set -euo pipefail

: "${MICRO_DELIVERY_ROOT:?path to delivered SGLang integration}"
: "${MICRO_PY:?Python with SGLang and KT}"
: "${MICRO_OURS_MODEL:?trained A/B model export}"
: "${MICRO_PAGED_MODEL:?native MoE execution fixture}"
: "${MICRO_KT_MODEL:?KT-compatible native MoE execution fixture}"
: "${MICRO_HOT_LAYOUT:?ours GPU resident candidate layout}"
: "${MICRO_KT_PROFILE:?KT expert placement profile}"
: "${MICRO_PROMPTS:?fixed token ID matrix}"
: "${MICRO_BENCH_OUTPUT:?fresh output directory}"

ROOT="$MICRO_DELIVERY_ROOT/fused_load_integration"
OUT="$MICRO_BENCH_OUTPUT"
PORT="${MICRO_PORT:-31358}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_micro
export MICRO_RESEARCH_SOURCE="${MICRO_RESEARCH_SOURCE:-$MICRO_DELIVERY_ROOT/ab_swiglu_src}"
export MICRO_PAGED_SGLANG_ROOT="${MICRO_PAGED_SGLANG_ROOT:-/home/qinzy/baselines/sglang_paged_20261207}"
export MICRO_SGLANG_POLICY=mapped-hot-fused-input
export MICRO_AB_HOST_CANDIDATE_LOAD=1 MICRO_AB_SHARED_STAGING=4
export MICRO_AB_SHARED_PREFILL=1 MICRO_AB_PREFILL_TILE=16
export MICRO_AB_GROUPED_PREFILL=1 MICRO_AB_FUSED_INITIAL_LOAD=1
export MICRO_AB_EMPTY_CACHE_AFTER_LOAD=1 MICRO_AB_TRITON_DECODE_MV=1
export MICRO_AB_FUSED_DECODE_ROUTER=1 MICRO_AB_FUSED_DECODE_EXCHANGE=1
export MICRO_PAGED_UPSTREAM_HOST_WAVES=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++-12}"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 OMP_NUM_THREADS=1

active=
stop_server() {
    if [[ -n "$active" ]]; then
        kill "$active" 2>/dev/null || true
        wait "$active" 2>/dev/null || true
        active=
    fi
}
trap stop_server EXIT
trap 'exit 143' TERM INT

check_gpu() {
    local pids
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z "$pids" ]] || { echo "GPU busy: $pids" >&2; return 75; }
}

wait_gpu() {
    for ((attempt=0; attempt<80; attempt++)); do
        if check_gpu >/dev/null 2>&1; then return 0; fi
        sleep 0.25
    done
    check_gpu
}

read -r -a variants <<< "${MICRO_VARIANTS:-ours paged kt kt_repeat paged_repeat ours_repeat}"
for variant in "${variants[@]}"; do
    check_gpu
    model="$MICRO_OURS_MODEL"
    slots=0
    extra=()
    case "$variant" in
        ours*) ;;
        paged*) model="$MICRO_PAGED_MODEL"; slots="${MICRO_PAGED_SLOTS:-6}" ;;
        kt*)
            model="$MICRO_KT_MODEL"
            extra=(--kt-weight-path "$MICRO_KT_MODEL" --kt-method BF16
                   --kt-num-gpu-experts "${MICRO_KT_GPU_EXPERTS:-5}"
                   --kt-cpuinfer 32 --kt-threadpool-count 2
                   --kt-expert-placement-strategy frequency
                   --init-expert-location "$MICRO_KT_PROFILE")
            ;;
        *) echo "Unknown variant: $variant" >&2; exit 2 ;;
    esac
    MICRO_NATIVE_PAGE_SLOTS="$slots" "$MICRO_PY" -m sglang.launch_server \
        --model-path "$model" "${extra[@]}" \
        --skip-tokenizer-init --dtype bfloat16 --mem-fraction-static 0.2 \
        --max-total-tokens 8192 --max-running-requests 4 --disable-radix-cache \
        --disable-cuda-graph --stream-interval 1 --moe-runner-backend triton \
        --host 127.0.0.1 --port "$PORT" >"$OUT/${variant}_server.log" 2>&1 &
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
    if ((ready == 0)); then
        tail -35 "$OUT/${variant}_server.log" >&2
        exit 1
    fi
    for length in ${MICRO_PROMPT_LENGTHS:-128 256}; do
        for batch in ${MICRO_BATCH_SIZES:-1 4}; do
            "$MICRO_PY" "$ROOT/sglang_micro/bench_ids.py" \
                --url "http://127.0.0.1:$PORT" --prompts "$MICRO_PROMPTS" \
                --prompt-len "$length" --batch "$batch" \
                --rounds "${MICRO_ROUNDS:-5}" --tokens "${MICRO_NEW_TOKENS:-32}" \
                >"$OUT/${variant}_p${length}_b${batch}.jsonl"
        done
    done
    stop_server
    wait_gpu
done
touch "$OUT/done"
