#!/usr/bin/env bash
set -euo pipefail

# Three calendar-day replicates. The smoke mode runs one small case immediately.
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="${MICRO_V2_3DAY_OUT:-/home/qinzy/micro_v2_3day_20261202}"
PY="${MICRO_V2_PYTHON:-/home/qinzy/.conda/envs/kt/bin/python}"
MODEL="${MICRO_V2_MODEL:-/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite}"
SGLANG_PY="${MICRO_SGLANG_PY:-/home/qinzy/baselines/ktransformers/third_party/sglang/python}"
PORT="${MICRO_V2_PORT:-30123}"
MODE="${1:-full}"
mkdir -p "$OUT"
STATUS="$OUT/status.log"
SERVER_PID=""
TRACE_DIR=""
FAILED=0
DAY_FAILED=0

note() { echo "$(date -Is) $*" | tee -a "$STATUS"; }
gpu_busy() { [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; }
wait_idle() {
    while gpu_busy; do
        if (( $(date +%s) >= DEADLINE_EPOCH )); then
            note "DEADLINE_REACHED while waiting for GPU"
            return 1
        fi
        note "GPU_BUSY waiting 60s"
        sleep 60
    done
}
run_case() {
    local label="$1" log="$2" attempt
    shift 2
    for attempt in 1 2 3; do
        if "$@" > "$log" 2>&1; then return 0; fi
        note "RETRY label=$label attempt=$attempt log=$log"
        sleep 10
    done
    FAILED=1
    DAY_FAILED=1
    note "CASE_FAILED label=$label log=$log"
    return 1
}
stop_server() {
    if [[ -n "$SERVER_PID" ]]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
        for _ in $(seq 1 30); do gpu_busy || break; sleep 2; done
    fi
}
trap stop_server EXIT INT TERM

start_server() {
    local kind="$1" day="$2" trace_dir=""
    wait_idle
    if [[ "$kind" == trace ]]; then
        trace_dir="$OUT/day${day}/trace_worker/$(date +%Y%m%dT%H%M%S)"
        mkdir -p "$trace_dir"
        TRACE_DIR="$trace_dir"
        export MICRO_ROUTE_TRACE_DIR="$trace_dir"
        export PYTHONPATH="$ROOT/trace_bootstrap:$SGLANG_PY${PYTHONPATH:+:$PYTHONPATH}"
        extra=(--disable-cuda-graph)
    else
        unset MICRO_ROUTE_TRACE_DIR
        export PYTHONPATH="$SGLANG_PY${PYTHONPATH:+:$PYTHONPATH}"
        extra=(--cuda-graph-max-bs 16)
    fi
    note "SERVER_START day=$day kind=$kind"
    env SGLANG_APPLY_CONFIG_BACKUP=none CUDA_HOME=/usr/local/cuda-12.6 \
        CUDAHOSTCXX=/usr/bin/g++-12 PATH="/usr/local/cuda-12.6/bin:$PATH" \
        "$PY" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
        --tp 1 --context-length 2048 --mem-fraction-static 0.45 \
        --disable-radix-cache "${extra[@]}" --host 127.0.0.1 --port "$PORT" \
        > "$OUT/day${day}/server_${kind}.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 180); do
        if curl -fsS "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
            note "SERVER_READY day=$day kind=$kind pid=$SERVER_PID"
            return
        fi
        kill -0 "$SERVER_PID" 2>/dev/null || { note "SERVER_DIED day=$day kind=$kind"; return 1; }
        sleep 2
    done
    note "SERVER_TIMEOUT day=$day kind=$kind"
    return 1
}

cases() {
    if [[ "$MODE" == smoke ]]; then
        echo "diverse 4 short 8"
    else
        for kind in diverse correlated; do
            for batch in 1 4 8 16; do
                for length in short long; do
                    for tokens in 32 128; do
                        echo "$kind $batch $length $tokens"
                    done
                done
            done
        done
    fi
}

run_trace() {
    local day="$1" seed="$2" kind batch length tokens key target
    start_server trace "$day"
    while read -r kind batch length tokens; do
        key="${kind}_b${batch}_${length}_n${tokens}"
        target="$OUT/day${day}/cases/$key"
        [[ -f "$target/trace_summary.json" ]] && continue
        mkdir -p "$target"
        note "TRACE_BEGIN day=$day case=$key"
        if ! run_case "trace:$day:$key" "$target/trace_client.log" \
            "$PY" "$ROOT/three_day_workload.py" trace --trace-dir "$TRACE_DIR" \
            --output "$target" --kind "$kind" --batch "$batch" --length "$length" \
            --new-tokens "$tokens" --seed "$seed"; then continue; fi
        cp "$target/summary.json" "$target/trace_summary.json"
        note "TRACE_DONE day=$day case=$key"
    done < <(cases)
    stop_server
}

run_replay() {
    local day="$1" kind batch length tokens key target cap
    wait_idle
    while read -r kind batch length tokens; do
        key="${kind}_b${batch}_${length}_n${tokens}"
        target="$OUT/day${day}/cases/$key"
        [[ -f "$target/routes.jsonl" ]] || { note "REPLAY_SKIP missing_route day=$day case=$key"; continue; }
        for cap in 8 16 24; do
            [[ -f "$target/replay_${cap}g.json" ]] && continue
            note "REPLAY_BEGIN day=$day case=$key cap=$cap"
            if ! run_case "replay:$day:$key:$cap" "$target/replay_${cap}g.log" \
                "$PY" "$ROOT/replay_expert_cache.py" "$target/routes.jsonl" \
                --capacity-gib "$cap" --repeat 2 \
                --output "$target/replay_${cap}g.json"; then continue; fi
            note "REPLAY_DONE day=$day case=$key cap=$cap"
        done
    done < <(cases)
}

run_timing() {
    local day="$1" seed="$2" kind batch length tokens key target
    start_server timing "$day"
    while read -r kind batch length tokens; do
        key="${kind}_b${batch}_${length}_n${tokens}"
        target="$OUT/day${day}/cases/$key"
        [[ -f "$target/timing_summary.json" ]] && continue
        note "TIMING_BEGIN day=$day case=$key"
        if ! run_case "timing:$day:$key" "$target/timing_client.log" \
            "$PY" "$ROOT/three_day_workload.py" timing --output "$target" \
            --kind "$kind" --batch "$batch" --length "$length" \
            --new-tokens "$tokens" --seed "$seed" --rounds 3; then continue; fi
        cp "$target/summary.json" "$target/timing_summary.json"
        note "TIMING_DONE day=$day case=$key"
    done < <(cases)
    stop_server
}

if [[ -f "$OUT/start_epoch" ]]; then
    START_EPOCH="$(cat "$OUT/start_epoch")"
else
    START_EPOCH="$(date +%s)"
    echo "$START_EPOCH" > "$OUT/start_epoch"
fi
DEADLINE_EPOCH=$((START_EPOCH + 72 * 3600))
if [[ "$MODE" == smoke ]]; then days=(1); else days=(1 2 3); fi
for day in "${days[@]}"; do
    if [[ "$MODE" != smoke ]]; then
        target_epoch=$((START_EPOCH + (day - 1) * 86400))
        now="$(date +%s)"
        if (( now < target_epoch )); then
            note "DAY_WAIT day=$day seconds=$((target_epoch - now))"
            sleep "$((target_epoch - now))"
        fi
    fi
    mkdir -p "$OUT/day${day}"
    DAY_FAILED=0
    seed=$((20261202 + day - 1))
    note "DAY_START day=$day seed=$seed"
    run_trace "$day" "$seed"
    run_replay "$day"
    run_timing "$day" "$seed"
    if (( DAY_FAILED == 0 )); then
        touch "$OUT/day${day}/DONE"
        note "DAY_DONE day=$day"
    else
        note "DAY_COMPLETE_WITH_FAILURES day=$day"
    fi
done
if (( FAILED == 0 )); then note "FAMILY_DONE"; else note "FAMILY_DONE_WITH_FAILURES"; exit 1; fi
