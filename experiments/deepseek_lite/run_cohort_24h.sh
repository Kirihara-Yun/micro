#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="${MICRO_COHORT_OUT:-/home/qinzy/micro_v2_cohort_24h_20261204}"
PY="${MICRO_COHORT_PYTHON:-/home/qinzy/.conda/envs/kt/bin/python}"
MODEL="${MICRO_COHORT_MODEL:-/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite}"
SGLANG_PY="${MICRO_SGLANG_PY:-/home/qinzy/baselines/ktransformers/third_party/sglang/python}"
PREVIOUS_PID="${MICRO_PREVIOUS_RUNNER_PID:-3439441}"
PORT="${MICRO_COHORT_PORT:-30123}"
mkdir -p "$OUT"
STATUS="$OUT/status.log"
SERVER_PID=""
TRACE_DIR=""
DEADLINE_EPOCH=$(( $(date +%s) + 72 * 3600 ))

note() { echo "$(date -Is) $*" | tee -a "$STATUS"; }
gpu_busy() { [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; }
wait_idle() {
    while gpu_busy; do
        if (( $(date +%s) >= DEADLINE_EPOCH )); then note "DEADLINE_GPU_BUSY"; return 1; fi
        note "GPU_BUSY waiting 60s"
        sleep 60
    done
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
    local kind="$1" rep="$2" extra=()
    wait_idle
    if [[ "$kind" == trace ]]; then
        TRACE_DIR="$OUT/rep${rep}/trace_worker/$(date +%Y%m%dT%H%M%S)"
        mkdir -p "$TRACE_DIR"
        export MICRO_ROUTE_TRACE_DIR="$TRACE_DIR"
        export PYTHONPATH="$ROOT/trace_bootstrap:$SGLANG_PY${PYTHONPATH:+:$PYTHONPATH}"
        extra=(--disable-cuda-graph)
    else
        unset MICRO_ROUTE_TRACE_DIR
        export PYTHONPATH="$SGLANG_PY${PYTHONPATH:+:$PYTHONPATH}"
        extra=(--cuda-graph-max-bs 8)
    fi
    note "SERVER_START rep=$rep kind=$kind"
    env SGLANG_APPLY_CONFIG_BACKUP=none CUDA_HOME=/usr/local/cuda-12.6 \
        CUDAHOSTCXX=/usr/bin/g++-12 PATH="/usr/local/cuda-12.6/bin:$PATH" \
        "$PY" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
        --tp 1 --context-length 2048 --mem-fraction-static 0.45 \
        --disable-radix-cache "${extra[@]}" --host 127.0.0.1 --port "$PORT" \
        > "$OUT/rep${rep}/server_${kind}.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 180); do
        if curl -fsS "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
            note "SERVER_READY rep=$rep kind=$kind pid=$SERVER_PID"
            return
        fi
        kill -0 "$SERVER_PID" 2>/dev/null || { note "SERVER_DIED rep=$rep kind=$kind"; return 1; }
        sleep 2
    done
    note "SERVER_TIMEOUT rep=$rep kind=$kind"
    return 1
}

run_with_retry() {
    local label="$1" logfile="$2" attempt
    shift 2
    for attempt in 1 2 3; do
        if "$@" > "$logfile" 2>&1; then return 0; fi
        note "RETRY label=$label attempt=$attempt log=$logfile"
        sleep 10
    done
    note "FAILED label=$label log=$logfile"
    return 1
}

note "QUEUED waiting for three-day runner pid=$PREVIOUS_PID"
while ps -p "$PREVIOUS_PID" -o args= 2>/dev/null | grep -q 'run_three_day_v2.sh'; do
    sleep 60
done
wait_idle
mkdir -p "$OUT/rep0"
previous_cases="/home/qinzy/micro_v2_3day_20261202/day2/cases"
if [[ -d "$previous_cases" ]]; then
    missing=0
    for case_dir in "$previous_cases"/*; do
        [[ -d "$case_dir" && ! -f "$case_dir/timing_summary.json" ]] && missing=$((missing + 1))
    done
    if (( missing > 0 )); then
        note "REPAIR_DAY2_BEGIN missing=$missing"
        start_server timing 0
        for case_dir in "$previous_cases"/*; do
            [[ -d "$case_dir" && ! -f "$case_dir/timing_summary.json" ]] || continue
            key="$(basename "$case_dir")"
            if [[ "$key" =~ ^(diverse|correlated)_b([0-9]+)_(short|long)_n([0-9]+)$ ]]; then
                if run_with_retry "repair:$key" "$case_dir/timing_repair.log" \
                    "$PY" "$ROOT/three_day_workload.py" timing --output "$case_dir" \
                    --kind "${BASH_REMATCH[1]}" --batch "${BASH_REMATCH[2]}" \
                    --length "${BASH_REMATCH[3]}" --new-tokens "${BASH_REMATCH[4]}" \
                    --seed 20261203 --rounds 3; then
                    cp "$case_dir/summary.json" "$case_dir/timing_summary.json"
                    note "REPAIR_DAY2_DONE case=$key"
                fi
            fi
        done
        stop_server
    fi
fi
if [[ -f "$OUT/start_epoch" ]]; then
    START_EPOCH="$(cat "$OUT/start_epoch")"
else
    START_EPOCH="$(date +%s)"
    echo "$START_EPOCH" > "$OUT/start_epoch"
fi
DEADLINE_EPOCH=$((START_EPOCH + 24 * 3600))
note "FAMILY_START deadline_epoch=$DEADLINE_EPOCH"

for rep in 1 2 3; do
    target=$((START_EPOCH + (rep - 1) * 8 * 3600))
    now="$(date +%s)"
    if (( now < target )); then note "REP_WAIT rep=$rep seconds=$((target-now))"; sleep "$((target-now))"; fi
    mkdir -p "$OUT/rep${rep}"
    seed=$((20261204 + rep - 1))
    note "REP_START rep=$rep seed=$seed"
    if [[ ! -f "$OUT/rep${rep}/trace/trace_summary.json" ]]; then
        start_server trace "$rep"
        mkdir -p "$OUT/rep${rep}/trace"
        run_with_retry "trace:$rep" "$OUT/rep${rep}/trace_client.log" \
            "$PY" "$ROOT/cohort_24h.py" trace --trace-dir "$TRACE_DIR" \
            --output "$OUT/rep${rep}/trace" --seed "$seed" --new-tokens 64
        stop_server
        note "TRACE_DONE rep=$rep"
    fi
    wait_idle
    for policy in random semantic route_affinity; do
        for cap in 8 16 24; do
            result="$OUT/rep${rep}/replay_${policy}_${cap}g.json"
            [[ -f "$result" ]] && continue
            run_with_retry "replay:$rep:$policy:$cap" \
                "$OUT/rep${rep}/replay_${policy}_${cap}g.log" \
                "$PY" "$ROOT/replay_expert_cache.py" \
                "$OUT/rep${rep}/trace/${policy}_merged.jsonl" \
                --capacity-gib "$cap" --repeat 2 --output "$result"
            note "REPLAY_DONE rep=$rep policy=$policy cap=$cap"
        done
    done
    if [[ ! -f "$OUT/rep${rep}/trace/timing_summary.json" ]]; then
        start_server timing "$rep"
        run_with_retry "timing:$rep" "$OUT/rep${rep}/timing_client.log" \
            "$PY" "$ROOT/cohort_24h.py" timing \
            --output "$OUT/rep${rep}/trace" --new-tokens 64 --rounds 3
        stop_server
        note "TIMING_DONE rep=$rep"
    fi
    touch "$OUT/rep${rep}/DONE"
    note "REP_DONE rep=$rep"
done
note "FAMILY_DONE"
