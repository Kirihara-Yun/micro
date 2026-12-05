#!/usr/bin/env bash
set -euo pipefail

# Set MICRO_NOT_BEFORE to a Unix timestamp. The runner then waits for an idle
# GPU before every trial. It never terminates another user's process.
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="${MICRO_OFFLOAD_OUT:-/home/qinzy/micro_offload_e2e_20261204}"
MODEL="${MICRO_OFFLOAD_MODEL:-/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite}"
SGLANG="${MICRO_SGLANG_PY:-/home/qinzy/baselines/ktransformers/third_party/sglang/python}"
NATIVE_PY="${MICRO_NATIVE_PY:-/home/qinzy/.conda/envs/llama-onnx/bin/python}"
ENGINE_PY="${MICRO_ENGINE_PY:-/home/qinzy/.conda/envs/kt/bin/python}"
PORT="${MICRO_OFFLOAD_PORT:-30127}"
NOT_BEFORE="${MICRO_NOT_BEFORE:-0}"
mkdir -p "$OUT"
STATUS="$OUT/status.log"
SERVER_PID=""

note() { echo "$(date -Is) $*" | tee -a "$STATUS"; }
gpu_busy() {
    local pid memory state
    while IFS=, read -r pid memory; do
        pid="${pid//[[:space:]]/}"
        [[ -z "$pid" ]] && continue
        if [[ "$pid" == "${MICRO_IGNORE_STOPPED_GPU_PID:-}" ]]; then
            state="$(ps -o stat= -p "$pid" 2>/dev/null || true)"
            # Ignore only the explicitly named, stopped process with a tiny
            # CUDA context. If it resumes or grows, subsequent trials wait.
            if [[ "$state" == *T* && "$memory" =~ ([0-9]+)[[:space:]]MiB ]]; then
                if (( BASH_REMATCH[1] < 1024 )); then continue; fi
            fi
        fi
        return 0
    done < <(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader 2>/dev/null)
    return 1
}
wait_idle() {
    while gpu_busy; do
        note "GPU_BUSY waiting 60s"
        sleep 60
    done
}
stop_server() {
    if [[ -n "$SERVER_PID" ]]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
        for _ in $(seq 1 60); do gpu_busy || break; sleep 2; done
    fi
}
trap stop_server EXIT INT TERM

if (( $(date +%s) < NOT_BEFORE )); then
    note "QUEUED until $(date -d "@$NOT_BEFORE" -Is)"
    sleep "$((NOT_BEFORE - $(date +%s)))"
fi
note "START"

if [[ "${MICRO_SKIP_NATIVE:-0}" != 1 ]]; then
    for policy in lru frequency; do
        wait_idle
        note "NATIVE_START policy=$policy"
        if OMP_NUM_THREADS=8 "$NATIVE_PY" "$ROOT/native_offload_e2e.py" \
            --model "$MODEL" --policy "$policy" --budget-gib 24 \
            --kind diverse --batch 8 --length short --tokens 16 --rounds 2 \
            --output "$OUT/native_${policy}.json" > "$OUT/native_${policy}.log" 2>&1; then
            note "NATIVE_DONE policy=$policy"
        else
            note "NATIVE_FAILED policy=$policy log=$OUT/native_${policy}.log"
        fi
    done
fi

start_server() {
    local policy="$1" log="$OUT/server_${policy}.log"
    local -a extra=()
    wait_idle
    if [[ "$policy" == lru || "$policy" == frequency ]]; then
        export MICRO_OFFLOAD_POLICY="$policy"
        export MICRO_OFFLOAD_GIB=24
        export MICRO_OFFLOAD_REPORT="$OUT/cache_${policy}.json"
        export PYTHONPATH="$ROOT/engine_bootstrap:$ROOT:$SGLANG${PYTHONPATH:+:$PYTHONPATH}"
    elif [[ "$policy" == kt_reroute ]]; then
        unset MICRO_OFFLOAD_POLICY MICRO_OFFLOAD_GIB MICRO_OFFLOAD_REPORT || true
        unset MICRO_KT_CACHE_POLICY MICRO_KT_CACHE_REPORT || true
        export MICRO_KT_REROUTE_REPORT="$OUT/reroute_${policy}.json"
        export PYTHONPATH="$ROOT/kt_reroute_bootstrap:$ROOT:$SGLANG${PYTHONPATH:+:$PYTHONPATH}"
    elif [[ "$policy" == kt_lru || "$policy" == kt_frequency || "$policy" == kt_deferred || "$policy" == kt_deferred_async ]]; then
        unset MICRO_OFFLOAD_POLICY MICRO_OFFLOAD_GIB MICRO_OFFLOAD_REPORT || true
        unset MICRO_KT_REROUTE_REPORT || true
        export MICRO_KT_CACHE_POLICY="${policy#kt_}"
        export MICRO_KT_CACHE_REPORT="$OUT/cache_${policy}.json"
        export PYTHONPATH="$ROOT/kt_cache_bootstrap:$ROOT:$SGLANG${PYTHONPATH:+:$PYTHONPATH}"
    else
        unset MICRO_OFFLOAD_POLICY MICRO_OFFLOAD_GIB MICRO_OFFLOAD_REPORT || true
        unset MICRO_KT_CACHE_POLICY MICRO_KT_CACHE_REPORT MICRO_KT_REROUTE_REPORT || true
        export PYTHONPATH="$SGLANG${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if [[ "$policy" == kt || "$policy" == kt_reroute || "$policy" == kt_lru || "$policy" == kt_frequency || "$policy" == kt_deferred || "$policy" == kt_deferred_async ]]; then
        extra=(--kt-weight-path "$MODEL" --kt-method BF16 \
               --kt-num-gpu-experts "${MICRO_KT_GPU_EXPERTS:-55}" \
               --kt-expert-placement-strategy "${MICRO_KT_PLACEMENT_STRATEGY:-uniform}" \
               --kt-cpuinfer 32 --kt-threadpool-count 2)
        if [[ -n "${MICRO_KT_INIT_EXPERT_LOCATION:-}" ]]; then
            extra+=(--init-expert-location "$MICRO_KT_INIT_EXPERT_LOCATION")
        fi
    fi
    note "ENGINE_START policy=$policy"
    env SGLANG_APPLY_CONFIG_BACKUP=none CUDA_HOME=/usr/local/cuda-12.6 \
        CUDAHOSTCXX=/usr/bin/g++-12 PATH="/usr/local/cuda-12.6/bin:$PATH" \
        "$ENGINE_PY" -m sglang.launch_server --model-path "$MODEL" \
        --trust-remote-code --tp 1 --context-length 2048 \
        --mem-fraction-static 0.45 --max-total-tokens 4096 \
        --max-running-requests 32 --disable-radix-cache --disable-cuda-graph \
        --disable-shared-experts-fusion --moe-runner-backend triton \
        "${extra[@]}" --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 300); do
        if curl -fsS "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
            note "ENGINE_READY policy=$policy pid=$SERVER_PID"
            return 0
        fi
        kill -0 "$SERVER_PID" 2>/dev/null || { note "ENGINE_DIED policy=$policy log=$log"; return 1; }
        sleep 2
    done
    note "ENGINE_TIMEOUT policy=$policy log=$log"
    return 1
}

for policy in ${MICRO_ENGINE_POLICIES:-resident lru frequency kt}; do
    if start_server "$policy"; then
        if [[ "${MICRO_CAPTURE_OUTPUTS:-0}" == 1 ]]; then
            for kind in diverse correlated; do
                "$ENGINE_PY" "$ROOT/capture_output_ids.py" \
                    --url "http://127.0.0.1:$PORT" --kind "$kind" \
                    --output "$OUT/output_ids_${policy}_${kind}.json" \
                    > "$OUT/output_ids_${policy}_${kind}.log" 2>&1 || \
                    note "OUTPUT_CAPTURE_FAILED policy=$policy kind=$kind"
            done
        fi
        if [[ "${MICRO_CAPTURE_QUALITY:-0}" == 1 ]]; then
            for kind in diverse correlated; do
                "$ENGINE_PY" "$ROOT/measure_input_nll.py" \
                    --url "http://127.0.0.1:$PORT" --kind "$kind" \
                    --batch "${MICRO_QUALITY_BATCH:-8}" \
                    --length "${MICRO_QUALITY_LENGTH:-short}" \
                    --seed "${MICRO_QUALITY_SEED:-20261206}" \
                    --output "$OUT/quality_${policy}_${kind}.json" \
                    > "$OUT/quality_${policy}_${kind}.log" 2>&1 || \
                    note "QUALITY_CAPTURE_FAILED policy=$policy kind=$kind"
            done
        fi
        if [[ "${MICRO_SKIP_TIMING:-0}" != 1 ]]; then
            for kind in ${MICRO_ENGINE_KINDS:-diverse correlated}; do
                output="$OUT/engine_${policy}_${kind}"
                if "$ENGINE_PY" "$ROOT/three_day_workload.py" timing \
                    --url "http://127.0.0.1:$PORT" --output "$output" \
                    --kind "$kind" --batch 8 --length short --new-tokens 16 \
                    --seed 20261203 --rounds "${MICRO_TIMING_ROUNDS:-3}" \
                    > "$OUT/timing_${policy}_${kind}.log" 2>&1; then
                    note "ENGINE_MEASURED policy=$policy kind=$kind"
                else
                    note "ENGINE_MEASURE_FAILED policy=$policy kind=$kind"
                fi
            done
        fi
    fi
    stop_server
done
note "COMPLETE"
