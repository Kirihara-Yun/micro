#!/usr/bin/env bash
# Restart one training run from its latest complete checkpoint after GPU contention.
set -euo pipefail

: "${MICRO_TRAIN_OUT:?Set a dedicated output directory}"
: "${MICRO_TRAIN_SOURCE:?Directory containing train_v2.py and model sources}"
PY=${MICRO_TRAIN_PY:-python}
TRAIN_SCRIPT=${MICRO_TRAIN_SCRIPT:-$MICRO_TRAIN_SOURCE/train_v2.py}
OUT=$MICRO_TRAIN_OUT
IDLE_INTERVAL=${MICRO_TRAIN_IDLE_INTERVAL:-10}
POLL_INTERVAL=${MICRO_TRAIN_POLL_INTERVAL:-5}
RETRY_DELAY=${MICRO_TRAIN_RETRY_DELAY:-30}
GPU_LEDGER=${MICRO_TRAIN_GPU_LEDGER:-}
GPU_BUDGET=${MICRO_TRAIN_GPU_BUDGET_SECONDS:-0}
gpu_seconds_used() {
    [[ -f "$GPU_LEDGER" ]] && awk '{sum += $1} END {print sum+0}' "$GPU_LEDGER" || echo 0
}
budget_exhausted() {
    (( GPU_BUDGET > 0 )) && (( $(gpu_seconds_used) >= GPU_BUDGET ))
}
mkdir -p "$OUT"
exec 9> "$OUT/train.lock"
flock -n 9 || { echo "Another trainer owns $OUT" >&2; exit 73; }

child=
stop_requested=0
request_stop() {
    stop_requested=1
    if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
trap request_stop TERM INT

gpu_pids() {
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits
}

wait_idle() {
    local idle=0 pids
    while (( idle < 3 )); do
        if (( stop_requested )) || [[ -f "$OUT/STOP" ]] || budget_exhausted; then return 75; fi
        if pids=$(gpu_pids 2>/dev/null) && [[ -z "$pids" ]]; then
            idle=$((idle+1))
        else
            idle=0
        fi
        if (( idle < 3 )); then sleep "$IDLE_INTERVAL"; fi
    done
}

failures=0
while true; do
    if [[ -f "$OUT/completed.json" ]]; then
        echo "$(date -Is) training complete" | tee -a "$OUT/runner.log"
        exit 0
    fi
    if (( stop_requested )) || [[ -f "$OUT/STOP" ]]; then
        echo "$(date -Is) training paused by STOP request" | tee -a "$OUT/runner.log"
        exit 0
    fi
    if budget_exhausted; then
        echo "$(date -Is) GPU budget exhausted" | tee -a "$OUT/runner.log"
        exit 0
    fi
    wait_idle || exit 0
    command=("$PY" "$TRAIN_SCRIPT" --out "$OUT" "$@")
    if [[ -f "$OUT/latest.pt" ]]; then command+=(--resume "$OUT/latest.pt"); fi
    echo "$(date -Is) starting training, resume=$([[ -f "$OUT/latest.pt" ]] && echo yes || echo no)" |
        tee -a "$OUT/runner.log"
    "${command[@]}" >> "$OUT/train.log" 2>&1 &
    child=$!
    child_started=$SECONDS
    budget_hit=0
    printf '%s\n' "$child" > "$OUT/trainer.pid"
    foreign_count=0
    foreign_seen=0
    yielded=0
    while kill -0 "$child" 2>/dev/null; do
        state=$(ps -o stat= -p "$child" 2>/dev/null || true)
        [[ "$state" == Z* ]] && break
        if (( stop_requested )) || [[ -f "$OUT/STOP" ]]; then
            kill -USR1 "$child" 2>/dev/null || true
            yielded=1
        elif (( GPU_BUDGET > 0 )) &&
             (( $(gpu_seconds_used) + SECONDS - child_started >= GPU_BUDGET )); then
            kill -USR1 "$child" 2>/dev/null || true
            yielded=1
            budget_hit=1
        else
            foreign=0
            if pids=$(gpu_pids 2>/dev/null); then
                while read -r pid; do
                    pid=${pid//[[:space:]]/}
                    if [[ -n "$pid" && "$pid" != "$child" ]]; then foreign=1; fi
                done <<< "$pids"
            fi
            if (( foreign )); then
                foreign_count=$((foreign_count+1))
                foreign_seen=1
            else
                foreign_count=0
            fi
            if (( foreign_count >= 2 && ! yielded )); then
                echo "$(date -Is) another GPU process appeared; requesting checkpoint" |
                    tee -a "$OUT/runner.log"
                kill -USR1 "$child" 2>/dev/null || true
                yielded=1
            fi
        fi
        sleep "$POLL_INTERVAL"
    done
    set +e
    wait "$child"
    status=$?
    set -e
    if [[ -n "$GPU_LEDGER" ]]; then
        printf '%s %s %s\n' "$((SECONDS-child_started))" "$OUT" "$status" >> "$GPU_LEDGER"
    fi
    child=
    rm -f "$OUT/trainer.pid"
    echo "$(date -Is) trainer exited status=$status" | tee -a "$OUT/runner.log"
    if [[ -f "$OUT/completed.json" ]]; then exit 0; fi
    if (( budget_hit )); then exit 0; fi
    if (( stop_requested )) || [[ -f "$OUT/STOP" ]]; then exit 0; fi
    # A competing process can trigger CUDA OOM before the second polling
    # interval. Treat its presence as preemption and retry from latest.pt.
    if (( yielded )) || (( status == 75 )) || (( foreign_seen )) ||
       [[ -n "$(gpu_pids 2>/dev/null || true)" ]]; then
        failures=0
        continue
    fi
    failures=$((failures+1))
    if (( failures >= 3 )); then
        echo "Three consecutive failures; inspect $OUT/train.log" >&2
        exit 1
    fi
    sleep "$RETRY_DELAY"
done
