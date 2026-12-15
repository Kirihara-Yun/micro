#!/usr/bin/env bash
# One A100, up to 96 accumulated trainer-process hours; idle waits are free.
set -euo pipefail

ROOT=${MICRO_VERTICAL_ROOT:-/home/qinzy/micro_vertical_20261215}
BASE=${MICRO_VERTICAL_BASE:-/home/qinzy/micro_training_resumable_20261213}
OUT=${MICRO_VERTICAL_OUT:-/data/qinzy/micro_vertical_96h_20261215}
DATA=${MICRO_VERTICAL_DATA:-/home/qinzy/micro/experiments/research_composed_operators/data}
PY=${MICRO_VERTICAL_PY:-/home/qinzy/.conda/envs/kt/bin/python}
mkdir -p "$OUT"
exec 8> "$OUT/family.lock"
flock -n 8 || { echo "Another vertical experiment controller is active" >&2; exit 73; }

export MICRO_VERTICAL_BASE="$BASE"
export MICRO_TRAIN_SOURCE="$BASE"
export MICRO_TRAIN_SCRIPT="$ROOT/train_vertical.py"
export MICRO_TRAIN_PY="$PY"
export MICRO_TRAIN_GPU_LEDGER="$OUT/gpu_seconds.tsv"
export MICRO_TRAIN_GPU_BUDGET_SECONDS=$((96*3600))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

used_seconds() {
    [[ -f "$MICRO_TRAIN_GPU_LEDGER" ]] &&
        awk '{sum += $1} END {print sum+0}' "$MICRO_TRAIN_GPU_LEDGER" || echo 0
}

run_case() {
    local name=$1 kind=$2 seed=$3 layers=$4 width=$5 steps=$6 batch=$7 accum=$8
    export MICRO_TRAIN_OUT="$OUT/$name"
    if [[ -f "$MICRO_TRAIN_OUT/completed.json" ]]; then
        echo "$(date -Is) skip completed $name" | tee -a "$OUT/family.log"
        return
    fi
    if (( $(used_seconds) >= MICRO_TRAIN_GPU_BUDGET_SECONDS )); then
        echo "$(date -Is) 96 GPU-hour budget reached before $name" | tee -a "$OUT/family.log"
        return 75
    fi
    echo "$(date -Is) start $name, used_seconds=$(used_seconds)" | tee -a "$OUT/family.log"
    local status=0
    bash "$ROOT/run_resumable_training.sh" \
        --kind "$kind" --data "$DATA" --steps "$steps" --batch "$batch" --accum "$accum" \
        --lr 0.0006 --warmup 500 --eval-every 1000 --eval-batches 20 \
        --save-every 250 --seed "$seed" --device cuda --bf16 \
        --d-model "$((8*width))" --n-layers "$layers" --n-groups 8 \
        --group-dim "$width" --n-heads 16 --candidates 16 || status=$?
    if (( status != 0 )); then
        echo "$(date -Is) runner failed for $name with status=$status" | tee -a "$OUT/family.log"
        return "$status"
    fi
    if [[ ! -f "$MICRO_TRAIN_OUT/completed.json" ]]; then
        echo "$(date -Is) $name stopped before completion, used_seconds=$(used_seconds)" |
            tee -a "$OUT/family.log"
        return 75
    fi
    echo "$(date -Is) completed $name, used_seconds=$(used_seconds)" | tee -a "$OUT/family.log"
}

run_or_stop() {
    local status=0
    run_case "$@" || status=$?
    if (( status == 75 )); then exit 0; fi
    if (( status != 0 )); then exit "$status"; fi
}

# Effective batch = 8, context 512, 4088 targets per optimizer step.
# Two paired 6-layer seeds screen the route-carry mechanism before scaling.
run_or_stop pilot6_control_s30 two 20261130 6 128 12231 4 2
run_or_stop pilot6_carry_s30 two_vertical_carry 20261130 6 128 12231 4 2
run_or_stop pilot6_carry_s31 two_vertical_carry 20261131 6 128 12231 4 2
run_or_stop pilot6_control_s31 two 20261131 6 128 12231 4 2

# The existing 12-layer, 200M-token `two` checkpoint is the seed-30 control.
run_or_stop full12_carry_s30 two_vertical_carry 20261130 12 256 48924 2 4

# Depth scaling: a matched 24-layer pair at 60M tokens each.
run_or_stop depth24_control_s30 two 20261130 24 256 14678 1 8
run_or_stop depth24_carry_s30 two_vertical_carry 20261130 24 256 14678 1 8

# Use the remaining budget for a second large-model carry seed if available.
run_or_stop full12_carry_s31 two_vertical_carry 20261131 12 256 24462 2 4
echo "$(date -Is) planned training cases complete; used_seconds=$(used_seconds)" |
    tee -a "$OUT/family.log"
