#!/usr/bin/env bash
# Fill any remaining part of the same 96 GPU-hour budget with factor sharing.
set -euo pipefail

ROOT=${MICRO_VERTICAL_ROOT:-/home/qinzy/micro_vertical_20261215}
BASE=${MICRO_VERTICAL_BASE:-/home/qinzy/micro_training_resumable_20261213}
OUT=${MICRO_VERTICAL_OUT:-/data/qinzy/micro_vertical_96h_20261215}
DATA=${MICRO_VERTICAL_DATA:-/home/qinzy/micro/experiments/research_composed_operators/data}
PY=${MICRO_VERTICAL_PY:-/home/qinzy/.conda/envs/kt/bin/python}
mkdir -p "$OUT"
exec 8> "$OUT/family.lock"
flock 8  # The main queue holds this lock until its training family ends.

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

for seed in 20261130 20261131; do
    for kind in two_vertical_shared_a two_vertical_carry_shared_a; do
        if (( $(used_seconds) >= MICRO_TRAIN_GPU_BUDGET_SECONDS )); then
            echo "$(date -Is) 96 GPU-hour budget reached" | tee -a "$OUT/followon.log"
            exit 0
        fi
        name="pilot6_${kind}_s${seed: -2}"
        export MICRO_TRAIN_OUT="$OUT/$name"
        [[ -f "$MICRO_TRAIN_OUT/completed.json" ]] && continue
        echo "$(date -Is) start $name, used_seconds=$(used_seconds)" | tee -a "$OUT/followon.log"
        bash "$ROOT/run_resumable_training.sh" \
            --kind "$kind" --data "$DATA" --steps 12231 --batch 4 --accum 2 \
            --lr 0.0006 --warmup 500 --eval-every 1000 --eval-batches 20 \
            --save-every 250 --seed "$seed" --device cuda --bf16 \
            --d-model 1024 --n-layers 6 --n-groups 8 --group-dim 128 \
            --n-heads 16 --candidates 16
        if [[ ! -f "$MICRO_TRAIN_OUT/completed.json" ]]; then
            echo "$(date -Is) $name stopped at budget" | tee -a "$OUT/followon.log"
            exit 0
        fi
        echo "$(date -Is) complete $name, used_seconds=$(used_seconds)" | tee -a "$OUT/followon.log"
    done
done
