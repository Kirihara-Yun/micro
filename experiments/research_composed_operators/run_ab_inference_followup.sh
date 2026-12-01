#!/usr/bin/env bash
# Run paired out-of-core generation once the exploratory training family finishes.
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
BASE="$ROOT/ab_open_sweep_20261201"
OUT="$BASE/inference_followup"
SRC="$ROOT/sglang_source"
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data/val.npy
mkdir -p "$OUT"
cd "$SRC"
export CUDA_HOME=/usr/local/cuda-12.4
export CUDAHOSTCXX=/usr/bin/g++-12
export CXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MAX_JOBS=4

record() { printf '%s %s\n' "$(date -Is)" "$*" >> "$OUT/status.log"; }
record WAIT_FOR_TRAINING
until grep -q ' FAMILY_DONE$' "$BASE/status.log"; do
    if grep -q ' FAILED ' "$BASE/status.log"; then
        record TRAINING_FAILED
        exit 1
    fi
    sleep 60
done
record TRAINING_DONE
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do
    record 'A100 busy; waiting'
    sleep 60
done

for name in baseline two_no_swap two_unique_010 two_unique_040; do
    if [ "$name" = baseline ]; then
        checkpoint="$ROOT/wide256_batch8_probe/latest.pt"
    else
        checkpoint="$BASE/$name/latest.pt"
    fi
    for batch in 1 8 16; do
        label="${name}_b${batch}"
        record "START $label"
        if "$PY" compare_generation.py --checkpoint "$checkpoint" \
            --prompts "$DATA" --prompt-len 32 --requests "$batch" \
            --decode-batch-size "$batch" --new-tokens 32 --bf16 --rounds 5 \
            --policies resident mapped-pull mapped-dedup \
            > "$OUT/$label.jsonl" 2> "$OUT/$label.stderr"; then
            record "DONE $label"
        else
            record "FAILED $label"
            exit 1
        fi
    done
done
record FAMILY_DONE
