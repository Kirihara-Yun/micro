#!/usr/bin/env bash
set -euo pipefail

ROOT="${MICRO_SHARED_A_ROOT:-/home/qinzy/micro_shared_a_20261206}"
PY="${MICRO_SHARED_A_PY:-/home/qinzy/.conda/envs/kt/bin/python}"
DATA="${MICRO_SHARED_A_DATA:-/home/qinzy/micro/experiments/research_composed_operators/data}"
BASE="${MICRO_SHARED_A_BASE:-/data/qinzy/micro-tiles.K7DSKT/wide256_batch8_probe/latest.pt}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=/usr/bin/g++-12
cd "$ROOT"

while ! grep -q 'STUDY_DONE' study.status 2>/dev/null; do sleep 60; done

for batch in 8 16 1; do
    for model in baseline shared_a shared_a baseline; do
        checkpoint="$BASE"
        [[ "$model" == shared_a ]] && checkpoint="$ROOT/train_50m/latest.pt"
        index="$(find "$ROOT" -maxdepth 1 -name "paired_${model}_b${batch}_*.jsonl" | wc -l)"
        policies=(resident mapped-pull mapped-dedup)
        if [[ "$model" == shared_a ]]; then
            policies+=(mapped-runahead mapped-runahead-dedup)
        fi
        "$PY" compare_generation.py --checkpoint "$checkpoint" \
            --prompts "$DATA/val.npy" --prompt-len 32 --requests "$batch" \
            --decode-batch-size "$batch" --new-tokens 32 --rounds 3 --bf16 \
            --policies "${policies[@]}" \
            > "$ROOT/paired_${model}_b${batch}_${index}.jsonl" \
            2> "$ROOT/paired_${model}_b${batch}_${index}.err"
        printf '%s PAIRED_DONE model=%s batch=%s rep=%s\n' \
            "$(date -Is)" "$model" "$batch" "$index" | tee -a "$ROOT/study.status"
    done
done
printf '%s PAIRED_ALL_DONE\n' "$(date -Is)" | tee -a "$ROOT/study.status"
