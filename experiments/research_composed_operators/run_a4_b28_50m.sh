#!/usr/bin/env bash
set -euo pipefail

ROOT="${MICRO_A4_B28_ROOT:-/home/qinzy/micro_a4_b28_20261206}"
WAIT_STATUS="${MICRO_A4_STATUS:-/home/qinzy/micro_a4_20261206/study.status}"
PY="${MICRO_A4_B28_PY:-/home/qinzy/.conda/envs/kt/bin/python}"
DATA="${MICRO_A4_B28_DATA:-/home/qinzy/micro/experiments/research_composed_operators/data}"
BASE="${MICRO_A4_B28_BASE:-/data/qinzy/micro-tiles.K7DSKT/wide256_batch8_probe/latest.pt}"
HOT="${MICRO_A4_B28_HOT:-/home/qinzy/micro_shared_a_20261206/baseline_hot32.npz}"
OUT="$ROOT/train_50m"
mkdir -p "$OUT"
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

record() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$ROOT/study.status"; }
wait_idle() {
    local pid memory state busy
    while true; do
        busy=0
        while IFS=, read -r pid memory; do
            pid="${pid//[[:space:]]/}"
            [[ -z "$pid" ]] && continue
            if [[ "$pid" == "${MICRO_IGNORE_STOPPED_GPU_PID:-}" ]]; then
                state="$(ps -o stat= -p "$pid" 2>/dev/null || true)"
                if [[ "$state" == *T* && "$memory" =~ ([0-9]+)[[:space:]]MiB ]] &&
                   (( BASH_REMATCH[1] < 1024 )); then
                    continue
                fi
            fi
            busy=1
        done < <(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader 2>/dev/null)
        (( busy == 0 )) && return
        sleep 60
    done
}

while ! grep -q 'A4_STUDY_DONE' "$WAIT_STATUS" 2>/dev/null; do sleep 60; done
wait_idle

# 4 A choices + 28 B choices = the baseline's 16 + 16 candidate tables.
common=(--kind two_a4 --data "$DATA" --out "$OUT" --steps 12231
        --batch 8 --accum 1 --warmup 500 --eval-every 1000 --eval-batches 20
        --bf16 --d-model 2048 --n-groups 8 --group-dim 256 --n-heads 16
        --candidates 28 --seed 20261130)
record "B28_PILOT_START"
"$PY" train_v2.py "${common[@]}" --stop-after 1000 > "$ROOT/pilot.log" 2>&1
record "B28_PILOT_DONE"
record "B28_FULL_START"
"$PY" train_v2.py "${common[@]}" --resume "$OUT/latest.pt" > "$ROOT/full.log" 2>&1
record "B28_FULL_DONE"

export CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=/usr/bin/g++-12
export MICRO_HOT_LAYOUT="$HOT"
for batch in 8 16 1; do
    for model in baseline a4_b28 a4_b28 baseline; do
        checkpoint="$BASE"
        policies=(resident mapped-pull mapped-dedup)
        if [[ "$model" == a4_b28 ]]; then
            checkpoint="$OUT/latest.pt"
            policies+=(mapped-runahead mapped-runahead-dedup)
        else
            policies+=(mapped-hot)
        fi
        index="$(find "$ROOT" -maxdepth 1 -name "paired_${model}_b${batch}_*.jsonl" | wc -l)"
        "$PY" compare_generation.py --checkpoint "$checkpoint" \
            --prompts "$DATA/val.npy" --prompt-len 32 --requests "$batch" \
            --decode-batch-size "$batch" --new-tokens 32 --rounds 3 --bf16 \
            --policies "${policies[@]}" \
            > "$ROOT/paired_${model}_b${batch}_${index}.jsonl" \
            2> "$ROOT/paired_${model}_b${batch}_${index}.err"
        record "B28_PAIRED_DONE model=$model batch=$batch rep=$index"
    done
done
record "B28_STUDY_DONE"
