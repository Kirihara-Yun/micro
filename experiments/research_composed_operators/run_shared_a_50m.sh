#!/usr/bin/env bash
set -euo pipefail

ROOT="${MICRO_SHARED_A_ROOT:-/home/qinzy/micro_shared_a_20261206}"
PY="${MICRO_SHARED_A_PY:-/home/qinzy/.conda/envs/kt/bin/python}"
DATA="${MICRO_SHARED_A_DATA:-/home/qinzy/micro/experiments/research_composed_operators/data}"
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
        record "GPU busy; retry in 60s"
        sleep 60
    done
}

common=(--kind two_shared_a --data "$DATA" --out "$OUT" --steps 12231
        --batch 8 --accum 1 --warmup 500 --eval-every 1000 --eval-batches 20
        --bf16 --d-model 2048 --n-groups 8 --group-dim 256 --n-heads 16
        --candidates 16 --seed 20261130)

wait_idle
record "PILOT_START"
"$PY" train_v2.py "${common[@]}" --stop-after 1000 > "$ROOT/pilot.log" 2>&1
record "PILOT_DONE"
record "FULL_START"
"$PY" train_v2.py "${common[@]}" --resume "$OUT/latest.pt" > "$ROOT/full.log" 2>&1
record "FULL_DONE"

export CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=/usr/bin/g++-12
record "BENCH_START"
for batch in 1 8 16; do
    "$PY" compare_generation.py --checkpoint "$OUT/latest.pt" \
        --prompts "$DATA/val.npy" --prompt-len 32 --requests "$batch" \
        --decode-batch-size "$batch" --new-tokens 32 --rounds 3 --bf16 \
        --policies resident mapped-pull mapped-dedup mapped-runahead mapped-runahead-dedup \
        > "$ROOT/bench_b${batch}.jsonl" 2> "$ROOT/bench_b${batch}.err"
    record "BENCH_DONE batch=$batch"
done
record "STUDY_DONE"
