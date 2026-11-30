#!/usr/bin/env bash
set -uo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
LOG="$ROOT/wide256_12h_family.status"
cd "$ROOT/sglang_source" || exit 1
started=$(date +%s)
deadline=$((started + 12 * 3600))

stamp() { date -Is; }
record() { printf '%s %s\n' "$(stamp)" "$*" >> "$LOG"; }
wait_idle() {
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do
        record "GPU occupied; waiting without interrupting the current process"
        sleep 60
    done
}
run_stage() {
    name=$1; shift
    record "START $name"
    wait_idle
    "$@" > "$ROOT/$name.log" 2>&1
    code=$?
    record "END $name exit=$code"
    return "$code"
}
has_time() {
    [ $((deadline - $(date +%s))) -gt "$1" ]
}

export CUDA_HOME=/usr/local/cuda-12.4
export CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
record "FAMILY_START deadline_epoch=$deadline"

# Existing batch-8 run, then the paired serial/pipelined mapped test.
while kill -0 2381968 2>/dev/null; do sleep 30; done
record "PREDECESSOR_DONE"

run_stage wide256_overlap_window "$PY" probe_overlap_window.py \
    --cases 8,192,1 8,192,8 8,256,1 8,256,8 8,384,8 8,512,8 --trials 60

for spec in 1,32 8,32 1,128 8,128; do
    batch=${spec%,*}; prompt=${spec#*,}
    name="wide256_generate_b${batch}_p${prompt}"
    run_stage "$name" "$PY" compare_generation.py \
        --checkpoint "$ROOT/wide256_batch8_probe/latest.pt" \
        --prompts "$DATA/val.npy" --prompt-len "$prompt" --requests "$batch" \
        --decode-batch-size "$batch" --new-tokens 32 --rounds 3 --bf16 \
        --policies mapped-serial mapped-pull resident
done

COMMON=(--data "$DATA" --batch 8 --accum 1 --steps 12231 \
        --warmup 500 --eval-every 1000 --eval-batches 20 --bf16 \
        --d-model 2048 --n-groups 8 --group-dim 256 --n-heads 16)

# Match the corrected effective batch before making quality claims.
if has_time 7200; then
    run_stage wide256_moe_batch8_seed0 "$PY" train_v2.py \
        --kind moe --moe-intermediate 608 --moe-gate-scale 8 \
        --moe-down-init-scale 4 --seed 20261130 \
        --out "$ROOT/wide256_moe_batch8_seed0" "${COMMON[@]}"
fi

# Second seed tests whether the A/B quality order is stable.
if has_time 18000; then
    run_stage wide256_two_batch8_seed1 "$PY" train_v2.py \
        --kind two --candidates 16 --seed 20261131 \
        --batch 4 --accum 2 --steps 12231 --warmup 500 \
        --eval-every 1000 --eval-batches 20 --bf16 \
        --d-model 2048 --n-groups 8 --group-dim 256 --n-heads 16 \
        --data "$DATA" --out "$ROOT/wide256_two_batch8_seed1"
fi
if has_time 7200; then
    run_stage wide256_moe_batch8_seed1 "$PY" train_v2.py \
        --kind moe --moe-intermediate 608 --moe-gate-scale 8 \
        --moe-down-init-scale 4 --seed 20261131 \
        --out "$ROOT/wide256_moe_batch8_seed1" "${COMMON[@]}"
fi
record FAMILY_END
