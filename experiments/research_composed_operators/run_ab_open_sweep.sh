#!/usr/bin/env bash
# Exploratory model/route sweep on one A100; each run is resumable.
set -euo pipefail

ROOT=/data/qinzy/micro-tiles.K7DSKT
SRC="$ROOT/sglang_source"
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
BASE="$ROOT/ab_open_sweep_20261201"
STATUS="$BASE/status.log"
mkdir -p "$BASE"
cd "$SRC"

export CUDA_HOME=/usr/local/cuda-12.4
export CUDAHOSTCXX=/usr/bin/g++-12
export CXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MAX_JOBS=4

record() { printf '%s %s\n' "$(date -Is)" "$*" >> "$STATUS"; }
wait_idle() {
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do
        record "A100 busy; waiting for other workload to finish"
        sleep 60
    done
}
run_stage() {
    local name=$1
    shift
    record "START $name"
    wait_idle
    if "$@" > "$BASE/$name.log" 2>&1; then
        record "DONE $name"
    else
        local code=$?
        record "FAILED $name exit=$code"
        return "$code"
    fi
}

train_variant() {
    local name=$1 kind=$2 coef=$3
    local out="$BASE/$name"
    local common=(--kind "$kind" --route-unique-coef "$coef" --data "$DATA" --out "$out"
        --steps 12231 --batch 8 --accum 1 --warmup 500 --eval-every 1000
        --eval-batches 20 --bf16 --d-model 2048 --n-groups 8 --group-dim 256
        --n-heads 16 --candidates 16 --seed 20261130)
    if [ -e "$out/latest.pt" ]; then
        record "REFUSE existing checkpoint $out/latest.pt"
        return 1
    fi
    run_stage "${name}_pilot" "$PY" train_v2.py "${common[@]}" --stop-after 100
    run_stage "${name}_train" "$PY" train_v2.py "${common[@]}" --resume "$out/latest.pt"
    run_stage "${name}_routes" "$PY" export_routes.py \
        --checkpoint "$out/latest.pt" --prompts "$DATA/val.npy" \
        --prompt-len 32 --requests 16 --new-tokens 32 --bf16 --greedy-batch \
        --source-tree /home/qinzy/micro --output "$BASE/${name}_routes.jsonl"
    run_stage "${name}_route_stats" "$PY" analyze_batch_route_reuse.py \
        "$BASE/${name}_routes.jsonl"
    for batch in 1 8 16; do
        run_stage "${name}_generate_b${batch}" "$PY" bench_reference_generation.py \
            --checkpoint "$out/latest.pt" --prompts "$DATA/val.npy" \
            --prompt-len 32 --requests "$batch" --new-tokens 32 \
            --bf16 --rounds 3
    done
}

record "FAMILY_START source_sha=$(sha256sum train_v2.py model_v2.py | sha256sum | cut -d' ' -f1)"
train_variant two_no_swap two_no_swap 0
train_variant two_parallel two_parallel 0
train_variant two_unique_010 two 0.10
train_variant two_unique_040 two 0.40
train_variant parallel_unique_010 two_parallel 0.10
record FAMILY_DONE
