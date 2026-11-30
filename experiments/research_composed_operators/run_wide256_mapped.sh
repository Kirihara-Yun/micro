#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"

while kill -0 2370947 2>/dev/null; do sleep 10; done

export CUDA_HOME=/usr/local/cuda-12.4
export CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
"$PY" compare_generation.py \
    --checkpoint "$ROOT/wide256_50m_two/latest.pt" \
    --prompts "$DATA/val.npy" --prompt-len 32 --requests 8 \
    --decode-batch-size 8 --new-tokens 32 --rounds 3 --bf16 \
    --policies resident staged-async-copy mapped-pull \
    > "$ROOT/wide256_generation_mapped.jsonl" \
    2> "$ROOT/wide256_generation_mapped.err"
