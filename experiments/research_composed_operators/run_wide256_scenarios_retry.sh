#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"
export CUDA_HOME=/usr/local/cuda-12.4 CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for spec in 1,32 8,32 1,128 8,128; do
    batch=${spec%,*}; prompt=${spec#*,}
    "$PY" compare_generation.py \
        --checkpoint "$ROOT/wide256_batch8_probe/latest.pt" \
        --prompts "$DATA/val.npy" --prompt-len "$prompt" --requests "$batch" \
        --decode-batch-size "$batch" --new-tokens 32 --rounds 3 --bf16 \
        --policies mapped-serial mapped-pull resident \
        > "$ROOT/wide256_generate_b${batch}_p${prompt}_fixed.jsonl" \
        2> "$ROOT/wide256_generate_b${batch}_p${prompt}_fixed.err"
done
