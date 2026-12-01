#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
cd "$ROOT/sglang_source"
export CUDA_HOME=/usr/local/cuda-12.4
export CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/qinzy/.conda/envs/kt/bin/python

for cap in 0 54 108 216 432; do
    export MICRO_MAPPED_CTA_CAP=$cap
    "$PY" probe_mapped_overlap_window.py --cases 8,256,8 --trials 60 \
        > "$ROOT/mapped_cta_probe_${cap}.jsonl" \
        2> "$ROOT/mapped_cta_probe_${cap}.err"
done
