#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"

COMMON=(--data "$DATA" --steps 12231 --batch 8 --accum 1 --warmup 500
        --eval-every 1000 --eval-batches 20 --seed 20261130 --bf16
        --d-model 1536 --n-groups 8 --group-dim 192 --n-heads 16)

"$PY" train_v2.py --kind two --candidates 16 \
    --out "$ROOT/wide192_50m_two" "${COMMON[@]}" \
    > "$ROOT/wide192_50m_two.log" 2>&1

"$PY" train_v2.py --kind moe --moe-intermediate 448 \
    --out "$ROOT/wide192_50m_moe" "${COMMON[@]}" \
    > "$ROOT/wide192_50m_moe.log" 2>&1
