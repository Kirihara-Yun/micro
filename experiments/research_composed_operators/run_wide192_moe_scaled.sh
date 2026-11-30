#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"

# The original parameter-matched MoE is still running on the single A100.
while kill -0 2060608 2>/dev/null; do sleep 15; done

"$PY" train_v2.py --kind moe --data "$DATA" \
    --out "$ROOT/wide192_50m_moe_scaled" --steps 12231 \
    --batch 8 --accum 1 --warmup 500 --eval-every 1000 --eval-batches 20 \
    --seed 20261130 --bf16 --d-model 1536 --n-groups 8 \
    --group-dim 192 --n-heads 16 --moe-intermediate 448 \
    --moe-gate-scale 8 --moe-down-init-scale 4 \
    > "$ROOT/wide192_50m_moe_scaled.log" 2>&1
