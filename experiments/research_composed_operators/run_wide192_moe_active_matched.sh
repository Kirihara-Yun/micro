#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"

# Wait for the scaled, total-parameter-matched MoE to release the A100.
while kill -0 2094475 2>/dev/null; do sleep 15; done

COMMON=(--kind moe --data "$DATA" --batch 8 --accum 1
        --warmup 500 --eval-every 1000 --eval-batches 20
        --seed 20261130 --bf16 --d-model 1536 --n-groups 8
        --group-dim 192 --n-heads 16 --moe-intermediate 1664
        --moe-gate-scale 8 --moe-down-init-scale 4)

# A one-step smoke catches memory or backward problems before the long run.
"$PY" train_v2.py "${COMMON[@]}" --steps 12231 --stop-after 1 \
    --out "$ROOT/wide192_smoke_moe_active_matched" \
    > "$ROOT/wide192_smoke_moe_active_matched.log" 2>&1

"$PY" train_v2.py "${COMMON[@]}" --steps 12231 \
    --out "$ROOT/wide192_50m_moe_active_matched" \
    > "$ROOT/wide192_50m_moe_active_matched.log" 2>&1
