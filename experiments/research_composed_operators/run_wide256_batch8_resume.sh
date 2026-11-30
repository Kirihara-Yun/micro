#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"

# Keep the A100 idle during the mapped generation comparison.
while kill -0 2377340 2>/dev/null; do sleep 10; done

"$PY" train_v2.py --kind two --candidates 16 --data "$DATA" \
    --batch 4 --accum 2 --steps 12231 --warmup 500 \
    --eval-every 1000 --eval-batches 20 --seed 20261130 --bf16 \
    --d-model 2048 --n-groups 8 --group-dim 256 --n-heads 16 \
    --resume "$ROOT/wide256_batch8_probe/latest.pt" \
    --out "$ROOT/wide256_batch8_probe" \
    > "$ROOT/wide256_batch8_resume.log" 2>&1
