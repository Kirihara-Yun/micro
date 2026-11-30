#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/qinzy/micro-tiles.K7DSKT
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data
cd "$ROOT/sglang_source"

# Let the 192-wide scaled MoE finish before occupying the single A100.
while kill -0 2094475 2>/dev/null; do sleep 15; done

# Measure the finished 192-wide checkpoint on an otherwise idle A100 first.
# This is the primary inference result; failure is logged but does not erase
# the independent 256-wide training experiment.
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" compare_generation.py \
    --checkpoint "$ROOT/wide192_50m_two/latest.pt" \
    --prompts "$DATA/val.npy" --prompt-len 32 --requests 8 \
    --decode-batch-size 8 --new-tokens 32 --rounds 3 --bf16 \
    --policies resident staged-joint-pinned staged-async-copy \
    > "$ROOT/wide192_generation_isolated.jsonl" 2> "$ROOT/wide192_generation_isolated.err" \
    || echo "wide192 generation comparison failed; inspect .err" >&2

COMMON=(--data "$DATA" --batch 4 --accum 1 --steps 24462
        --warmup 1000 --eval-every 2000 --eval-batches 20
        --seed 20261130 --bf16 --d-model 2048 --n-groups 8
        --group-dim 256 --n-heads 16)

# 256-wide selected B weights are 8 MiB per batch=8. The one-step
# batch=4 smoke verifies whether training activations fit on this A100.
"$PY" train_v2.py --kind two --candidates 16 "${COMMON[@]}" \
    --stop-after 1 --out "$ROOT/wide256_smoke_two" \
    > "$ROOT/wide256_smoke_two.log" 2>&1

"$PY" train_v2.py --kind two --candidates 16 "${COMMON[@]}" \
    --out "$ROOT/wide256_50m_two" \
    > "$ROOT/wide256_50m_two.log" 2>&1

"$PY" train_v2.py --kind moe --moe-intermediate 608 \
    --moe-gate-scale 8 --moe-down-init-scale 4 "${COMMON[@]}" \
    --out "$ROOT/wide256_50m_moe_scaled" \
    > "$ROOT/wide256_50m_moe_scaled.log" 2>&1
