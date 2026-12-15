"""Resumable paired training for the control and depth-carried A/B variants."""

import argparse
import os
from pathlib import Path
import sys

SOURCE = Path(os.environ.get(
    "MICRO_VERTICAL_BASE",
    Path(__file__).resolve().parents[1] / "research_composed_operators",
))
sys.path.insert(0, str(SOURCE))

import train_v2  # noqa: E402
from model_vertical import VerticalTransformer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("two", "two_vertical_carry",
                                           "two_vertical_shared_a",
                                           "two_vertical_carry_shared_a"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=2048)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--n-groups", type=int, default=8)
    parser.add_argument("--group-dim", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=16)
    parser.add_argument("--moe-intermediate", type=int)
    parser.add_argument("--moe-gate-scale", type=float)
    parser.add_argument("--moe-down-init-scale", type=float)
    parser.add_argument("--route-unique-coef", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.accum, args.eval_every,
           args.eval_batches, args.save_every, args.candidates) < 1:
        parser.error("Training counts must be positive")
    if args.warmup < 0 or args.route_unique_coef:
        parser.error("Warmup must be nonnegative; unique objective is not used in this study")
    train_v2.CausalTransformer = VerticalTransformer
    train_v2.run(args, candidates=args.candidates)


if __name__ == "__main__":
    main()
