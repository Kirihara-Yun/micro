"""Create a deterministic untrained checkpoint for execution-shape studies."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from model import ModelConfig
from model_v2 import CausalTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--context", type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(20261129)
    cfg = ModelConfig(
        vocab_size=args.vocab, d_model=args.width * args.groups,
        n_layers=args.layers, n_heads=args.groups, context=args.context,
        n_groups=args.groups, group_dim=args.width, n_candidates=args.candidates,
    )
    model = CausalTransformer(cfg, "two")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": {"config": asdict(cfg), "kind": "two"},
                "model": model.state_dict()}, args.output)
    count = sum(p.numel() for p in model.parameters())
    print(f"parameters={count} candidate_bank_bf16_bytes="
          f"{2 * args.layers * args.groups * args.candidates * args.width**2 * 2}")


if __name__ == "__main__":
    main()
