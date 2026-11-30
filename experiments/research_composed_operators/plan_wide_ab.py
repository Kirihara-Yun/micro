"""Report parameter-matched MoE controls for wider A/B candidate matrices."""

import argparse
import json
from dataclasses import replace

from model import ModelConfig
from model_v2 import CausalTransformer


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths", nargs="+", type=int, default=[192, 256])
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--candidates", type=int, default=16)
    args = p.parse_args()
    for width in args.widths:
        d = args.groups * width
        cfg = replace(ModelConfig(), d_model=d, n_groups=args.groups,
                      group_dim=width, n_heads=16, n_candidates=args.candidates)
        two = count(CausalTransformer(cfg, "two"))
        reference_intermediate = 128
        reference = count(CausalTransformer(replace(
            cfg, moe_intermediate=reference_intermediate), "moe"))
        per_intermediate = cfg.n_layers * cfg.n_experts * cfg.d_model * 3
        base = reference - per_intermediate * reference_intermediate
        controls = [(abs(base + per_intermediate * intermediate - two),
                     intermediate, base + per_intermediate * intermediate)
                    for intermediate in range(128, 2049, 32)]
        _, matched_intermediate, moe = min(controls)
        block_bytes = width * width * 2
        print(json.dumps({"width": width, "d_model": d, "groups": args.groups,
                          "candidates_per_group_stage": args.candidates,
                          "two_parameters": two,
                          "moe_matched_intermediate": matched_intermediate,
                          "moe_parameters": moe,
                          "parameter_gap_fraction": abs(moe - two) / two,
                          "selected_stage_bytes_per_token": args.groups * block_bytes,
                          "b_transfer_bytes_per_batch8": 8 * args.groups * block_bytes}),
              flush=True)


if __name__ == "__main__":
    main()
