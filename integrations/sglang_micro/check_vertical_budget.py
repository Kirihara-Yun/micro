"""Verify two A/B models use the same shape and GPU candidate budget."""

import argparse
import json
from pathlib import Path

import numpy as np


def inspect(model, layout):
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    with np.load(layout, allow_pickle=False) as archive:
        selected = archive["selected"]
    layers = config["n_layer"]
    total_keys = 2 * config["n_groups"] * config["n_candidates"]
    if (selected.ndim != 2 or selected.shape[0] != layers or
            selected.dtype.kind not in "iu"):
        raise ValueError(f"Invalid layer layout: {layout}")
    for row in selected:
        keys = row[row >= 0]
        if (not len(keys) or len(set(keys.tolist())) != len(keys) or
                np.any(keys >= total_keys) or np.any(row < -1)):
            raise ValueError(f"Invalid candidate keys: {layout}")
    block_bytes = config["group_dim"] ** 2 * 2
    slots = int((selected >= 0).sum())
    return config, {"slots": slots, "resident_candidate_bytes": slots * block_bytes,
                    "slots_by_layer": (selected >= 0).sum(axis=1).tolist()}


def check(control_model, carry_model, control_layout, carry_layout):
    control, c = inspect(control_model, control_layout)
    carry, v = inspect(carry_model, carry_layout)
    for name in ("vocab_size", "n_embd", "n_layer", "n_head", "n_positions",
                 "n_groups", "group_dim", "n_candidates"):
        if control[name] != carry[name]:
            raise ValueError(f"Model shape differs: {name}")
    if carry.get("micro_kind") != "two_vertical_carry":
        raise ValueError("Carried export is missing its model kind")
    if c["resident_candidate_bytes"] != v["resident_candidate_bytes"]:
        raise ValueError("GPU candidate budgets differ")
    return {"control": c, "carry": v,
            "candidate_budget_bytes": c["resident_candidate_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control_model", "carry_model", "control_layout", "carry_layout"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.control_model, args.carry_model,
                           args.control_layout, args.carry_layout), indent=2))


if __name__ == "__main__":
    main()
