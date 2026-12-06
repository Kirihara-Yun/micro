"""Measure how many existing A choices cover a trained model's decode routes."""

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(path, budgets):
    with path.open(encoding="utf-8") as stream:
        metadata = json.loads(next(stream))
        if metadata.get("type") != "metadata" or metadata["num_stages"] != 2:
            raise ValueError("Expected a two-stage route trace")
        counts = np.zeros((metadata["num_layers"], 2, metadata["num_groups"],
                           metadata["num_candidates"]), dtype=np.int64)
        for line in stream:
            row = json.loads(line)
            if row.get("type") != "route":
                continue
            for stage, candidates in enumerate(row["stages"]):
                for group, candidate in enumerate(candidates):
                    counts[row["layer"], stage, group, candidate] += 1
    sorted_counts = np.sort(counts, axis=-1)[..., ::-1]
    totals = counts.sum(axis=(0, 2, 3))
    result = {"source": str(path), "total_routes_per_stage": totals.tolist(), "coverage": {}}
    for budget in budgets:
        if not 1 <= budget <= metadata["num_candidates"]:
            raise ValueError("Budget exceeds candidate count")
        covered = sorted_counts[..., :budget].sum(axis=(0, 2, 3))
        result["coverage"][budget] = (covered / totals).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=(1, 2, 4, 8, 16))
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.budgets), indent=2))


if __name__ == "__main__":
    main()
