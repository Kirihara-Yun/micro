"""Fit a fixed GPU block layout from a disjoint decode-route JSONL trace."""

import argparse
import json
from pathlib import Path

import numpy as np


def fit(trace, output, blocks_per_layer):
    with trace.open(encoding="utf-8") as stream:
        metadata = json.loads(next(stream))
        if metadata.get("type") != "metadata":
            raise ValueError("Expected a route-trace metadata header")
        layers = metadata["num_layers"]
        stages = metadata["num_stages"]
        groups = metadata["num_groups"]
        candidates = metadata["num_candidates"]
        total = stages * groups * candidates
        if not 1 <= blocks_per_layer <= total:
            raise ValueError("Invalid blocks_per_layer")
        counts = np.zeros((layers, total), dtype=np.int64)
        for line in stream:
            record = json.loads(line)
            if record.get("type") != "route":
                continue
            layer = record["layer"]
            for stage, chosen in enumerate(record["stages"]):
                for group, candidate in enumerate(chosen):
                    counts[layer, (stage * groups + group) * candidates + candidate] += 1
    selected = np.argsort(-counts, axis=1, kind="stable")[:, :blocks_per_layer].astype(np.int32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, selected=selected,
                        metadata=np.array(json.dumps({"source_trace": str(trace),
                                                       "blocks_per_layer": blocks_per_layer})))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks-per-layer", type=int, required=True)
    args = parser.parse_args()
    selected = fit(args.trace, args.output, args.blocks_per_layer)
    print(json.dumps({"layers": len(selected), "blocks_per_layer": selected.shape[1]}))


if __name__ == "__main__":
    main()
