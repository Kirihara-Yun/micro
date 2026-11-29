"""Choose an equal number of resident candidate blocks per layer from a route trace."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fit(trace_path, output, blocks_per_layer):
    with np.load(trace_path, allow_pickle=False) as trace:
        choices = trace["choices"].astype(np.int64)
        source = json.loads(str(trace["metadata"]))
    layers, stages, _rows, _steps, groups = choices.shape
    candidates = source["n_candidates"]
    bank_blocks = stages * groups * candidates
    if not 1 <= blocks_per_layer <= bank_blocks:
        raise ValueError("blocks_per_layer must fit in one layer's bank")
    selected = np.empty((layers, blocks_per_layer), dtype=np.int32)
    for layer in range(layers):
        offsets = ((np.arange(stages)[:, None, None, None] * groups
                    + np.arange(groups)[None, None, None, :]) * candidates)
        ids = (choices[layer] + offsets).reshape(-1)
        counts = np.bincount(ids, minlength=bank_blocks)
        selected[layer] = np.argsort(-counts, kind="stable")[:blocks_per_layer]
    metadata = {
        "trace": str(trace_path), "source_checkpoint": source["checkpoint"],
        "source_input_sha256": source.get("fed_token_sha256", source.get("token_sha256")),
        "n_layers": layers, "n_stages": stages, "n_groups": groups,
        "n_candidates": candidates, "blocks_per_layer": blocks_per_layer,
        "indices_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, selected=selected, metadata=np.array(json.dumps(metadata)))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks-per-layer", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(fit(args.trace, args.output, args.blocks_per_layer)))


if __name__ == "__main__":
    main()
