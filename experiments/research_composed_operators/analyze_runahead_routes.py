"""Measure whether fitted-hot misses differ among requests in each decode step."""

import argparse
import json

import numpy as np


def analyze(layout_path, trace_path):
    with np.load(layout_path, allow_pickle=False) as source:
        hot = source["selected"]
    with np.load(trace_path, allow_pickle=False) as source:
        choices = source["choices"]
        metadata = json.loads(str(source["metadata"]))
    layers, stages, rows, steps, groups = choices.shape
    candidates = metadata["n_candidates"]
    if hot.shape[0] != layers or rows % metadata["batch_size"]:
        raise ValueError("layout/trace dimensions incompatible")
    offsets = ((np.arange(stages)[:, None, None, None] * groups
                + np.arange(groups)[None, None, None, :]) * candidates)
    keys = choices + offsets[None]
    misses = np.empty((layers, rows, steps), dtype=np.int32)
    for layer in range(layers):
        misses[layer] = (~np.isin(keys[layer], hot[layer])).sum(axis=(0, 3))
    batch = metadata["batch_size"]
    windows = misses.reshape(layers, rows // batch, batch, steps).transpose(0, 1, 3, 2)
    any_cold = windows > 0
    mixed = np.any(any_cold, axis=-1) & ~np.all(any_cold, axis=-1)
    return {"layers": layers, "rows": rows, "steps": steps, "batch": batch,
            "candidate_reads_per_request_layer_step": stages * groups,
            "mean_cold_reads": float(windows.mean()),
            "max_cold_reads": int(windows.max()),
            "fraction_windows_with_mixed_hit_and_miss_requests": float(mixed.mean()),
            "fraction_windows_all_hit": float((~any_cold).all(axis=-1).mean()),
            "fraction_windows_all_miss_some": float(any_cold.all(axis=-1).mean()),
            "per_layer_mixed_fraction": [float(row.mean()) for row in mixed]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout")
    parser.add_argument("trace")
    args = parser.parse_args()
    print(json.dumps(analyze(args.layout, args.trace), indent=2))


if __name__ == "__main__":
    main()
