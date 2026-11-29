"""Count logical host and hot-set block reads for a fixed hot layout."""

import argparse
import json
from pathlib import Path

import numpy as np


def measure(layout_path, trace_path, block_bytes):
    with np.load(layout_path, allow_pickle=False) as archive:
        hot = archive["selected"].astype(np.int32)
        layout = json.loads(str(archive["metadata"]))
    with np.load(trace_path, allow_pickle=False) as archive:
        choices = archive["choices"].astype(np.int32)
        trace = json.loads(str(archive["metadata"]))
    layers, stages, rows, steps, groups = choices.shape
    candidates = trace["n_candidates"]
    if (hot.shape[0] != layers or layout["n_stages"] != stages
            or layout["n_groups"] != groups or layout["n_candidates"] != candidates):
        raise ValueError("Hot layout and route trace have different model dimensions")
    per_layer = []
    for layer in range(layers):
        offsets = ((np.arange(stages)[:, None, None, None] * groups
                    + np.arange(groups)[None, None, None, :]) * candidates)
        keys = (choices[layer] + offsets).reshape(-1)
        hits = int(np.isin(keys, hot[layer]).sum())
        per_layer.append({"layer": layer, "accesses": len(keys),
                          "hot_hits": hits, "host_reads": len(keys) - hits})
    accesses = sum(item["accesses"] for item in per_layer)
    misses = sum(item["host_reads"] for item in per_layer)
    return {
        "layout": str(layout_path), "trace": str(trace_path),
        "layout_sha256": layout["indices_sha256"],
        "forward_mode": trace["forward_mode"],
        "rows": rows, "steps": steps,
        "block_bytes": block_bytes, "hot_capacity_bytes": hot.size * block_bytes,
        "full_bank_bytes": layers * stages * groups * candidates * block_bytes,
        "accesses": accesses, "host_reads": misses,
        "host_read_fraction": misses / accesses,
        "logical_host_read_bytes": misses * block_bytes,
        "logical_all_mapped_bytes": accesses * block_bytes,
        "per_layer": per_layer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--block-bytes", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = measure(args.layout, args.trace, args.block_bytes)
    body = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
