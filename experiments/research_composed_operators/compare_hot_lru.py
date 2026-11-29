"""Compare a fitted static hot set with same-capacity cold-start LRU on one trace."""

import argparse
import json

import numpy as np

from analyze_routes import cache_misses, layer_accesses
from measure_hot_coverage import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout")
    parser.add_argument("trace")
    parser.add_argument("--block-bytes", type=int, required=True)
    args = parser.parse_args()
    with np.load(args.layout, allow_pickle=False) as source:
        capacity = source["selected"].shape[1]
    with np.load(args.trace, allow_pickle=False) as source:
        choices = source["choices"]
        metadata = json.loads(str(source["metadata"]))
    access_order = metadata.get("access_order")
    if access_order is None:
        access_order = ("prefill_batch_stage_major" if "position" in metadata["trace_order"]
                        else "decode_batch_stage_major")
    batch_size = metadata.get("batch_size", metadata["rows"])
    lru_misses = sum(cache_misses(layer_accesses(
        choices, layer, metadata["n_candidates"], access_order, batch_size), capacity)
        for layer in range(choices.shape[0]))
    static = measure(args.layout, args.trace, args.block_bytes)
    print(json.dumps({"trace": args.trace, "capacity_blocks_per_layer": capacity,
                      "accesses": static["accesses"], "lru_misses": lru_misses,
                      "lru_miss_fraction": lru_misses / static["accesses"],
                      "fitted_static_misses": static["host_reads"],
                      "fitted_static_miss_fraction": static["host_read_fraction"]}))


if __name__ == "__main__":
    main()
