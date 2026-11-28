"""Replay fixed byte-budget block and extent caches on the held-out token stream."""

import argparse
from collections import Counter, OrderedDict
import json
from math import ceil
from pathlib import Path

from compare_layouts import catalogue, read_trace, route_keys


def load_layouts(path, meta):
    with path.open(encoding="utf-8") as stream:
        plans = json.load(stream)
    if plans["schema"] != "micro-layouts-v1" or plans["trace"] != meta:
        raise ValueError("Layout was built for a different trace or schema")
    extent = plans["extent_bytes"]
    slots = plans["slots_per_extent"]
    allowed = set(catalogue(meta))
    fit_ids = set(plans["fit_request_ids"])
    if slots != extent // meta["block_bytes"] or slots < 1:
        raise ValueError("Invalid layout extent geometry")
    if not 0 < len(fit_ids) < meta["requests"] or not fit_ids <= set(range(meta["requests"])):
        raise ValueError("Invalid fit request set")
    layouts = {}
    for name, layers in plans["layouts"].items():
        if len(layers) != meta["num_layers"]:
            raise ValueError(f"{name}: wrong number of layers")
        mappings = []
        for layer in layers:
            keys = [tuple(item) for item in layer]
            if len(keys) != len(allowed) or set(keys) != allowed:
                raise ValueError(f"{name}: layer is not a permutation of the weight catalogue")
            mappings.append({key: index // slots for index, key in enumerate(keys)})
        layouts[name] = mappings
    return extent, fit_ids, layouts


def warm_ranking(rows, layout, cache_unit):
    counts = [Counter() for _ in layout]
    for _, layer, stages in rows:
        blocks = [block for stage in route_keys(stages) for block in stage]
        units = {layout[layer][block] for block in blocks} if cache_unit == "extent" else blocks
        counts[layer].update(units)
    return [sorted(layer, key=lambda unit: (-layer[unit], unit)) for layer in counts]


def replay(rows, layout, block_bytes, extent_bytes, budget_bytes, cache_unit, reset_per_request,
           ranking=None):
    unit_bytes = extent_bytes if cache_unit == "extent" else block_bytes
    capacity = budget_bytes // unit_bytes
    def initialize():
        if ranking is None:
            return [OrderedDict() for _ in layout]
        return [OrderedDict.fromkeys(reversed(layer[:capacity])) for layer in ranking]

    resident = initialize()
    max_resident = [len(cache) for cache in resident]
    previous = None
    counts = Counter()
    reads_by_token = [0] * (len(rows) // len(layout))
    for index, (request, layer, stages) in enumerate(rows):
        if reset_per_request and previous is not None and request != previous:
            resident = initialize()
        previous = request
        blocks_by_stage = route_keys(stages)
        cache = resident[layer]
        mapping = layout[layer]
        accessed = {}
        fresh_reads = set()
        # Evaluate misses against residency at invocation start, then commit
        # the invocation's access order. Transient delivery is outside this LRU.
        for stage, blocks in enumerate(blocks_by_stage):
            for block in blocks:
                extent = mapping[block]
                unit = extent if cache_unit == "extent" else block
                counts["requested_blocks"] += 1
                if unit in cache:
                    counts["resident_block_hits"] += 1
                elif extent not in fresh_reads:
                    fresh_reads.add(extent)
                    counts["disk_requests"] += 1
                    if stage == 0:
                        counts["first_stage_disk_requests"] += 1
                accessed.pop(unit, None)
                accessed[unit] = None
        for unit in accessed:
            cache[unit] = None
            cache.move_to_end(unit)
        while len(cache) > capacity:
            cache.popitem(last=False)
        max_resident[layer] = max(len(cache), max_resident[layer])
        reads_by_token[index // len(layout)] += len(fresh_reads)

    p95 = sorted(reads_by_token)[ceil(0.95 * len(reads_by_token)) - 1]
    return dict(
        held_out_layer_tokens=len(rows), cache_unit=cache_unit,
        capacity_units_per_layer=capacity, bytes_per_cache_unit=unit_bytes,
        usable_cache_budget_bytes_per_layer=capacity * unit_bytes,
        peak_resident_bytes_by_layer=[count * unit_bytes for count in max_resident],
        resident_block_hit_fraction=counts["resident_block_hits"] / counts["requested_blocks"],
        first_stage_requests_per_layer_token=counts["first_stage_disk_requests"] / len(rows),
        requests_per_layer_token=counts["disk_requests"] / len(rows),
        read_bytes_per_layer_token=counts["disk_requests"] * extent_bytes / len(rows),
        p95_read_bytes_per_token=p95 * extent_bytes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("--budget-bytes-per-layer", type=int, nargs="+", required=True)
    parser.add_argument("--reset-per-request", action="store_true")
    parser.add_argument("--warm-start", action="store_true", help="Seed LRU from fit request frequencies")
    args = parser.parse_args()
    budgets = args.budget_bytes_per_layer
    if min(budgets) < 0 or len(budgets) != len(set(budgets)):
        parser.error("Budgets must be distinct and nonnegative")
    meta, rows = read_trace(args.trace)
    extent_bytes, fit_ids, layouts = load_layouts(args.layouts, meta)
    held_out = [row for row in rows if row[0] not in fit_ids]
    fitted = [row for row in rows if row[0] in fit_ids]
    rankings = {
        (name, unit): warm_ranking(fitted, layout, unit)
        for name, layout in layouts.items()
        for unit in ("block", "extent")
    } if args.warm_start else {}
    results = []
    for budget in budgets:
        for name, layout in layouts.items():
            for cache_unit in ("block", "extent"):
                result = replay(held_out, layout, meta["block_bytes"], extent_bytes,
                                budget, cache_unit, args.reset_per_request,
                                ranking=rankings.get((name, cache_unit)))
                results.append(dict(layout=name, budget_bytes_per_layer=budget, **result))
    print(json.dumps(dict(
        scope="offline one host cache tier; exact extent accounting; no I/O timing",
        extent_bytes=extent_bytes, block_bytes=meta["block_bytes"],
        reset_per_request=args.reset_per_request, warm_start=args.warm_start, trace=meta,
        held_out_requests=meta["requests"] - len(fit_ids), results=results,
    ), indent=2))


if __name__ == "__main__":
    main()
