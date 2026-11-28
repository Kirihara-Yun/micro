"""Compare aligned weight layouts on held-out routed requests, without timing I/O."""

import argparse
from collections import Counter
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from random import Random


def read_trace(path):
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if meta["type"] != "metadata" or meta["schema"] != "micro-routes-v1":
            raise ValueError(f"{path}: unsupported trace")
        fields = ("requests", "prompt_len", "decode_steps", "num_layers", "num_stages",
                  "num_groups", "num_candidates", "block_bytes")
        if any(type(meta[key]) is not int or meta[key] < 1 for key in fields):
            raise ValueError(f"{path}: invalid trace dimensions")
        rows = []
        for line in stream:
            row = json.loads(line)
            request, token = divmod(len(rows), meta["num_layers"] * meta["decode_steps"])
            step, layer = divmod(token, meta["num_layers"])
            if (row["type"], row["request"], row["position"], row["layer"]) != (
                "route", request, meta["prompt_len"] + step, layer
            ):
                raise ValueError(f"{path}: missing or out-of-order route at row {len(rows) + 2}")
            stages = row["stages"]
            if len(stages) != meta["num_stages"] or any(
                len(stage) != meta["num_groups"] or any(
                    type(value) is not int or not 0 <= value < meta["num_candidates"] for value in stage
                ) for stage in stages
            ):
                raise ValueError(f"{path}: invalid candidate IDs at row {len(rows) + 2}")
            rows.append((request, layer, stages))
        if len(rows) != meta["requests"] * meta["decode_steps"] * meta["num_layers"]:
            raise ValueError(f"{path}: row count differs from metadata")
        return meta, rows


def catalogue(meta):
    return [
        (stage, group, candidate)
        for stage in range(meta["num_stages"])
        for group in range(meta["num_groups"])
        for candidate in range(meta["num_candidates"])
    ]


def route_keys(stages):
    return [
        [(stage, group, candidate) for group, candidate in enumerate(candidates)]
        for stage, candidates in enumerate(stages)
    ]


def pack(keys, slots, calls):
    frequency = Counter()
    coactivation = Counter()
    for call in calls:
        frequency.update(call)
        coactivation.update(combinations(sorted(call), 2))
    pending = set(keys)
    ordered = []
    while pending:
        page = []
        for _ in range(min(slots, len(pending))):
            key = min(pending, key=lambda key: (
                -sum(coactivation[tuple(sorted((key, other)))] for other in page),
                -frequency[key], key,
            ))
            page.append(key)
            pending.remove(key)
        ordered.extend(page)
    return ordered


def evaluate(meta, rows, order, slots, extent_bytes):
    maps = [{key: index // slots for index, key in enumerate(keys)} for keys in order]
    counts = {key: [] for key in ("first_extent_reads", "stage_extent_reads", "joint_extent_reads")}
    for _, layer, stages in rows:
        extents = [set(maps[layer][key] for key in stage) for stage in route_keys(stages)]
        counts["first_extent_reads"].append(len(extents[0]))
        counts["stage_extent_reads"].append(sum(map(len, extents)))
        counts["joint_extent_reads"].append(len(set.union(*extents)))
    stats = dict(layer_token_calls=len(rows),
                 useful_bytes_per_layer_token=meta["num_stages"] * meta["num_groups"] * meta["block_bytes"],
                 allocated_bytes=meta["num_layers"] * ((len(order[0]) + slots - 1) // slots) * extent_bytes)
    for key, samples in counts.items():
        mean = sum(samples) / len(samples)
        stats[key + "_per_layer_token"] = mean
        stats[key + "_p95_per_layer_token"] = sorted(samples)[ceil(0.95 * len(samples)) - 1]
        stats[key.replace("extent_reads", "bytes") + "_per_layer_token"] = mean * extent_bytes
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--fit-requests", type=int, required=True)
    parser.add_argument("--split-seed", type=int, help="Shuffle whole requests before splitting")
    parser.add_argument("--extent-bytes", type=int, default=16384)
    parser.add_argument("--write-layouts", type=Path, help="Write ordered block IDs for physical replay")
    args = parser.parse_args()
    meta, rows = read_trace(args.trace)
    if not 0 < args.fit_requests < meta["requests"]:
        parser.error("Fit and held-out splits both need at least one complete request")
    if args.extent_bytes < meta["block_bytes"] or args.extent_bytes & (args.extent_bytes - 1):
        parser.error("Extent size must be a power of two that fits one complete block")
    slots = args.extent_bytes // meta["block_bytes"]
    keys = catalogue(meta)
    request_ids = list(range(meta["requests"]))
    if args.split_seed is not None:
        Random(args.split_seed).shuffle(request_ids)
    fit = set(request_ids[:args.fit_requests])
    calls = [[] for _ in range(meta["num_layers"])]
    held_out = []
    for row in rows:
        request, layer, stages = row
        if request in fit:
            calls[layer].append([key for stage in route_keys(stages) for key in stage])
        else:
            held_out.append(row)
    packed = [pack(keys, slots, layer_calls) for layer_calls in calls]
    stage_keys = [[key for key in keys if key[0] == stage] for stage in range(meta["num_stages"])]
    stage_major = [
        [
            key
            for stage, candidates in enumerate(stage_keys)
            for key in pack(
                candidates, slots, ([key for key in call if key[0] == stage] for call in layer_calls)
            )
        ]
        for layer_calls in calls
    ]
    by_candidate = sorted(keys, key=lambda key: (key[0], key[2], key[1]))
    by_frequency = []
    randomized = []
    rng = Random(0)
    for layer_calls in calls:
        frequency = Counter(key for call in layer_calls for key in call)
        by_frequency.append(sorted(keys, key=lambda key: (-frequency[key], key)))
        shuffled = list(keys)
        rng.shuffle(shuffled)
        randomized.append(shuffled)
    orders = {
        "canonical": [keys] * meta["num_layers"],
        "candidate_striped": [by_candidate] * meta["num_layers"],
        "frequency": by_frequency,
        "random_seed_0": randomized,
        "stage_major_coactivation": stage_major,
        "coactivation": packed,
    }
    result = dict(
        scope="offline fixed-extent accounting; no cross-token cache, latency or physical reads",
        trace=meta, split_seed=args.split_seed, fit_requests=args.fit_requests,
        held_out_requests=meta["requests"] - args.fit_requests,
        extent_bytes=args.extent_bytes, slots_per_extent=slots,
        layouts={name: evaluate(meta, held_out, order, slots, args.extent_bytes)
                 for name, order in orders.items()},
    )
    if args.write_layouts is not None:
        with args.write_layouts.open("x", encoding="utf-8") as stream:
            json.dump(
                dict(schema="micro-layouts-v1", trace=meta, extent_bytes=args.extent_bytes,
                     block_bytes=meta["block_bytes"], slots_per_extent=slots,
                     fit_request_ids=sorted(fit), layouts=orders),
                stream,
            )
            stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
