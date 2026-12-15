"""Replay adaptive A/B candidate residency on held-out decode routes.

The initial GPU slots exactly match the fitted static-hot layout. A fraction of
those slots can then admit newly selected candidates. The CPU bank retains all
weights, so eviction never writes a candidate back to the host.
"""

import argparse
from collections import Counter, OrderedDict, defaultdict
import json
from pathlib import Path

import numpy as np


def load_routes(path: Path):
    with path.open(encoding="utf-8") as stream:
        metadata = json.loads(next(stream))
        if metadata.get("type") != "metadata" or metadata.get("schema") != "micro-routes-v1":
            raise ValueError("Expected micro-routes-v1 metadata")
        windows = defaultdict(list)
        counts = defaultdict(Counter)
        for line in stream:
            row = json.loads(line)
            if row.get("type") != "route":
                continue
            layer = row["layer"]
            stages = row["stages"]
            groups = metadata["num_groups"]
            candidates = metadata["num_candidates"]
            if len(stages) != metadata["num_stages"] or any(len(ids) != groups for ids in stages):
                raise ValueError("Route shape does not match metadata")
            keys = [((stage * groups + group) * candidates + candidate)
                    for stage, ids in enumerate(stages)
                    for group, candidate in enumerate(ids)]
            window = (layer, row["position"])
            windows[window].extend(keys)
            counts[layer].update(keys)
    return metadata, windows, counts


def replay_layer(windows, initial, locked_count, calibration_counts):
    selected = set(initial)
    ordered = sorted(initial, key=lambda key: (-calibration_counts[key], key))
    locked = set(ordered[:locked_count])
    adaptive = OrderedDict((key, None) for key in reversed(ordered[locked_count:]))
    capacity = len(initial) - locked_count
    misses = 0
    unique_requests = 0
    for keys in windows:
        # A/B's decode delivery deduplicates repeated requests in one step.
        needed = list(dict.fromkeys(keys))
        unique_requests += len(needed)
        for key in needed:
            if key in locked:
                continue
            if key in adaptive:
                adaptive.move_to_end(key)
                continue
            misses += 1
            if capacity:
                if len(adaptive) == capacity:
                    adaptive.popitem(last=False)
                adaptive[key] = None
    return {"cold_fetches": misses, "unique_candidate_requests": unique_requests,
            "initial_slots": len(selected), "locked_slots": locked_count}


def analyze(calibration: Path, heldout: Path, layout_path: Path, locked_fractions):
    cal_meta, _, cal_counts = load_routes(calibration)
    held_meta, held_windows, _ = load_routes(heldout)
    for field in ("kind", "num_layers", "num_stages", "num_groups", "num_candidates", "block_bytes"):
        if cal_meta[field] != held_meta[field]:
            raise ValueError(f"Calibration and held-out traces disagree on {field}")
    if cal_meta["checkpoint_sha256"] != held_meta["checkpoint_sha256"]:
        raise ValueError("Traces use different checkpoints")
    if cal_meta["row_offset"] == held_meta["row_offset"]:
        raise ValueError("Held-out trace uses the calibration row offset")

    with np.load(layout_path, allow_pickle=False) as archive:
        layout = archive["selected"].copy()
    if layout.shape[0] != held_meta["num_layers"]:
        raise ValueError("Layout layer count differs")
    initial = [[int(key) for key in row if key >= 0] for row in layout]
    if any(len(keys) != len(set(keys)) for keys in initial):
        raise ValueError("Layout has repeated candidate keys")

    grouped = defaultdict(list)
    for (layer, position), keys in sorted(held_windows.items()):
        grouped[layer].append((position, keys))
    results = []
    for fraction in locked_fractions:
        if not 0 <= fraction <= 1:
            raise ValueError("Locked fractions must be in [0, 1]")
        layers = []
        for layer, keys in enumerate(initial):
            ordered_windows = [window for _, window in sorted(grouped[layer])]
            layers.append(replay_layer(ordered_windows, keys, round(len(keys) * fraction),
                                       cal_counts[layer]))
        fetches = sum(row["cold_fetches"] for row in layers)
        requests = sum(row["unique_candidate_requests"] for row in layers)
        results.append({"locked_fraction": fraction, "cold_fetches": fetches,
                        "cold_fetch_fraction": fetches / requests,
                        "cold_bytes_lower_bound": fetches * held_meta["block_bytes"],
                        "per_layer_cold_fetches": [row["cold_fetches"] for row in layers]})
    return {"calibration": str(calibration), "heldout": str(heldout),
            "layout": str(layout_path), "heldout_requests": held_meta["requests"],
            "heldout_route_mode": held_meta["route_mode"],
            "hot_slots_total": sum(map(len, initial)), "block_bytes": held_meta["block_bytes"],
            "policies": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--locked-fractions", type=float, nargs="+", default=[0, .25, .5, .75, 1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.calibration, args.heldout, args.layout, args.locked_fractions)
    body = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
