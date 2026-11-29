"""Replay a cache policy that sees the current decode batch's A/B routes."""

import argparse
from collections import OrderedDict, defaultdict, deque
import json
from pathlib import Path

import numpy as np

from analyze_routes import cache_misses


def decode_windows(choices, layer, candidates, batch_size):
    stages, rows, steps, groups = choices[layer].shape
    offsets = ((np.arange(stages)[:, None, None, None] * groups
                + np.arange(groups)[None, None, None, :]) * candidates)
    mapped = choices[layer].astype(np.int32) + offsets
    for first in range(0, rows, batch_size):
        batch = mapped[:, first:first + batch_size]
        for step in range(steps):
            yield batch[:, :, step, :].reshape(-1)


def batch_known_misses(windows, capacity):
    if capacity == 0:
        return sum(len(window) for window in windows)
    cache = OrderedDict()
    misses = 0
    for window in windows:
        future = defaultdict(deque)
        for i, key in enumerate(window):
            future[int(key)].append(i)
        for key in window:
            key = int(key)
            future[key].popleft()
            if key in cache:
                cache.move_to_end(key)
                continue
            misses += 1
            if len(cache) < capacity:
                cache[key] = None
                continue
            end = len(window)
            new_next = future[key][0] if future[key] else end
            # OrderedDict preserves LRU order, so tied candidates evict the
            # least recently used. Only this batch's routes are visible.
            victim = max(cache, key=lambda item: future[item][0] if future[item] else end)
            victim_next = future[victim][0] if future[victim] else end
            if new_next == end and victim_next < end:
                continue
            del cache[victim]
            cache[key] = None
    return misses


def analyze(path, capacities):
    with np.load(path, allow_pickle=False) as trace:
        choices = trace["choices"]
        metadata = json.loads(str(trace["metadata"]))
    if metadata["access_order"] != "decode_batch_stage_major":
        raise ValueError("Requires a decode route trace")
    windows = [list(decode_windows(choices, layer, metadata["n_candidates"],
                                   metadata["batch_size"]))
               for layer in range(metadata["n_layers"])]
    total = sum(len(window) for layer_windows in windows for window in layer_windows)
    result = []
    for capacity in capacities:
        lru = sum(cache_misses(np.concatenate(layer_windows), capacity)
                  for layer_windows in windows)
        known = sum(batch_known_misses(layer_windows, capacity)
                    for layer_windows in windows)
        result.append({"blocks_per_layer": capacity, "lru_miss_rate": lru / total,
                       "batch_known_miss_rate": known / total})
    return {"trace": str(path), "metadata": metadata,
            "access_count": total, "cache": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacities", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.trace, args.capacities)
    body = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
