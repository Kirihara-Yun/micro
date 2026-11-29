"""Replay LRU and offline optimal cache admission on exact routed-block traces."""

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

from analyze_routes import cache_misses, layer_accesses


def belady_misses(accesses, capacity):
    if capacity == 0:
        return len(accesses)
    next_uses = [len(accesses)] * len(accesses)
    last = {}
    for i in range(len(accesses) - 1, -1, -1):
        key = int(accesses[i])
        next_uses[i] = last.get(key, len(accesses))
        last[key] = i
    cache = {}
    farthest = []
    misses = 0
    for key, next_use in zip(accesses, next_uses):
        key = int(key)
        if key in cache:
            cache[key] = next_use
            heapq.heappush(farthest, (-next_use, key))
            continue
        misses += 1
        if len(cache) < capacity:
            cache[key] = next_use
            heapq.heappush(farthest, (-next_use, key))
            continue
        while farthest:
            negative_next, victim = farthest[0]
            if cache.get(victim) == -negative_next:
                break
            heapq.heappop(farthest)
        victim_next = -farthest[0][0]
        if next_use >= victim_next:
            # A miss still loads the candidate for this use; it need not
            # displace a more useful resident candidate afterward.
            continue
        heapq.heappop(farthest)
        del cache[victim]
        cache[key] = next_use
        heapq.heappush(farthest, (-next_use, key))
    return misses


def analyze(path, capacities):
    with np.load(path, allow_pickle=False) as trace:
        choices = trace["choices"].astype(np.int32)
        metadata = json.loads(str(trace["metadata"]))
    accesses = [layer_accesses(choices, layer, metadata["n_candidates"],
                              metadata["access_order"], metadata["batch_size"])
                for layer in range(metadata["n_layers"])]
    total = sum(len(sequence) for sequence in accesses)
    output = []
    for capacity in capacities:
        lru = sum(cache_misses(sequence, capacity) for sequence in accesses)
        optimal = sum(belady_misses(sequence, capacity) for sequence in accesses)
        if optimal > lru:
            raise AssertionError("Offline optimum exceeded LRU")
        output.append({"blocks_per_layer": capacity,
                       "lru_miss_rate": lru / total,
                       "offline_optimal_miss_rate": optimal / total})
    return {"trace": str(path), "metadata": metadata, "access_count": total,
            "cache_bounds": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacities", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.trace, args.capacities)
    body = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
