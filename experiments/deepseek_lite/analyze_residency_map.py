"""Measure how LRU and online frequency distribute HBM slots across layers."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from analyze_cache_optimality import EXPERT_BYTES
from replay_expert_cache import replay_frequency_keys, replay_keys


def analyze(trace, capacity_gib):
    events = [json.loads(line) for line in trace.open(encoding="utf-8")]
    n = len(events)
    slots = int(capacity_gib * 2**30 // EXPERT_BYTES)
    result = {}
    for policy, fn in (("lru", replay_keys), ("frequency", replay_frequency_keys)):
        snapshots = []

        def on_event(index, resident):
            if index >= n and int(events[index - n]["layer"]) == 26:
                counts = Counter(layer for layer, _ in resident)
                snapshots.append([counts.get(layer, 0) for layer in range(1, 27)])

        batches = fn(events * 2, slots, on_event=on_event)
        result[policy] = {
            "pass_misses": [sum(map(len, batches[:n])), sum(map(len, batches[n:]))],
            "mean_resident_experts_by_layer": [
                statistics.mean(row[layer] for row in snapshots)
                for layer in range(26)],
            "snapshots": snapshots,
        }
    return {"trace": str(trace), "capacity_gib": capacity_gib,
            "slots": slots, "steps": len(result["lru"]["snapshots"]),
            "policies": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.trace, args.capacity_gib)
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(json.dumps({"lru": result["policies"]["lru"]["pass_misses"],
                      "frequency": result["policies"]["frequency"]["pass_misses"]}))


if __name__ == "__main__":
    main()
