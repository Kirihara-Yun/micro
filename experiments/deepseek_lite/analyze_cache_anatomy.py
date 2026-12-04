"""Break expert demand and cache misses down by layer and decode quarter."""

import argparse
import json
from collections import Counter
from pathlib import Path

from analyze_cache_optimality import EXPERT_BYTES, event_keys, offline_misses
from replay_expert_cache import replay_frequency_keys, replay_keys


def analyze(path, capacity_gib):
    events = [json.loads(line) for line in path.open(encoding="utf-8")]
    n = len(events)
    steps = max(int(event["step"]) for event in events) + 1
    slots = int(capacity_gib * 2**30 // EXPERT_BYTES)
    repeated = events * 2
    lru = [len(x) for x in replay_keys(repeated, slots)][n:]
    frequency = [len(x) for x in replay_frequency_keys(repeated, slots)][n:]
    hindsight = offline_misses(event_keys(repeated), slots)[n:]
    result = {policy: {"by_layer": [0] * 26, "by_quarter": [0] * 4}
              for policy in ("lru", "frequency", "hindsight")}
    demand = [0] * 26
    hist = [Counter() for _ in range(26)]
    for index, event in enumerate(events):
        layer = int(event["layer"]) - 1
        step = int(event["step"])
        unique = set(expert for row in event["expert_ids"] for expert in row)
        demand[layer] += len(unique)
        hist[layer].update(unique)
        quarter = min(3, step * 4 // steps)
        for policy, misses in (("lru", lru), ("frequency", frequency),
                               ("hindsight", hindsight)):
            result[policy]["by_layer"][layer] += misses[index]
            result[policy]["by_quarter"][quarter] += misses[index]
    return {
        "case": path.parent.name, "day": int(path.parts[-4][3:]),
        "steps": steps, "capacity_gib": capacity_gib,
        "demand_unique_per_event_by_layer": [v / steps for v in demand],
        "top8_expert_demand_share_by_layer": [
            sum(value for _, value in counter.most_common(8)) / sum(counter.values())
            for counter in hist],
        "misses": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [analyze(path, args.capacity_gib)
            for path in sorted(args.root.glob("day*/cases/*/routes.jsonl"))]
    encoded = json.dumps({"rows": rows}, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
