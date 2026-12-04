"""Test whether yesterday's expert frequencies help tomorrow's same workload.

Reserve frequent experts from day 1 and use batch-protected LRU for remaining
slots. All reported misses are from day 2/3 route traces; the static preload is
counted separately. This is a policy probe, not integrated model inference.
"""

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path

from analyze_cache_optimality import EXPERT_BYTES, event_keys


def read_keys(path):
    return event_keys(json.loads(line) for line in path.open(encoding="utf-8"))


def profile_cache(train, test, slots, fraction):
    max_event = max(map(len, test))
    static_slots = min(int(slots * fraction), slots - max_event)
    counts = Counter(key for event in train for key in event)
    hot = {key for key, _ in counts.most_common(static_slots)}
    cold_capacity = slots - len(hot)
    cache = OrderedDict()
    misses = 0
    for event in test:
        needed = set(event) - hot
        if len(needed) > cold_capacity:
            raise ValueError("Current event exceeds dynamic cache")
        for key in event:
            if key in hot:
                continue
            if key in cache:
                cache.move_to_end(key)
                continue
            misses += 1
            if len(cache) == cold_capacity:
                victim = next(old for old in cache if old not in needed)
                cache.pop(victim)
            cache[key] = None
    return {"misses": misses, "static_preload_experts": len(hot),
            "dynamic_slots": cold_capacity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--fractions", nargs="+", type=float,
                        default=[0.5, 0.75, 0.9, 0.95])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    slots = int(args.capacity_gib * 2**30 // EXPERT_BYTES)
    rows = []
    for train_path in sorted((args.root / "day1/cases").glob("*/routes.jsonl")):
        train = read_keys(train_path)
        for day in (2, 3):
            test_path = args.root / f"day{day}/cases/{train_path.parent.name}/routes.jsonl"
            test = read_keys(test_path)
            for fraction in args.fractions:
                rows.append({"case": train_path.parent.name, "train_day": 1,
                             "test_day": day, "capacity_gib": args.capacity_gib,
                             "fraction": fraction,
                             **profile_cache(train, test, slots, fraction)})
    rendered = json.dumps({"rows": rows}, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
