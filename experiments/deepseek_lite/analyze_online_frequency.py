"""Simulate an online expert cache using cumulative access frequency.

The counter sees only past routed events. Current-event experts are protected
while inserting misses, matching the LRU replay's event capacity rule.
"""

import argparse
import heapq
import json
from collections import Counter
from pathlib import Path

from analyze_cache_optimality import EXPERT_BYTES, event_keys


def frequency_misses(batches, slots):
    counts = Counter()
    resident = {}
    heap = []
    misses = []
    tick = 0
    for keys in batches:
        needed = set(keys)
        if len(needed) > slots:
            raise ValueError("Current event exceeds cache")
        for key in keys:
            counts[key] += 1
            if key in resident:
                tick += 1
                resident[key] = (counts[key], tick)
                heapq.heappush(heap, (counts[key], tick, key))
        miss = 0
        held = []
        for key in keys:
            if key in resident:
                continue
            miss += 1
            if len(resident) == slots:
                while True:
                    count, last, victim = heapq.heappop(heap)
                    if resident.get(victim) != (count, last):
                        continue
                    if victim in needed:
                        held.append((count, last, victim))
                        continue
                    del resident[victim]
                    break
            tick += 1
            resident[key] = (counts[key], tick)
            heapq.heappush(heap, (counts[key], tick, key))
        for entry in held:
            heapq.heappush(heap, entry)
        misses.append(miss)
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity-gib", type=int, nargs="+", default=[24])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.glob("day*/cases/*/routes.jsonl")):
        batches = event_keys(json.loads(line) for line in path.open(encoding="utf-8"))
        n = len(batches)
        for capacity in args.capacity_gib:
            slots = int(capacity * 2**30 // EXPERT_BYTES)
            counts = frequency_misses(batches * 2, slots)
            rows.append({"day": int(path.parts[-4][3:]), "case": path.parent.name,
                         "capacity_gib": capacity,
                         "pass_misses": [sum(counts[:n]), sum(counts[n:])]})
    rendered = json.dumps({"rows": rows}, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
