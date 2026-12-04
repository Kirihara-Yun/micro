"""Compare batch-protected LRU with offline farthest-next-use expert caching.

The offline policy knows the entire repeated route trace and is only a miss
count reference for cache-policy opportunity; it is not an online algorithm.
"""

import argparse
import heapq
import json
from collections import defaultdict, deque
from pathlib import Path

from replay_expert_cache import replay_keys


EXPERT_BYTES = 17_301_504


def event_keys(events):
    return [list(dict.fromkeys((int(event["layer"]), int(expert))
                               for row in event["expert_ids"] for expert in row))
            for event in events]


def offline_misses(batches, slots):
    """Farthest-next-use eviction with all current-event experts protected."""
    if slots < max(map(len, batches)):
        raise ValueError("Cache cannot hold an entire routed layer event")
    future = defaultdict(deque)
    for position, keys in enumerate(batches):
        for key in keys:
            future[key].append(position)
    resident = {}
    heap = []
    counts = []
    never = len(batches) + 1
    for position, keys in enumerate(batches):
        needed = set(keys)
        next_use = {}
        for key in keys:
            assert future[key].popleft() == position
            next_use[key] = future[key][0] if future[key] else never
        # Existing current-event experts have a new next-use priority.
        for key in keys:
            if key in resident:
                resident[key] = next_use[key]
                heapq.heappush(heap, (-next_use[key], key))
        miss = 0
        held = []
        for key in keys:
            if key in resident:
                continue
            miss += 1
            if len(resident) == slots:
                while True:
                    neg, candidate = heapq.heappop(heap)
                    if resident.get(candidate) != -neg:
                        continue
                    if candidate in needed:
                        held.append((neg, candidate))
                        continue
                    del resident[candidate]
                    break
            resident[key] = next_use[key]
            heapq.heappush(heap, (-next_use[key], key))
        for entry in held:
            heapq.heappush(heap, entry)
        counts.append(miss)
    return counts


def analyze(path, capacity_gib, repeat=2):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    slots = int(capacity_gib * 2**30 // EXPERT_BYTES)
    batches = event_keys(events)
    repeats = batches * repeat
    lru = [len(keys) for keys in replay_keys(events * repeat, slots)]
    offline = offline_misses(repeats, slots)
    n = len(events)
    return {"case": path.parent.name, "day": int(path.parts[-4][3:]),
            "capacity_gib": capacity_gib, "slots": slots, "events": n,
            "lru_pass_misses": [sum(lru[i*n:(i+1)*n]) for i in range(repeat)],
            "offline_pass_misses": [sum(offline[i*n:(i+1)*n]) for i in range(repeat)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity-gib", type=int, nargs="+", default=[24])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.glob("day*/cases/*/routes.jsonl")):
        for capacity in args.capacity_gib:
            rows.append(analyze(path, capacity))
    rendered = json.dumps({"rows": rows}, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
