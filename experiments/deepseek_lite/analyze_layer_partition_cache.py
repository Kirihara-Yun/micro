"""Probe per-layer persistent slots plus a shared transient expert staging area."""

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path

from analyze_cache_optimality import EXPERT_BYTES, event_keys


def partitioned_misses(events, slots, quota, policy="frequency", repeat=2):
    if not 0 < quota < 64 or policy not in {"lru", "frequency"}:
        raise ValueError("Invalid layer quota or policy")
    overflow_capacity = slots - 26 * quota
    if overflow_capacity < 0:
        raise ValueError("Layer quotas exceed cache capacity")
    groups = [OrderedDict() for _ in range(26)]
    overflow = OrderedDict()
    counts = Counter()
    touched = {}
    tick = 0
    misses = []

    def score(key):
        return touched[key] if policy == "lru" else (counts[key], touched[key])

    for keys in event_keys(events) * repeat:
        needed = set(keys)
        layer = keys[0][0] - 1
        main = groups[layer]
        for key in keys:
            counts[key] += 1
            tick += 1
            touched[key] = tick
        miss = 0
        for key in keys:
            if key in main:
                main.move_to_end(key)
                continue
            if key in overflow:
                overflow.move_to_end(key)
                if len(main) < quota:
                    del overflow[key]
                    main[key] = None
                elif policy == "frequency":
                    victim = min((old for old in main if old not in needed),
                                 key=score, default=None)
                    if victim is not None and counts[key] > counts[victim]:
                        del overflow[key]
                        del main[victim]
                        main[key] = None
                continue
            miss += 1
            if len(main) < quota:
                main[key] = None
                continue
            candidates = (old for old in main if old not in needed)
            victim = min(candidates, key=score, default=None)
            if victim is not None and (policy == "lru" or counts[key] > counts[victim]):
                del main[victim]
                main[key] = None
                continue
            if overflow_capacity == 0:
                raise RuntimeError("No shared slot available for event")
            if len(overflow) == overflow_capacity:
                old = next((item for item in overflow if item not in needed), None)
                if old is None:
                    raise RuntimeError("Current event exceeds persistent plus transient slots")
                del overflow[old]
            overflow[key] = None
        misses.append(miss)
    n = len(events)
    return [sum(misses[i*n:(i+1)*n]) for i in range(repeat)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--quotas", nargs="+", type=int, default=[50, 52, 54, 56, 57])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.trace.open(encoding="utf-8")]
    slots = int(args.capacity_gib * 2**30 // EXPERT_BYTES)
    rows = [{"quota": quota, "shared_slots": slots - 26 * quota,
             "policy": policy,
             "pass_misses": partitioned_misses(events, slots, quota, policy)}
            for policy in ("lru", "frequency") for quota in args.quotas]
    encoded = json.dumps({"trace": str(args.trace), "rows": rows}, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
