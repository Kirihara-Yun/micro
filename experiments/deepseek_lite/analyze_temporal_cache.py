"""Probe whether short-term route persistence helps online expert eviction."""

import argparse
import json
from collections import Counter
from pathlib import Path

from analyze_cache_optimality import EXPERT_BYTES, event_keys


def temporal_misses(events, slots, bonus=0, horizon=1, repeat=2):
    keys_by_event = event_keys(events)
    repeated = keys_by_event * repeat
    counts = Counter()
    last_step = {}
    last_touch = {}
    resident = set()
    misses = []
    tick = 0
    layers = 26
    for index, keys in enumerate(repeated):
        step = index // layers
        needed = set(keys)
        if len(needed) > slots:
            raise ValueError("Current event exceeds cache")
        for key in keys:
            counts[key] += 1
            last_step[key] = step
            tick += 1
            last_touch[key] = tick
        miss = 0
        for key in keys:
            if key in resident:
                continue
            miss += 1
            if len(resident) == slots:
                victim = min((candidate for candidate in resident if candidate not in needed),
                             key=lambda candidate: (
                                 counts[candidate] + bonus * (
                                     step - last_step[candidate] <= horizon),
                                 last_touch[candidate]))
                resident.remove(victim)
            resident.add(key)
        misses.append(miss)
    n = len(keys_by_event)
    return [sum(misses[i*n:(i+1)*n]) for i in range(repeat)]


def decayed_frequency_misses(events, slots, decay=1.0, repeat=2):
    """Keep an exponentially decayed access score using past events only."""
    keys_by_event = event_keys(events)
    scores = {}
    last_step = {}
    last_touch = {}
    resident = set()
    misses = []
    tick = 0
    for index, keys in enumerate(keys_by_event * repeat):
        step = index // 26
        needed = set(keys)
        for key in keys:
            previous = scores.get(key, 0.0)
            elapsed = step - last_step.get(key, step)
            scores[key] = previous * decay**elapsed + 1.0
            last_step[key] = step
            tick += 1
            last_touch[key] = tick
        miss = 0
        for key in keys:
            if key in resident:
                continue
            miss += 1
            if len(resident) == slots:
                victim = min((candidate for candidate in resident if candidate not in needed),
                             key=lambda candidate: (
                                 scores[candidate] * decay**(step - last_step[candidate]),
                                 last_touch[candidate]))
                resident.remove(victim)
            resident.add(key)
        misses.append(miss)
    n = len(keys_by_event)
    return [sum(misses[i*n:(i+1)*n]) for i in range(repeat)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--bonuses", nargs="+", type=int, default=[0, 2, 4, 8, 16, 32])
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--decays", nargs="+", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.trace.open(encoding="utf-8")]
    slots = int(args.capacity_gib * 2**30 // EXPERT_BYTES)
    if args.decays is not None:
        rows = [{"decay": decay,
                 "pass_misses": decayed_frequency_misses(events, slots, decay)}
                for decay in args.decays]
    else:
        rows = [{"bonus": bonus, "horizon": horizon,
                 "pass_misses": temporal_misses(events, slots, bonus, horizon)}
                for horizon in args.horizons for bonus in args.bonuses]
    encoded = json.dumps({"trace": str(args.trace), "rows": rows}, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
