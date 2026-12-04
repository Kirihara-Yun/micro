"""Estimate how much request grouping can reduce V2-Lite expert worksets.

Uses one deterministic traced run as a fixed per-request routing table. This is
an offline potential study: full-horizon groupings are not deployable predictors.
"""

import argparse
import json
import random
from pathlib import Path


def load_routes(trace_dir, groups, source="random"):
    routes = [[0] * (64 * 26) for _ in range(32)]
    for group_id, indices in enumerate(groups[source]):
        path = trace_dir / f"{source}_group{group_id}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            step, layer = event["step"], event["layer"]
            if step >= 64 or not 1 <= layer <= 26:
                continue
            slot = step * 26 + layer - 1
            for request_id, expert_ids in zip(indices, event["expert_ids"]):
                routes[request_id][slot] = sum(1 << expert for expert in set(expert_ids))
    if any(not mask for route in routes for mask in route):
        raise ValueError("Incomplete fixed route table")
    return routes


def partition_cost(groups, routes, start=0, stop=64):
    slots = range(start * 26, stop * 26)
    return sum((routes[ids[0]][slot] | routes[ids[1]][slot] |
                routes[ids[2]][slot] | routes[ids[3]][slot] |
                routes[ids[4]][slot] | routes[ids[5]][slot] |
                routes[ids[6]][slot] | routes[ids[7]][slot]).bit_count()
               for ids in groups for slot in slots)


def group_cost(ids, routes, slots):
    return sum((routes[ids[0]][slot] | routes[ids[1]][slot] |
                routes[ids[2]][slot] | routes[ids[3]][slot] |
                routes[ids[4]][slot] | routes[ids[5]][slot] |
                routes[ids[6]][slot] | routes[ids[7]][slot]).bit_count()
               for slot in slots)


def improve(groups, routes, start, stop):
    groups = [ids.copy() for ids in groups]
    slots = range(start * 26, stop * 26)
    costs = [group_cost(ids, routes, slots) for ids in groups]
    while True:
        best_delta, best = 0, None
        for a in range(4):
            for b in range(a + 1, 4):
                for ia in range(8):
                    for ib in range(8):
                        ga, gb = groups[a].copy(), groups[b].copy()
                        ga[ia], gb[ib] = gb[ib], ga[ia]
                        ca = group_cost(ga, routes, slots)
                        cb = group_cost(gb, routes, slots)
                        delta = ca + cb - costs[a] - costs[b]
                        if delta < best_delta:
                            best_delta, best = delta, (a, b, ga, gb, ca, cb)
        if best is None:
            break
        a, b, groups[a], groups[b], costs[a], costs[b] = best
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    groups = json.loads((args.trace_dir / "groups.json").read_text(encoding="utf-8"))
    routes = load_routes(args.trace_dir, groups)
    result = {name: {"groups": partition,
                     "cost_64": partition_cost(partition, routes),
                     "cost_8": partition_cost(partition, routes, 0, 8),
                     "cost_future_56": partition_cost(partition, routes, 8, 64)}
              for name, partition in groups.items()}
    rng = random.Random(20261204)
    for horizon in (8, 64):
        candidates = [groups[name] for name in groups]
        for _ in range(args.restarts):
            order = list(range(32))
            rng.shuffle(order)
            candidates.append([order[i:i + 8] for i in range(0, 32, 8)])
        optimized = [improve(candidate, routes, 0, horizon) for candidate in candidates]
        best = min(optimized, key=lambda partition: partition_cost(partition, routes, 0, horizon))
        result[f"hindsight_{horizon}_local_search"] = {
            "groups": best,
            "cost_64": partition_cost(best, routes),
            "cost_8": partition_cost(best, routes, 0, 8),
            "cost_future_56": partition_cost(best, routes, 8, 64),
        }
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
