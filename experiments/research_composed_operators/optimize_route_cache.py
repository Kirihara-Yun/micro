"""Fit a per-layer LRU capacity plan on one route trace and test on held-out traces."""

import argparse
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def cost_table(summary):
    layers = len(summary["routes"])
    accesses_per_layer = summary["access_count"] / layers
    return {
        item["capacity_blocks_per_layer"]: [rate * accesses_per_layer
                                             for rate in item["lru_miss_rate_by_layer"]]
        for item in summary["cache"]
    }


def optimize(summary, total_blocks):
    table = cost_table(summary)
    layers = len(summary["routes"])
    states = {0: (0.0, ())}
    for layer in range(layers):
        next_states = {}
        for used, (misses, plan) in states.items():
            for capacity, layer_costs in table.items():
                new_used = used + capacity
                if new_used > total_blocks:
                    continue
                candidate = (misses + layer_costs[layer], plan + (capacity,))
                if new_used not in next_states or candidate[0] < next_states[new_used][0]:
                    next_states[new_used] = candidate
        states = next_states
    if not states:
        raise ValueError("No capacity plan fits the budget")
    used, (misses, plan) = min(states.items(), key=lambda item: item[1][0])
    return list(plan), used, misses / summary["access_count"]


def score(summary, plan):
    table = cost_table(summary)
    if len(plan) != len(summary["routes"]):
        raise ValueError("Layer counts differ")
    return sum(table[capacity][layer] for layer, capacity in enumerate(plan)) / summary["access_count"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("held_out", nargs="+", type=Path)
    parser.add_argument("--total-blocks", type=int, required=True)
    args = parser.parse_args()
    fitted = read(args.fit)
    plan, used, training_miss_rate = optimize(fitted, args.total_blocks)
    uniform = [args.total_blocks // len(plan)] * len(plan)
    if sum(uniform) != args.total_blocks or uniform[0] not in cost_table(fitted):
        raise ValueError("Total budget must permit a listed uniform capacity")
    result = {
        "fit": str(args.fit), "total_budget_blocks": args.total_blocks,
        "plan_blocks_by_layer": plan, "used_blocks": used,
        "fit_plan_miss_rate": training_miss_rate,
        "fit_uniform_miss_rate": score(fitted, uniform),
        "held_out": [],
    }
    for path in args.held_out:
        summary = read(path)
        result["held_out"].append({
            "source": str(path),
            "plan_miss_rate": score(summary, plan),
            "uniform_miss_rate": score(summary, uniform),
        })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
