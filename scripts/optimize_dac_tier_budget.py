"""Fit DAC layer budgets under separate, fixed HBM and host capacities."""

import argparse
from collections import Counter
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
import torch

from dac_cache_order import batch_indices
from probe_expert_delivery import sha256
from replay_dac_cache_order import CacheModel, summarize


def optimize(costs, hbm_total, host_total):
    """Solve the two-capacity mean objective exactly with dynamic programming."""
    best = {(0, 0): (0, ())}
    for choices in costs:
        next_best = {}
        for (h, c), (prior, plan) in best.items():
            for (h_layer, c_layer), score in choices.items():
                capacity = h+h_layer, c+c_layer
                if capacity[0] > hbm_total or capacity[1] > host_total:
                    continue
                cost = prior + score
                if capacity not in next_best or cost < next_best[capacity][0]:
                    next_best[capacity] = cost, (*plan, (h_layer, c_layer))
        best = next_best
    if (hbm_total, host_total) not in best:
        raise ValueError("Separate HBM and host budgets are infeasible")
    return best[hbm_total, host_total]


def simulate(ranked, batches, capacity, order):
    cache = CacheModel(ranked, *capacity)
    return [cache.dispatch(keys, order) for keys in batches]


def run(capture, args):
    lengths = capture["prompt_lengths"]
    if capture["schema"] != "micro-mixtral-prefix-v1" or not 0 < args.fit_requests < len(lengths):
        raise ValueError("Use a Mixtral capture with disjoint complete-request splits")
    order = np.arange(len(lengths))
    if args.split_seed is not None:
        np.random.default_rng(args.split_seed).shuffle(order)
    ends = list(accumulate(lengths, initial=0))
    ids = np.concatenate([np.arange(ends[j], ends[j+1]) for j in order])
    fit_lengths = [lengths[j] for j in order[:args.fit_requests]]
    test_lengths = [lengths[j] for j in order[args.fit_requests:]]
    boundary = sum(fit_lengths)
    fit_indices = batch_indices(fit_lengths, args.batch, "interleaved")
    test_indices = batch_indices(test_lengths, args.batch, "interleaved")
    experts = capture["num_experts"]
    layers = sorted(capture["routes"])
    uniform = (args.hbm_per_layer, args.host_per_layer)
    if sum(uniform) > experts:
        raise ValueError("The uniform baseline cannot exceed the expert count")
    choices = [(h, c) for h in range(1, experts) for c in range(1, experts+1-h)]
    hbm_total = len(layers)*uniform[0]
    host_total = len(layers)*uniform[1]
    workloads = []
    for layer in layers:
        routes = capture["routes"][layer][ids].tolist()
        counts = Counter(key for row in routes[:boundary] for key in row)
        ranked = sorted(range(experts), key=lambda expert: (-counts[expert], expert))
        fit = [sorted({key for index in batch for key in routes[index]}) for batch in fit_indices]
        test = [sorted({key for index in batch for key in routes[boundary+index]}) for batch in test_indices]
        workloads.append((ranked, fit, test))

    outcomes = {}
    for method in ("native", "resident-first"):
        costs = []
        for ranked, fit, _ in workloads:
            table = {}
            for capacity in choices:
                rows = simulate(ranked, fit, capacity, method)
                table[capacity] = sum(row["disk"] + args.h2d_weight*row["h2d"] for row in rows)
            costs.append(table)
        objective, plan = optimize(costs, hbm_total, host_total)
        if objective > sum(cost[uniform] for cost in costs) + 1e-6:
            raise RuntimeError("Fitted plan underperformed its feasible uniform control")
        outcomes[method] = {}
        for name, placements in (("uniform", (uniform,)*len(layers)), ("optimized", plan)):
            joined = [Counter() for _ in test_indices]
            for placement, (ranked, _, heldout) in zip(placements, workloads):
                for row, counts in zip(joined, simulate(ranked, heldout, placement, method)):
                    row.update(counts)
            for row in joined:
                row["cost_proxy"] = row["disk"] + args.h2d_weight*row["h2d"]
            outcomes[method][name] = dict(
                layer_slots={layer: list(capacity) for layer, capacity in zip(layers, placements)},
                fit_cost=sum(table[capacity] for table, capacity in zip(costs, placements)),
                heldout=summarize(joined),
            )
    return dict(schema="micro-dac-tier-budget-v1", scope="logical IO plus weighted H2D, additive fit cost",
                hbm_total=hbm_total, host_total=host_total, batch=args.batch,
                h2d_weight=args.h2d_weight, fit_requests=order[:args.fit_requests].tolist(),
                fit_batches=len(fit_indices), eval_batches=len(test_indices), outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--fit-requests", type=int, required=True)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--hbm-per-layer", type=int, default=2)
    parser.add_argument("--host-per-layer", type=int, default=2)
    parser.add_argument("--h2d-weight", type=float, default=0.045)
    args = parser.parse_args()
    if min(args.batch, args.hbm_per_layer, args.host_per_layer) < 1 or args.h2d_weight < 0:
        parser.error("Use positive capacities and a nonnegative H2D cost")
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    result = run(capture, args)
    result["capture_sha256"] = sha256(args.capture)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
