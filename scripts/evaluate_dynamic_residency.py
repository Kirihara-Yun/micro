"""Compare whole-expert caches with fixed tile floors and online cache slots."""

import argparse
from collections import OrderedDict
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack
import torch

from evaluate_mixtral_residency import empirical_tail, summarize_totals
from solve_mixtral_residency import paired_heldout


def replay(routes, slots, remaining, *, hits_first=True):
    """All selected experts can consume existing tiles before any eviction."""
    miss = np.empty(len(routes), dtype=np.int16)
    cache = OrderedDict()
    for token, selections in enumerate(routes):
        selected = list(map(int, selections))
        if hits_first:
            selected.sort(key=lambda key: key not in cache)
        missed = 0
        for key in selected:
            if key in cache:
                cache.move_to_end(key)
            else:
                missed += 1
                cache[key] = None
                if len(cache) > slots:
                    cache.popitem(last=False)
        miss[token] = remaining * missed
    return miss


def optimize(costs, budgets, layers, byte_budget, time_limit, mean_limit=None):
    states, tokens = costs.shape
    use_tail = mean_limit is not None
    auxiliary = tokens + 1 if use_tail else 0
    means = costs.mean(axis=1)
    objective = (np.r_[np.zeros(states), 1, np.full(tokens, 20 / tokens)]
                 if use_tail else means)
    layer_count = max(layers) + 1
    membership = (np.arange(layer_count)[:, None] == layers).astype(int)
    matrix = [hstack([np.vstack((membership, budgets)), csc_matrix((layer_count + 1, auxiliary))])]
    lower = np.r_[np.ones(layer_count), byte_budget]
    upper = lower.copy()
    if use_tail:
        matrix.extend([
            hstack([means[None, :], csc_matrix((1, auxiliary))]),
            hstack([costs.T, -np.ones((tokens, 1)), -eye(tokens, format="csc")]),
        ])
        lower = np.r_[lower, np.full(1 + tokens, -np.inf)]
        upper = np.r_[upper, mean_limit, np.zeros(tokens)]
    solved = milp(
        objective, integrality=np.r_[np.ones(states), np.zeros(auxiliary)],
        bounds=Bounds(0, np.r_[np.ones(states), np.full(auxiliary, np.inf)]),
        constraints=LinearConstraint(vstack(matrix, format="csc"), lower, upper),
        options=dict(time_limit=time_limit, mip_rel_gap=0.001),
    )
    if solved.x is None:
        raise RuntimeError(f"No feasible placement within solver timeout: {solved.message}")
    chosen = np.flatnonzero(solved.x[:states] > 0.5)
    total = costs[chosen].sum(axis=0)
    actual = empirical_tail(total[None, :])[0] if use_tail else total.mean()
    if (len(set(layers[chosen])) != layer_count or len(chosen) != layer_count
            or budgets[chosen].sum() != byte_budget or not np.isclose(actual, solved.fun)
            or (use_tail and total.mean() > mean_limit + 1e-6)):
        raise RuntimeError("Solver result failed independent feasibility or objective checks")
    return chosen, dict(fit_mean=float(total.mean()), fit_cvar95=float(empirical_tail(total[None, :])[0]),
                        lower_bound=solved.mip_dual_bound, relative_gap=solved.mip_gap,
                        status=int(solved.status), message=solved.message)


def run(capture, args):
    lengths = capture["prompt_lengths"]
    if capture["schema"] != "micro-mixtral-prefix-v1" or not 0 < args.warm_requests < args.fit_requests < len(lengths):
        raise ValueError("Use a Mixtral capture with nonempty warmup, fit and evaluation splits")
    if min(lengths) <= 0:
        raise ValueError("All requests must have selected routes")
    order = np.arange(len(lengths))
    if args.split_seed is not None:
        np.random.default_rng(args.split_seed).shuffle(order)
    offsets = list(accumulate(lengths, initial=0))
    rows = np.concatenate([np.arange(offsets[j], offsets[j+1]) for j in order])
    warm = sum(lengths[j] for j in order[:args.warm_requests])
    end = sum(lengths[j] for j in order[:args.fit_requests])
    experts, tiles = capture["num_experts"], args.tiles
    layers = sorted(capture["routes"])
    initial = [(i, floor, slots, experts * floor + slots * (tiles - floor))
               for i in range(len(layers)) for floor in range(tiles) for slots in range(experts + 1)
               if floor == 0 or slots < experts]
    tags, floors, _, budgets = np.asarray(initial).T
    routes = [capture["routes"][key].numpy()[rows] for key in layers]
    costs = np.stack([replay(routes[i], slots, tiles - floor) for i, floor, slots, _ in initial])
    budget = len(layers) * args.experts_per_layer * tiles
    outputs, eval_costs = {}, {}

    def select(name, candidates, limit):
        picked, record = optimize(costs[candidates, warm:end], budgets[candidates], tags[candidates],
                                  budget, args.time_limit, limit)
        selected = candidates[picked]
        eval_costs[name] = costs[selected, end:].sum(axis=0)
        record["plan"] = [dict(layer=layers[i], floor=floor, slots=slots, tiles=usage)
                          for i, floor, slots, usage in (initial[j] for j in selected)]
        record["heldout"] = summarize_totals({name: eval_costs[name]})[name]
        outputs[name] = record

    whole = np.flatnonzero(floors == 0)
    select("whole_min_mean", whole, None)
    limit = outputs["whole_min_mean"]["fit_mean"] * (1 + args.mean_slack)
    select("whole_min_tail", whole, limit)
    select("mixed_min_tail", np.arange(len(initial)), limit)
    equal = [index for index, (_, floor, slots, _) in enumerate(initial)
             if floor == 0 and slots == args.experts_per_layer]
    serial = np.add.reduce([replay(row, args.experts_per_layer, tiles, hits_first=False)[end:]
                            for row in routes])
    controls = summarize_totals({"equal_whole_lru": costs[equal, end:].sum(axis=0),
                                 "equal_whole_lru_serial_route_order": serial})
    pairs = paired_heldout(eval_costs["whole_min_tail"], eval_costs["mixed_min_tail"],
                           [lengths[j] for j in order[args.fit_requests:]])
    return dict(schema="micro-dynamic-residency-v1", units="equal FP16 weight tiles",
                prompts_sha256=capture["prompts_sha256"], budget=budget, mean_limit=limit,
                results=outputs, controls=controls, paired_heldout=pairs, layer_count=len(layers),
                warm_tokens=warm, fit_tokens=end-warm, eval_tokens=len(rows)-end,
                fit_requests=order[:args.fit_requests].tolist(), split_seed=args.split_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--warm-requests", type=int, default=2)
    parser.add_argument("--fit-requests", type=int, required=True)
    parser.add_argument("--experts-per-layer", type=int, default=2)
    parser.add_argument("--tiles", type=int, default=4)
    parser.add_argument("--mean-slack", type=float, default=0.05)
    parser.add_argument("--time-limit", type=float, default=45)
    parser.add_argument("--split-seed", type=int)
    args = parser.parse_args()
    if min(args.tiles, args.experts_per_layer, args.time_limit) <= 0 or args.mean_slack < 0:
        parser.error("Use positive sizes and a nonnegative relaxation")
    capture = torch.load(args.capture, weights_only=True, map_location="cpu")
    if args.experts_per_layer >= capture["num_experts"]:
        parser.error("Select a budget below full residency")
    print(json.dumps(run(capture, args), indent=2))


if __name__ == "__main__":
    main()
