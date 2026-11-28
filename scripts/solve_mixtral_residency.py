"""Bound the whole-expert and tiled placement optima on the same route trace."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack
import torch

from evaluate_mixtral_residency import empirical_tail, summarize_totals


def optimize(fit, maximum_missing, total_tiles, tiles, mean_slack, unit, time_limit, *, relax=False):
    experts, tokens = fit.shape
    hits = fit.mean(axis=1)
    sorted_hits = np.sort(hits)[::-1]
    mean_best = maximum_missing - tiles * sorted_hits[:total_tiles // tiles].sum()
    required_hits = max(0, maximum_missing - mean_best * (1 + mean_slack))

    # x is the residency allocation, eta is the tail threshold, z is excess delay.
    fraction = 0.05
    coefficients = np.r_[np.zeros(experts), 1, np.full(tokens, 1 / (fraction * tokens))]
    matrix = vstack([
        hstack([np.full((1, experts), unit), csc_matrix((1, 1 + tokens))]),
        hstack([unit * hits[None, :], csc_matrix((1, 1 + tokens))]),
        hstack([unit * fit.T, np.ones((tokens, 1)), eye(tokens, format="csc")]),
    ], format="csc")
    constraints = LinearConstraint(
        matrix, np.r_[total_tiles, required_hits, np.full(tokens, maximum_missing)],
        np.r_[total_tiles, np.full(tokens + 1, np.inf)],
    )
    bounds = Bounds(np.zeros(experts + 1 + tokens),
                    np.r_[np.full(experts, tiles // unit), maximum_missing, np.full(tokens, np.inf)])
    integrality = None if relax else np.r_[np.ones(experts), np.zeros(1 + tokens)]
    solved = milp(coefficients, integrality=integrality, bounds=bounds, constraints=constraints,
                  options={"time_limit": time_limit, "mip_rel_gap": 0.001})
    record = dict(status=int(solved.status), message=solved.message, objective=solved.fun,
                  dual_bound=getattr(solved, "mip_dual_bound", None),
                  relative_gap=getattr(solved, "mip_gap", None), minimum_mean=float(mean_best),
                  fit_mean_limit=float(maximum_missing - required_hits))
    if solved.x is None:
        return None, record
    resident = solved.x[:experts] * unit if relax else np.rint(solved.x[:experts]).astype(int) * unit
    cost = maximum_missing - resident @ fit
    if not np.isclose(resident.sum(), total_tiles) or cost.mean() > record["fit_mean_limit"] + 1e-6:
        raise RuntimeError("Solver returned an allocation outside the shared budget")
    tail = float(empirical_tail(cost[None, :])[0])
    if not np.isclose(tail, solved.fun, atol=1e-5):
        raise RuntimeError("Recomputed empirical tail disagrees with the solver objective")
    record.update(fit_mean=float(cost.mean()), fit_tail=tail)
    return resident, record


def paired_heldout(whole, tiled, lengths, *, draws=2000, seed=71):
    """Resample complete held-out requests while keeping both placements fixed."""
    if len(whole) != len(tiled) or sum(lengths) != len(whole) or not lengths or draws < 1:
        raise ValueError("Bootstrap requires aligned nonempty held-out requests")
    rows = np.split(np.stack((whole, tiled)), list(accumulate(lengths))[:-1], axis=1)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(rows), size=(draws, len(rows)))
    metrics = ["mean_missing_tiles", "p95_missing_tiles", "tail_mean_missing_tiles"]

    def scores(outcomes):
        a, b = outcomes
        stats = summarize_totals({"whole": a, "tiled": b})
        return [stats["tiled"][key] - stats["whole"][key] for key in metrics]

    points = scores((whole, tiled))
    samples = np.asarray([scores(np.concatenate([rows[i] for i in ids], axis=1)) for ids in indices])
    limits = np.quantile(samples, (0.025, 0.975), axis=0)
    return dict(request_count=len(rows), draws=draws, seed=seed, difference="tiled minus whole",
                deltas={key: dict(observed=points[i], interval_95=limits[:, i].tolist())
                        for i, key in enumerate(metrics)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--fit-requests", type=int, required=True)
    parser.add_argument("--experts-per-layer", type=int, default=2)
    parser.add_argument("--tiles", type=int, default=4)
    parser.add_argument("--mean-slack", type=float, default=0.05)
    parser.add_argument("--time-limit", type=float, default=45)
    parser.add_argument("--split-seed", type=int)
    args = parser.parse_args()

    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    lengths = capture["prompt_lengths"]
    if capture["schema"] != "micro-mixtral-prefix-v1" or not 0 < args.fit_requests < len(lengths):
        parser.error("Expected a Mixtral trace and a nonempty split on complete prompts")
    experts = capture["num_experts"]
    if not 0 < args.experts_per_layer < experts or min(args.tiles, args.time_limit) <= 0 or args.mean_slack < 0:
        parser.error("Require positive dimensions, a proper expert budget and nonnegative mean slack")
    order = np.arange(len(lengths))
    if args.split_seed is not None:
        np.random.default_rng(args.split_seed).shuffle(order)
    offsets = list(accumulate(lengths, initial=0))
    indices = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in order])
    split = sum(lengths[i] for i in order[:args.fit_requests])
    layers = sorted(capture["routes"])
    rows = [capture["routes"][layer].numpy()[indices] for layer in layers]
    hits = np.concatenate([(row[:, :, None] == np.arange(experts)).any(axis=1).T for row in rows])
    max_missing = sum(row.shape[1] * args.tiles for row in rows)
    total_tiles = len(layers) * args.experts_per_layer * args.tiles
    outcomes = {}
    heldout = {}
    for method, unit, relax in (("fractional_bound", 1, True), ("whole", args.tiles, False),
                                ("tiled", 1, False)):
        plan, result = optimize(hits[:, :split], max_missing, total_tiles, args.tiles,
                                args.mean_slack, unit, args.time_limit, relax=relax)
        outcomes[method] = result
        if plan is not None and not relax:
            test = max_missing - plan @ hits[:, split:]
            heldout[method] = test
            result.update(placement={layer: row.tolist() for layer, row in zip(layers, plan.reshape(-1, experts))},
                          heldout=summarize_totals({method: test})[method])
    eval_ids = order[args.fit_requests:]
    paired = paired_heldout(heldout["whole"], heldout["tiled"], [lengths[i] for i in eval_ids]) if (
        len(heldout) == 2
    ) else None
    print(json.dumps(dict(schema="micro-residency-optimizer-bound-v1", scope="offline physical bytes",
                          fit_tokens=split, eval_tokens=len(indices) - split,
                          fit_requests=order[:args.fit_requests].tolist(), eval_requests=eval_ids.tolist(),
                          tiles=args.tiles, total_tiles=total_tiles, mean_slack=args.mean_slack,
                          outcomes=outcomes, heldout_paired_bootstrap=paired), indent=2))


if __name__ == "__main__":
    main()
