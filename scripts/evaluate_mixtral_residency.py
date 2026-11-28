"""Compare whole-expert and tiled residency with the same bytes on held-out routes."""

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
from itertools import accumulate
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch


def allocations(experts, tiles, remaining):
    if experts == 1:
        if 0 <= remaining <= tiles:
            yield (remaining,)
        return
    lower = max(0, remaining - (experts - 1) * tiles)
    for count in range(lower, min(tiles, remaining) + 1):
        for suffix in allocations(experts - 1, tiles, remaining - count):
            yield (count, *suffix)


def histogram(routes, candidates, tiles):
    # Offloaded bytes are invariant to the order of the selected expert IDs.
    pairs = Counter(tuple(sorted(row)) for row in routes)
    selected = np.asarray(list(pairs), dtype=np.int64)
    counts = np.asarray(list(pairs.values()), dtype=np.int64)
    full = selected.shape[1] * tiles
    missing = full - candidates[:, selected].sum(axis=-1)
    values = np.arange(full + 1)
    hist = np.stack([(missing == value) @ counts for value in values], axis=1)
    return hist, values


def statistics(hist, values, tail=0.05):
    total = hist.sum(axis=1)
    mean = hist @ values / total
    cumulative = np.cumsum(hist, axis=1)
    p95 = values[(cumulative >= total[:, None] * (1 - tail)).argmax(axis=1)]
    above = total[:, None] - cumulative
    in_tail = np.clip(total[:, None] * tail - above, 0, hist)
    tail_mean = in_tail @ values / (total * tail)
    return mean, p95, tail_mean


def compare_layer(routes, split, candidates, tiles, budget, mean_slack):
    fit_hist, values = histogram(routes[:split], candidates, tiles)
    mean, p95, tail = statistics(fit_hist, values)
    whole = np.flatnonzero(np.all((candidates == 0) | (candidates == tiles), axis=1))
    whole_mean = whole[np.lexsort((tail[whole], mean[whole]))[0]]
    whole_tail = whole[np.lexsort((mean[whole], tail[whole]))[0]]
    uniform = np.flatnonzero(candidates.max(axis=1) - candidates.min(axis=1) <= 1)
    uniform_best = uniform[np.lexsort((mean[uniform], tail[uniform]))[0]]
    feasible = np.flatnonzero(mean <= mean[whole_mean] * (1 + mean_slack) + 1e-9)
    tiled_tail = feasible[np.lexsort((mean[feasible], tail[feasible]))[0]]
    policies = dict(whole_mean=whole_mean, whole_tail=whole_tail,
                    uniform=uniform_best, tiled_constrained_tail=tiled_tail)
    chosen = list(policies.values())
    test_hist, _ = histogram(routes[split:], candidates[chosen], tiles)
    test_mean, test_p95, test_tail = statistics(test_hist, values)
    rows = {}
    for index, (policy, selected) in enumerate(policies.items()):
        rows[policy] = dict(
            resident_tiles=candidates[selected].tolist(), fit_mean_missing_tiles=float(mean[selected]),
            fit_p95_missing_tiles=int(p95[selected]), fit_tail_mean_missing_tiles=float(tail[selected]),
            eval_mean_missing_tiles=float(test_mean[index]),
            eval_p95_missing_tiles=int(test_p95[index]),
            eval_tail_mean_missing_tiles=float(test_tail[index]),
            eval_histogram=test_hist[index].tolist(),
        )
        assert sum(rows[policy]["resident_tiles"]) == budget
    return rows


def aggregate_layers(routes, plans, split, tiles):
    totals = {}
    for layer, chosen in plans.items():
        test = routes[layer].numpy()[split:]
        for policy, result in chosen.items():
            resident = np.asarray(result["resident_tiles"])
            missing = test.shape[1] * tiles - resident[test].sum(axis=1)
            totals[policy] = missing if policy not in totals else totals[policy] + missing
    return summarize_totals(totals)


def summarize_totals(totals):
    aggregate = {}
    for policy, missing in totals.items():
        counts = np.bincount(missing)
        mean, p95, tail = statistics(counts[None, :], np.arange(len(counts)))
        aggregate[policy] = dict(mean_missing_tiles=float(mean[0]), p95_missing_tiles=int(p95[0]),
                                 tail_mean_missing_tiles=float(tail[0]))
    return aggregate


def replay_whole(routes, initial, *, oracle=False):
    cache = OrderedDict.fromkeys(initial)
    capacity = len(cache)
    misses = np.zeros(len(routes), dtype=np.int32)
    positions = defaultdict(deque)
    if oracle:
        for offset, expert in enumerate(routes.flat):
            positions[int(expert)].append(offset)

    def next_use(expert):
        return positions[expert][0] if positions[expert] else routes.size

    for token, selected in enumerate(routes):
        for expert in map(int, selected):
            if oracle:
                positions[expert].popleft()
            if expert not in cache:
                misses[token] += 1
                cache[expert] = None
                if len(cache) > capacity:
                    if oracle:
                        # A fetched expert can be discarded immediately after use.
                        del cache[max(cache, key=next_use)]
                    else:
                        cache.popitem(last=False)
            elif not oracle:
                cache.move_to_end(expert)
    return misses


def streaming_controls(routes, static, split, tiles):
    totals = {"online_whole_lru": np.zeros(len(next(iter(routes.values()))) - split, dtype=np.int32)}
    totals["oracle_whole_next_use"] = np.zeros_like(totals["online_whole_lru"])
    for layer, values in routes.items():
        frequency = Counter(values[:split].flatten().tolist())
        initial = [expert for expert, kept in enumerate(static[layer]["whole_mean"]["resident_tiles"])
                   if kept == tiles]
        initial.sort(key=lambda expert: (frequency[expert], expert))
        test = values[split:].numpy()
        totals["online_whole_lru"] += tiles * replay_whole(test, initial)
        totals["oracle_whole_next_use"] += tiles * replay_whole(test, initial, oracle=True)
    return summarize_totals(totals)


def empirical_tail(cost_rows, fraction=0.05):
    tail_weight = cost_rows.shape[1] * fraction
    tail_count = ceil(tail_weight)
    tail = np.partition(cost_rows, kth=cost_rows.shape[1] - tail_count, axis=1)[:, -tail_count:]
    return (tail.sum(axis=1) - (tail_count - tail_weight) * tail.min(axis=1)) / tail_weight


def optimize_joint(routes, plans, candidates, tiles, split, mean_slack, sweeps,
                   *, whole_only=False, shuffle_alignment=False):
    layers = list(plans)
    if whole_only:
        candidates = candidates[np.all((candidates == 0) | (candidates == tiles), axis=1)]
    lookup = {tuple(config): i for i, config in enumerate(candidates.tolist())}
    chosen = [lookup[tuple(plans[layer]["whole_mean"]["resident_tiles"])] for layer in layers]
    rng = np.random.default_rng(19)
    costs = []
    for layer in layers:
        fit = routes[layer].numpy()[:split]
        if shuffle_alignment:
            fit = rng.permutation(fit, axis=0)
        costs.append((fit.shape[1] * tiles - candidates[:, fit].sum(axis=-1)).astype(np.int32))
    total = np.add.reduce([table[index] for index, table in zip(chosen, costs)])
    mean_limit = total.mean() * (1 + mean_slack) + 1e-9
    for _ in range(sweeps):
        changed = False
        for layer_index in rng.permutation(len(layers)):
            table = costs[layer_index]
            current = chosen[layer_index]
            rest = total - table[current]
            means = table.mean(axis=1) + rest.mean()
            valid = np.flatnonzero(means <= mean_limit)
            scores = empirical_tail(table[valid] + rest)
            best = np.lexsort((means[valid], scores))[0]
            proposed = valid[best]
            if (scores[best], means[proposed]) < (empirical_tail(total[None, :])[0], means[current]):
                chosen[layer_index] = proposed
                total = rest + table[proposed]
                changed = True
        if not changed:
            break
    return dict(
        fit_mean_missing_tiles=float(total.mean()),
        fit_tail_mean_missing_tiles=float(empirical_tail(total[None, :])[0]),
        resident_tiles_by_layer={layer: candidates[index].tolist()
                                 for layer, index in zip(layers, chosen)},
    )


def global_budget_controls(routes, experts, tiles, budget, split, mean_slack, moves):
    layers = list(routes)
    keys = [(layer, expert) for layer in layers for expert in range(experts)]
    occurrences = {
        layer: (rows.numpy()[:, :, None] == np.arange(experts)).any(axis=1).T
        for layer, rows in routes.items()
    }
    counts = np.concatenate([occurrences[layer] for layer in layers]).astype(np.int16)
    fit = counts[:, :split]
    test = counts[:, split:]
    stop = len(layers) * budget // tiles
    mean_hits = fit.mean(axis=1)
    ranked = np.lexsort((np.arange(len(keys)), -mean_hits))
    initial = np.zeros(len(keys), dtype=np.int16)
    initial[ranked[:stop]] = tiles
    topk = next(iter(routes.values())).shape[1]
    weight_tiles = tiles * topk * len(layers)
    max_mean = (weight_tiles - initial @ mean_hits) * (1 + mean_slack) + 1e-9
    placements = {"global_whole_mean": initial}
    for unit, name in ((tiles, "global_whole_tail"), (1, "global_tiled_tail")):
        # The finer placement family includes the whole-expert solution.
        start = placements["global_whole_tail"] if name == "global_tiled_tail" else initial
        keep = start.copy()
        current = weight_tiles - keep @ fit
        for _ in range(moves):
            best_score = (empirical_tail(current[None, :])[0], current.mean())
            current_mean = best_score[1]
            update = None
            free = np.flatnonzero(keep <= tiles - unit)
            for drop in np.flatnonzero(keep >= unit):
                add = free[free != drop]
                candidate_mean = current_mean + unit * (mean_hits[drop] - mean_hits[add])
                valid = candidate_mean <= max_mean
                if not valid.any():
                    continue
                add = add[valid]
                candidate_mean = candidate_mean[valid]
                samples = current + unit * (fit[drop] - fit[add])
                tail = empirical_tail(samples)
                index = np.lexsort((candidate_mean, tail))[0]
                score = (tail[index], candidate_mean[index])
                if score < best_score:
                    best_score = score
                    update = (drop, add[index])
            if update is None:
                break
            drop, add = update
            keep[drop] -= unit
            keep[add] += unit
            current = current + unit * (fit[drop] - fit[add])
        placements[name] = keep
    outcomes = summarize_totals({name: weight_tiles - plan @ test for name, plan in placements.items()})
    decisions = {
        name: {layer: row.tolist() for layer, row in zip(layers, plan.reshape(len(layers), experts))}
        for name, plan in placements.items()
    }
    return outcomes, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--fit-requests", type=int, required=True)
    parser.add_argument("--tiles", type=int, default=4)
    parser.add_argument("--budget-tiles", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--mean-slack", type=float, default=0.05)
    parser.add_argument("--joint-sweeps", type=int, default=0)
    parser.add_argument("--split-seed", type=int, help="Shuffle complete prompts before the fit/test split")
    parser.add_argument("--global-moves", type=int, default=0,
                        help="Also test redistribution across layers with the same total bytes")
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    if capture["schema"] != "micro-mixtral-prefix-v1":
        parser.error("Expected a Mixtral prefix capture")
    lengths = capture["prompt_lengths"]
    experts = capture["num_experts"]
    if not 0 < args.fit_requests < len(lengths):
        parser.error("Fitting and test both require complete prompts")
    if args.tiles < 1 or args.mean_slack < 0 or min(args.joint_sweeps, args.global_moves) < 0 or any(
        budget < args.tiles or budget >= experts * args.tiles or budget % args.tiles
        for budget in args.budget_tiles
    ):
        parser.error("Budgets must represent a positive number of entire experts below capacity")
    ids = np.arange(len(lengths))
    if args.split_seed is not None:
        np.random.default_rng(args.split_seed).shuffle(ids)
    boundaries = [0, *accumulate(lengths)]
    order = np.concatenate([np.arange(boundaries[i], boundaries[i + 1]) for i in ids])
    split = sum(lengths[i] for i in ids[:args.fit_requests])
    routes = {layer: route[order] for layer, route in capture["routes"].items()}
    results, aggregates, joint, global_fit = {}, {}, {}, {}
    for budget in args.budget_tiles:
        candidates = np.asarray(list(allocations(experts, args.tiles, budget)), dtype=np.int16)
        results[budget] = {
            layer: compare_layer(routes.numpy(), split, candidates, args.tiles, budget, args.mean_slack)
            for layer, routes in routes.items()
        }
        aggregates[budget] = aggregate_layers(routes, results[budget], split, args.tiles)
        aggregates[budget].update(streaming_controls(routes, results[budget], split, args.tiles))
        if args.joint_sweeps:
            options = dict(routes=routes, plans=results[budget], candidates=candidates,
                           tiles=args.tiles, split=split, mean_slack=args.mean_slack,
                           sweeps=args.joint_sweeps)
            variants = {
                "joint_whole_tail": optimize_joint(**options, whole_only=True),
                "joint_tiled_tail": optimize_joint(**options),
                "joint_tiled_shuffled_fit": optimize_joint(**options, shuffle_alignment=True),
            }
            placements = {
                layer: {name: dict(resident_tiles=result["resident_tiles_by_layer"][layer])
                        for name, result in variants.items()}
                for layer in routes
            }
            aggregates[budget].update(aggregate_layers(routes, placements, split, args.tiles))
            joint[budget] = variants
        if args.global_moves:
            outcomes, decisions = global_budget_controls(
                routes, experts, args.tiles, budget, split, args.mean_slack, args.global_moves
            )
            aggregates[budget].update(outcomes)
            global_fit[budget] = decisions
    print(json.dumps(dict(
        scope="offline static residency; no read latency, replacement or kernel timing",
        prompts_sha256=capture["prompts_sha256"], device=capture["device"], depth=capture["depth"],
        fit_requests=args.fit_requests, eval_requests=len(lengths) - args.fit_requests,
        fit_request_ids=ids[:args.fit_requests].tolist(), split_seed=args.split_seed,
        fit_tokens=split, eval_tokens=sum(lengths) - split, tiles_per_expert=args.tiles,
        mean_slack=args.mean_slack, results=results, aggregate_across_layers=aggregates,
        joint_fit=joint, global_budget_fit=global_fit,
    ), indent=2))


if __name__ == "__main__":
    main()
