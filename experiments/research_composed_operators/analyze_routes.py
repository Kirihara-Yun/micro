"""Summarize candidate use and cache locality from a trace_routes NPZ file."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np


def entropy(counts):
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def mutual_information(a, b, candidates):
    joint = np.bincount(a * candidates + b, minlength=candidates * candidates).reshape(candidates, candidates)
    return entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1)) - entropy(joint)


def layer_accesses(choices, layer, candidates, access_order, batch_size):
    # The model runs all A selections for a batch before all B selections.
    # Each experiment processes a batch to completion before the next batch.
    stages, rows, length, groups = choices[layer].shape
    if not 1 <= batch_size <= rows:
        raise ValueError("Invalid batch size in trace metadata")
    offsets = ((np.arange(stages)[:, None, None, None] * groups
                + np.arange(groups)[None, None, None, :]) * candidates)
    mapped = choices[layer] + offsets
    chunks = []
    for first in range(0, rows, batch_size):
        batch = mapped[:, first:first + batch_size]
        if access_order == "decode_batch_stage_major":
            chunks.append(batch.transpose(2, 0, 1, 3).reshape(-1))
        elif access_order == "prefill_batch_stage_major":
            chunks.append(batch.reshape(-1))
        else:
            raise ValueError("Unknown access order")
    return np.concatenate(chunks).astype(np.int32)


def cache_misses(accesses, capacity):
    if capacity == 0:
        return len(accesses)
    cache = OrderedDict()
    misses = 0
    for key in accesses:
        key = int(key)
        if key in cache:
            cache.move_to_end(key)
        else:
            misses += 1
            cache[key] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    return misses


def analyze(path):
    with np.load(path, allow_pickle=False) as trace:
        choices = trace["choices"].astype(np.int32)
        metadata = json.loads(str(trace["metadata"]))
    layers, stages, rows, length, groups = choices.shape
    candidates = metadata["n_candidates"]
    if stages != 2 or choices.min() < 0 or choices.max() >= candidates:
        raise ValueError("Trace shape or candidate IDs are invalid")

    route_summary = []
    rng = np.random.default_rng(20261129)
    for layer in range(layers):
        stage_summary = []
        for stage in range(stages):
            per_group = []
            for group in range(groups):
                counts = np.bincount(choices[layer, stage, :, :, group].reshape(-1), minlength=candidates)
                per_group.append({
                    "entropy_bits": entropy(counts),
                    "active_candidates": int(np.count_nonzero(counts)),
                    "top_candidate_share": float(counts.max() / counts.sum()),
                })
            stage_summary.append({
                "entropy_bits_mean": float(np.mean([x["entropy_bits"] for x in per_group])),
                "active_candidates_mean": float(np.mean([x["active_candidates"] for x in per_group])),
                "top_candidate_share_mean": float(np.mean([x["top_candidate_share"] for x in per_group])),
                "groups": per_group,
            })
        # A/B group IDs are distinct parameter tables. MI only measures
        # co-occurrence under a shared token input, not functional equivalence.
        mi = np.empty((groups, groups), dtype=np.float64)
        mi_null = np.empty_like(mi)
        for a_group in range(groups):
            a = choices[layer, 0, :, :, a_group].reshape(-1)
            for b_group in range(groups):
                b = choices[layer, 1, :, :, b_group].reshape(-1)
                mi[a_group, b_group] = mutual_information(a, b, candidates)
                mi_null[a_group, b_group] = mutual_information(a, rng.permutation(b), candidates)
        route_summary.append({
            "layer": layer, "stages": stage_summary,
            "a_b_mi_bits_mean": float(mi.mean()),
            "a_b_mi_bits_max": float(mi.max()),
            "a_b_mi_shuffled_null_bits_mean": float(mi_null.mean()),
            "a_b_mi_excess_bits_mean": float(mi.mean() - mi_null.mean()),
        })

    total_bank_blocks_per_layer = stages * groups * candidates
    capacities = sorted(set([0, groups, 2 * groups, 4 * groups, 8 * groups,
                             total_bank_blocks_per_layer // 2, total_bank_blocks_per_layer]))
    access_order = metadata["access_order"]
    batch_size = metadata["batch_size"]
    access_lists = [layer_accesses(choices, layer, candidates, access_order, batch_size)
                    for layer in range(layers)]
    total_accesses = sum(len(accesses) for accesses in access_lists)
    cache_summary = []
    for capacity in capacities:
        layer_lru = [cache_misses(accesses, capacity) for accesses in access_lists]
        lru_misses = sum(layer_lru)
        layer_static = []
        for accesses in access_lists:
            counts = np.bincount(accesses, minlength=total_bank_blocks_per_layer)
            static_hits = np.sort(counts)[::-1][:capacity].sum()
            layer_static.append(len(accesses) - int(static_hits))
        static_misses = sum(layer_static)
        cache_summary.append({
            "capacity_blocks_per_layer": capacity,
            "capacity_fraction": capacity / total_bank_blocks_per_layer,
            "lru_miss_rate": lru_misses / total_accesses,
            "best_static_miss_rate": static_misses / total_accesses,
            "lru_miss_rate_by_layer": [miss / len(accesses)
                                       for miss, accesses in zip(layer_lru, access_lists)],
            "best_static_miss_rate_by_layer": [miss / len(accesses)
                                               for miss, accesses in zip(layer_static, access_lists)],
        })
    return {
        "source": str(path), "metadata": metadata,
        "bank_blocks_per_layer": total_bank_blocks_per_layer,
        "access_count": total_accesses,
        "routes": route_summary,
        "cache": cache_summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.trace)
    body = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
