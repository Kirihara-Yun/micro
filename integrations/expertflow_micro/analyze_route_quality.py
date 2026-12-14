"""Measure published Mixtral RPP route coverage on the benchmark requests."""

import argparse
from collections import Counter
import json

from datasets import load_from_disk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--cache-slots", type=int, default=4)
    args = parser.parse_args()
    dataset = load_from_disk(args.dataset_path)
    rows = [dataset[index] for index in range(args.batch_size * args.num_batches)]
    selected_overlap = 0
    selected_total = 0
    union_overlap = 0
    union_total = 0
    union_predicted = 0
    actual_union_histogram = Counter()
    adjacent_reuse_sum = 0.0
    adjacent_reuse_count = 0
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        previous_actual = {}
        for step in range(args.new_tokens):
            for layer in range(32):
                true_union = set()
                predicted_union = set()
                for row in batch:
                    actual = set(row["decode_pattern"][layer][step])
                    predicted = set(row["predictor_pattern"][step][layer][:2])
                    true_union.update(actual)
                    predicted_union.update(predicted)
                    selected_overlap += len(actual & predicted)
                    selected_total += len(actual)
                union_overlap += len(true_union & predicted_union)
                union_total += len(true_union)
                union_predicted += len(predicted_union)
                actual_union_histogram[len(true_union)] += 1
                if layer in previous_actual:
                    adjacent_reuse_sum += len(true_union & previous_actual[layer]) / len(true_union)
                    adjacent_reuse_count += 1
                previous_actual[layer] = true_union
    print(json.dumps({
        "requests": len(rows),
        "selected_expert_recall": selected_overlap / selected_total,
        "batch_union_recall": union_overlap / union_total,
        "batch_union_precision": union_overlap / union_predicted,
        "actual_expert_occurrences": selected_total,
        "actual_batch_union_experts": union_total,
        "predicted_batch_union_experts": union_predicted,
        "actual_union_histogram": dict(sorted(actual_union_histogram.items())),
        "fits_cache_fraction": sum(
            count for size, count in actual_union_histogram.items() if size <= args.cache_slots
        ) / sum(actual_union_histogram.values()),
        "adjacent_step_reuse_fraction": adjacent_reuse_sum / adjacent_reuse_count,
    }, indent=2))


if __name__ == "__main__":
    main()
