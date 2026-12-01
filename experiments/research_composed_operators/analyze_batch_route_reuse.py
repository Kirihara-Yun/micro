"""Measure same-step candidate reuse across concurrent decode requests."""

import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path


def analyze(path):
    with Path(path).open(encoding="utf-8") as stream:
        metadata = json.loads(next(stream))
        assert metadata["type"] == "metadata"
        routes = [json.loads(line) for line in stream]

    requests = metadata["requests"]
    groups = metadata["num_groups"]
    stages = metadata["num_stages"]
    candidates = metadata["num_candidates"]
    block_bytes = metadata["block_bytes"]
    by_key = defaultdict(dict)
    for record in routes:
        assert record["type"] == "route"
        for stage, chosen in enumerate(record["stages"]):
            for group, candidate in enumerate(chosen):
                key = record["position"], record["layer"], stage, group
                assert record["request"] not in by_key[key]
                by_key[key][record["request"]] = candidate

    assert len(by_key) == metadata["decode_steps"] * metadata["num_layers"] * stages * groups
    unique = Counter()
    hist = {stage: Counter() for stage in range(stages)}
    for (position, layer, stage, group), request_ids in by_key.items():
        assert len(request_ids) == requests, (position, layer, stage, group)
        assert set(request_ids) == set(range(requests))
        count = len(set(request_ids.values()))
        unique[stage] += count
        hist[stage][count] += 1

    pair_unique_total = 0
    pair_hist = Counter()
    if stages == 2:
        for position in range(metadata["prompt_len"], metadata["prompt_len"] + metadata["decode_steps"]):
            for layer in range(metadata["num_layers"]):
                for group in range(groups):
                    first = by_key[position, layer, 0, group]
                    second = by_key[position, layer, 1, group]
                    count = len({(first[request], second[request]) for request in range(requests)})
                    pair_unique_total += count
                    pair_hist[count] += 1

    units = metadata["decode_steps"] * metadata["num_layers"] * groups
    baseline = units * requests
    uniform_expected_unique = candidates * (1 - (1 - 1 / candidates) ** requests)
    result = {
        "source": str(path),
        "requests": requests,
        "positions": metadata["decode_steps"],
        "layers": metadata["num_layers"],
        "groups": groups,
        "block_bytes": block_bytes,
        "baseline_reads_per_stage": baseline,
        "baseline_host_bytes_per_stage": baseline * block_bytes,
        "uniform_expected_unique_per_group_step": uniform_expected_unique,
        "uniform_expected_duplicate_fraction": 1 - uniform_expected_unique / requests,
        "unique_AB_pairs_per_group_step": pair_unique_total / units if stages == 2 else None,
        "AB_pair_count_histogram": dict(sorted(pair_hist.items())),
        "stage": {},
    }
    for stage in range(stages):
        result["stage"][stage] = {
            "unique_reads": unique[stage],
            "unique_host_bytes": unique[stage] * block_bytes,
            "duplicate_fraction": 1 - unique[stage] / baseline,
            "unique_per_group_step": unique[stage] / units,
            "unique_count_histogram": dict(sorted(hist[stage].items())),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace), indent=2))


if __name__ == "__main__":
    main()
