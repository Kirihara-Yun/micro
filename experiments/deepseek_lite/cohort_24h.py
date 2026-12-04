"""Test whether grouping requests by expert-route affinity improves single-GPU work."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from threading import Barrier

from three_day_workload import extract_decode, post, stream_one


PROMPTS = [
    # Programming and systems
    "Explain why a B-tree index helps range queries in a database.",
    "How does an operating system handle a page fault?",
    "Write Python code to merge two sorted iterators lazily.",
    "Describe how a compiler eliminates dead code.",
    "Compare a mutex and a semaphore in a concurrent program.",
    "What happens during a TCP three-way handshake?",
    "Explain how a hash table resolves collisions.",
    "Design a retry policy for a distributed message queue.",
    # Mathematics and physics
    "Prove that there are infinitely many prime numbers.",
    "Explain the geometric meaning of an eigenvector.",
    "Derive the area of a circle from thin concentric rings.",
    "Why does entropy increase in an isolated system?",
    "Solve a quadratic equation by completing the square.",
    "Describe the difference between velocity and acceleration.",
    "Explain Bayes' theorem with a medical screening example.",
    "What is the intuition behind Fourier transforms?",
    # Biology and health science
    "Explain how mitochondria produce ATP for a cell.",
    "Describe the immune response to a viral infection.",
    "How does a neuron transmit an electrical signal?",
    "Explain why biodiversity can stabilize an ecosystem.",
    "What is the role of enzymes in digestion?",
    "Describe how natural selection changes a population.",
    "Explain how lungs exchange oxygen and carbon dioxide.",
    "Why do plants close their stomata during drought?",
    # History, writing, travel and language
    "Summarize the main causes of the French Revolution.",
    "Write a short story set in a quiet railway station.",
    "Plan a weekend visit to Kyoto centered on food and temples.",
    "Translate into French: the museum opens at nine tomorrow.",
    "Explain why trade routes mattered to medieval cities.",
    "Write a poem about winter rain and a distant lighthouse.",
    "Suggest an itinerary for a first visit to Istanbul.",
    "Compare two styles of persuasive essay introductions.",
]


def signature(events):
    counts = Counter()
    for event in events:
        counts.update((event["layer"], expert)
                      for expert in set(event["expert_ids"][0]))
    return counts


def affinity(a, b):
    common = sum(min(count, b.get(key, 0)) for key, count in a.items())
    total = sum((a | b).values())
    return common / total if total else 0.0


def route_groups(signatures, group_size=8):
    remaining = set(range(len(signatures)))
    scores = {(i, j): affinity(signatures[i], signatures[j])
              for i in remaining for j in remaining if i < j}

    def pair(i, j):
        return scores[(min(i, j), max(i, j))] if i != j else 0

    groups = []
    while remaining:
        seed = max(sorted(remaining), key=lambda i: sum(pair(i, j) for j in remaining))
        group = [seed]
        remaining.remove(seed)
        while len(group) < group_size:
            selected = max(sorted(remaining), key=lambda i: sum(pair(i, j) for j in group))
            group.append(selected)
            remaining.remove(selected)
        groups.append(group)
    return groups


def partitions(signatures, seed):
    order = list(range(len(PROMPTS)))
    random.Random(seed).shuffle(order)
    return {
        "random": [order[i:i + 8] for i in range(0, 32, 8)],
        "semantic": [list(range(i, i + 8)) for i in range(0, 32, 8)],
        "route_affinity": route_groups(signatures),
    }


def worker_trace_path(trace_dir):
    sources = list(trace_dir.glob("topk-*.jsonl"))
    if len(sources) > 1:
        raise ValueError(f"Expected one worker, found {sources}")
    for source in sources:
        source.write_text("", encoding="utf-8")
    return sources[0] if sources else None


def traced_request(url, trace_dir, texts, new_tokens):
    worker_trace_path(trace_dir)
    response = post(url, {"text": texts, "sampling_params": {
        "temperature": 0, "max_new_tokens": new_tokens, "ignore_eos": True}})
    if len(response) != len(texts) or any(
            len(item.get("output_ids", [])) != new_tokens for item in response):
        raise ValueError("Incomplete batch response")
    sources = list(trace_dir.glob("topk-*.jsonl"))
    if len(sources) != 1:
        raise ValueError(f"Expected one worker trace after request, found {sources}")
    events = extract_decode(sources[0].read_text(encoding="utf-8"),
                            len(texts), new_tokens)
    return response, events


def collect_trace(url, trace_dir, output, seed, new_tokens):
    output.mkdir(parents=True, exist_ok=True)
    signatures = []
    for index, prompt in enumerate(PROMPTS):
        _, events = traced_request(url, trace_dir, [prompt], 8)
        signatures.append(signature(events))
        (output / f"calibration_{index:02d}.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    groups = partitions(signatures, seed)
    (output / "groups.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    outputs = {}
    for policy, partition in groups.items():
        merged = []
        policy_outputs = {}
        for group_id, indices in enumerate(partition):
            response, events = traced_request(url, trace_dir,
                                              [PROMPTS[i] for i in indices], new_tokens)
            merged.extend(events)
            policy_outputs.update({index: item["output_ids"]
                                   for index, item in zip(indices, response)})
            (output / f"{policy}_group{group_id}_response.json").write_text(
                json.dumps({"request_indices": indices, "responses": response}), encoding="utf-8")
            (output / f"{policy}_group{group_id}.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        (output / f"{policy}_merged.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in merged), encoding="utf-8")
        outputs[policy] = policy_outputs
    reference = outputs["random"]
    parity = {policy: all(reference[i] == values[i] for i in range(32))
              for policy, values in outputs.items()}
    match_count = {policy: sum(reference[i] == values[i] for i in range(32))
                   for policy, values in outputs.items()}
    common_prefix_tokens = {}
    for policy, values in outputs.items():
        prefixes = []
        for i in range(32):
            prefixes.append(next((pos for pos, (a, b) in enumerate(
                zip(reference[i], values[i])) if a != b), new_tokens))
        common_prefix_tokens[policy] = prefixes
    (output / "trace_summary.json").write_text(json.dumps({
        "seed": seed, "new_tokens": new_tokens, "output_parity": parity,
        "matching_requests": match_count,
        "common_prefix_tokens": common_prefix_tokens,
        "group_sizes": {k: list(map(len, v)) for k, v in groups.items()},
    }, indent=2), encoding="utf-8")


def run_group(url, indices, new_tokens):
    barrier = Barrier(len(indices))
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(indices)) as pool:
        futures = [pool.submit(stream_one, url, PROMPTS[i], new_tokens, barrier)
                   for i in indices]
        results = [future.result() for future in futures]
    return results, time.perf_counter() - start


def collect_timing(url, output, new_tokens, rounds):
    groups = json.loads((output / "groups.json").read_text(encoding="utf-8"))
    rows = []
    outputs = {}
    for round_id in range(rounds):
        # Rotate order to make a warm-up or temporal drift less favorable to one policy.
        policies = list(groups)
        policies = policies[round_id % len(policies):] + policies[:round_id % len(policies)]
        for policy in policies:
            results_by_index = {}
            wall_s = 0.0
            for indices in groups[policy]:
                results, group_wall = run_group(url, indices, new_tokens)
                wall_s += group_wall
                results_by_index.update(zip(indices, results))
            values = list(results_by_index.values())
            outputs[f"round{round_id}_{policy}"] = [
                results_by_index[i]["output_ids"] for i in range(32)]
            rows.append({
                "round": round_id, "policy": policy,
                "ttft_p50_ms": statistics.median(x["ttft_ms"] for x in values),
                "tpot_p50_ms": statistics.median(x["tpot_ms"] for x in values),
                "throughput_tok_s": 32 * new_tokens / wall_s,
                "coalesced_tokens": sum(new_tokens - x["sse_events"] for x in values),
                "output_hash": hashlib.sha256(json.dumps(
                    [results_by_index[i]["output_ids"] for i in range(32)]).encode()).hexdigest(),
            })
    (output / "timing.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output / "timing_outputs.json").write_text(json.dumps(outputs), encoding="utf-8")
    hashes = {row["output_hash"] for row in rows}
    summary = {policy: {
        "ttft_p50_ms": statistics.median(x["ttft_p50_ms"] for x in rows if x["policy"] == policy),
        "tpot_p50_ms": statistics.median(x["tpot_p50_ms"] for x in rows if x["policy"] == policy),
        "throughput_tok_s": statistics.median(
            x["throughput_tok_s"] for x in rows if x["policy"] == policy),
    } for policy in groups}
    summary["output_hashes_identical"] = len(hashes) == 1
    reference = outputs["round0_random"]
    summary["matching_requests_vs_round0_random"] = {
        key: sum(reference[i] == value[i] for i in range(32))
        for key, value in outputs.items()
    }
    summary["median_common_prefix_vs_round0_random"] = {
        key: statistics.median(next((position for position, (a, b) in enumerate(
            zip(reference[i], value[i])) if a != b), new_tokens)
                               for i in range(32))
        for key, value in outputs.items()
    }
    (output / "timing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["trace", "timing"])
    parser.add_argument("--url", default="http://127.0.0.1:30123")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.phase == "trace":
        if args.trace_dir is None:
            parser.error("--trace-dir is required")
        collect_trace(args.url, args.trace_dir, args.output, args.seed, args.new_tokens)
    else:
        collect_timing(args.url, args.output, args.new_tokens, args.rounds)


if __name__ == "__main__":
    main()
