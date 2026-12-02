"""Measure the parameter demand of a MoE route trace before changing the runtime.

Input JSONL: one event per MoE layer and inference step, e.g.
{"phase":"decode","step":0,"layer":3,"expert_ids":[[1,2],[2,4]]}
The token lists in an event form one scheduling batch. A route ID is local to a
layer. Shared experts are excluded because they execute for every token.
"""

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path


def analyze(events, expert_bytes, capacities_gib):
    records = []
    frequencies = Counter()
    for event in events:
        layer = int(event["layer"])
        routes = event["expert_ids"]
        if not routes or any(not row for row in routes):
            raise ValueError("Each event needs nonempty per-token expert_ids")
        requested = [(layer, int(expert)) for row in routes for expert in row]
        if any(expert < 0 for _, expert in requested):
            raise ValueError("Expert IDs must be nonnegative")
        unique = list(dict.fromkeys(requested))
        frequencies.update(requested)
        records.append((event, requested, unique))

    if not records:
        raise ValueError("Trace is empty")
    total_requests = sum(len(requested) for _, requested, _ in records)
    total_unique = sum(len(unique) for _, _, unique in records)
    output = {
        "events": len(records),
        "token_expert_uses": total_requests,
        "batch_unique_expert_uses": total_unique,
        "batch_duplicate_fraction": 1 - total_unique / total_requests,
        "naive_payload_gib": total_requests * expert_bytes / 2**30,
        "batch_unique_payload_gib": total_unique * expert_bytes / 2**30,
        "max_batch_unique_experts": max(len(unique) for _, _, unique in records),
        "by_phase": {},
        "ideal_lru": {},
    }
    for phase in sorted({event.get("phase", "unknown") for event, _, _ in records}):
        selected = [(req, unique) for event, req, unique in records
                    if event.get("phase", "unknown") == phase]
        uses = sum(len(req) for req, _ in selected)
        distinct = sum(len(unique) for _, unique in selected)
        output["by_phase"][phase] = {
            "events": len(selected), "token_expert_uses": uses,
            "batch_unique_expert_uses": distinct,
            "batch_duplicate_fraction": 1 - distinct / uses,
        }

    # A theoretical lower bound: all unique experts needed by one event can be
    # staged together. It excludes transfer latency, eviction writeback, and
    # buffer fragmentation; an event exceeding capacity is marked infeasible.
    for capacity_gib in capacities_gib:
        slots = int(capacity_gib * 2**30 // expert_bytes)
        cache = OrderedDict()
        misses = 0
        infeasible = 0
        for _, _, unique in records:
            if len(unique) > slots:
                infeasible += 1
            for key in unique:
                if key in cache:
                    cache.move_to_end(key)
                else:
                    misses += 1
                    cache[key] = None
                    if len(cache) > slots:
                        cache.popitem(last=False)
        output["ideal_lru"][str(capacity_gib)] = {
            "capacity_experts": slots,
            "event_capacity_violations": infeasible,
            "misses": misses,
            "transfer_gib": misses * expert_bytes / 2**30,
            "miss_fraction_of_batch_unique": misses / total_unique,
        }
    output["top_routes"] = [
        {"layer": layer, "expert": expert, "uses": count}
        for (layer, expert), count in frequencies.most_common(20)
    ]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--expert-bytes", type=int, default=17_301_504,
                        help="V2-Lite BF16 routed expert payload from safetensors headers")
    parser.add_argument("--capacities-gib", type=float, nargs="+", default=[8, 16, 24])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.expert_bytes <= 0 or any(x < 0 for x in args.capacities_gib):
        parser.error("Payload must be positive and capacities nonnegative")
    with args.trace.open(encoding="utf-8") as file:
        events = [json.loads(line) for line in file if line.strip()]
    result = analyze(events, args.expert_bytes, args.capacities_gib)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
