"""Replay routed-expert demand through a capacity-limited GPU H2D cache.

This copies an expert-sized pinned CPU payload for every cache miss. The bytes
and transfers are real; the repeated payload is synthetic, so this is a
delivery microbenchmark, not model inference or a TTFT/TPOT measurement.
Input is the JSONL schema from analyze_route_workset.py, in execution order.
"""

import argparse
import heapq
import json
import time
from collections import Counter, OrderedDict
from pathlib import Path


def replay_keys(events, slots, on_event=None):
    """Return one miss list per event; protect the current batch from eviction."""
    if slots < 1:
        raise ValueError("Cache must hold at least one expert")
    cache = OrderedDict()
    free = list(range(slots - 1, -1, -1))
    batches = []
    for event_index, event in enumerate(events):
        layer = int(event["layer"])
        keys = list(dict.fromkeys((layer, int(expert))
                                  for row in event["expert_ids"] for expert in row))
        if any(expert < 0 for _, expert in keys):
            raise ValueError("Negative routed expert ID")
        if len(keys) > slots:
            raise ValueError(f"Event needs {len(keys)} experts but only {slots} slots")
        needed = set(keys)
        misses = []
        for key in keys:
            if key in cache:
                cache.move_to_end(key)
                continue
            if free:
                slot = free.pop()
            else:
                victim = next((old for old in cache if old not in needed), None)
                if victim is None:
                    raise RuntimeError("No evictable slot; event capacity check failed")
                slot = cache.pop(victim)
            cache[key] = slot
            misses.append((key, slot))
        batches.append(misses)
        if on_event is not None:
            on_event(event_index, cache)
    return batches


def replay_frequency_keys(events, slots, on_event=None):
    """Past-access LFU with recency ties and current-event protection."""
    if slots < 1:
        raise ValueError("Cache must hold at least one expert")
    counts = Counter()
    resident = {}
    free = list(range(slots - 1, -1, -1))
    heap = []
    tick = 0
    batches = []
    for event_index, event in enumerate(events):
        layer = int(event["layer"])
        keys = list(dict.fromkeys((layer, int(expert))
                                  for row in event["expert_ids"] for expert in row))
        if len(keys) > slots:
            raise ValueError(f"Event needs {len(keys)} experts but only {slots} slots")
        needed = set(keys)
        for key in keys:
            counts[key] += 1
            if key in resident:
                slot, _, _ = resident[key]
                tick += 1
                resident[key] = (slot, counts[key], tick)
                heapq.heappush(heap, (counts[key], tick, key))
        misses = []
        held = []
        for key in keys:
            if key in resident:
                continue
            if free:
                slot = free.pop()
            else:
                while True:
                    count, last, victim = heapq.heappop(heap)
                    entry = resident.get(victim)
                    if entry is None or entry[1:] != (count, last):
                        continue
                    if victim in needed:
                        held.append((count, last, victim))
                        continue
                    slot = resident.pop(victim)[0]
                    break
            tick += 1
            resident[key] = (slot, counts[key], tick)
            heapq.heappush(heap, (counts[key], tick, key))
            misses.append((key, slot))
        for entry in held:
            heapq.heappush(heap, entry)
        batches.append(misses)
        if on_event is not None:
            on_event(event_index, resident)
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity-gib", type=float, required=True)
    parser.add_argument("--expert-bytes", type=int, default=17_301_504)
    parser.add_argument("--repeat", type=int, default=1,
                        help="Replay the same trace repeatedly to separate cold fill from steady demand")
    parser.add_argument("--policy", choices=["lru", "frequency"], default="lru")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.capacity_gib <= 0 or args.expert_bytes <= 0 or args.repeat < 1:
        parser.error("Capacity and expert size must be positive")
    events = [json.loads(line) for line in args.trace.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    if not events:
        parser.error("Trace is empty")
    slots = int(args.capacity_gib * 2**30 // args.expert_bytes)
    batches = (replay_keys if args.policy == "lru" else replay_frequency_keys)(
        events * args.repeat, slots)
    misses = sum(map(len, batches))
    per_pass_misses = [sum(map(len, batches[i * len(events):(i + 1) * len(events)]))
                       for i in range(args.repeat)]
    result = {
        "trace": str(args.trace), "events": len(events), "repeat": args.repeat,
        "policy": args.policy,
        "capacity_gib": args.capacity_gib, "capacity_slots": slots,
        "allocated_cache_gib": slots * args.expert_bytes / 2**30,
        "expert_bytes": args.expert_bytes, "misses": misses,
        "per_pass_misses": per_pass_misses,
        "h2d_bytes": misses * args.expert_bytes,
        "h2d_gib": misses * args.expert_bytes / 2**30,
        "source": "single_repeated_pinned_payload",
    }
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required unless --dry-run is set")
        host = torch.empty(args.expert_bytes, dtype=torch.uint8, pin_memory=True)
        host.fill_(73)
        gpu = torch.empty((slots, args.expert_bytes), dtype=torch.uint8, device="cuda")
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        gpu_ms = 0.0
        per_pass_gpu_ms = [0.0] * args.repeat
        for batch_idx, batch in enumerate(batches):
            if not batch:
                continue
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                start.record()
                for _, slot in batch:
                    gpu[slot].copy_(host, non_blocking=True)
                end.record()
            end.synchronize()  # The event's experts must be ready before compute.
            elapsed = start.elapsed_time(end)
            gpu_ms += elapsed
            per_pass_gpu_ms[batch_idx // len(events)] += elapsed
        wall_s = time.perf_counter() - wall_start
        result.update({
            "h2d_cuda_event_ms": gpu_ms,
            "per_pass_h2d_cuda_event_ms": per_pass_gpu_ms,
            "replay_wall_ms": wall_s * 1000,
            "h2d_effective_gib_s": result["h2d_gib"] / (gpu_ms / 1000),
            "replay_effective_gib_s": result["h2d_gib"] / wall_s,
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        })
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
