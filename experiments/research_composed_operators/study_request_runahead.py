"""Explore the batching-versus-runahead boundary with a small discrete-event model.

This is a schedule model, not an end-to-end latency benchmark. All times are
explicit inputs so the shape of the result can be checked before engine work.
"""

import argparse
import heapq
import json

import numpy as np


def barrier(fetch, launch, per_request):
    now = 0.0
    for layer in range(len(fetch[0])):
        now += max(row[layer] for row in fetch) + launch + len(fetch) * per_request
    return [now] * len(fetch)


def runahead(fetch, launch, per_request, max_batch, hold_ms=0.0):
    requests, layers = len(fetch), len(fetch[0])
    events = [(fetch[i][0], i, 0) for i in range(requests)]
    heapq.heapify(events)
    ready = []
    gpu_free = 0.0
    completed = [None] * requests
    while events or ready:
        if not ready:
            gpu_free = max(gpu_free, events[0][0])
        while events and events[0][0] <= gpu_free:
            ready.append(heapq.heappop(events)[1:])
        if hold_ms and events and len(ready) < max_batch:
            deadline = gpu_free + hold_ms
            while events and events[0][0] <= deadline and len(ready) < max_batch:
                arrival, request, layer = heapq.heappop(events)
                ready.append((request, layer))
                gpu_free = max(gpu_free, arrival)
            if len(ready) < max_batch:
                gpu_free = deadline
        # Greedy service: batch jobs already ready, never wait to form a batch.
        ready.sort(key=lambda job: (job[1], job[0]))
        batch, ready = ready[:max_batch], ready[max_batch:]
        done = gpu_free + launch + per_request * len(batch)
        for request, layer in batch:
            if layer + 1 == layers:
                completed[request] = done
            else:
                heapq.heappush(events, (done + fetch[request][layer + 1], request, layer + 1))
        gpu_free = done
    return completed


def summarize(fetch, launch, per_request, max_batch, hold_ms=0.0):
    baseline = barrier(fetch, launch, per_request)
    async_times = runahead(fetch, launch, per_request, max_batch, hold_ms)
    return {"requests": len(fetch), "layers": len(fetch[0]),
            "launch_ms": launch, "per_request_ms": per_request,
            "hold_ms": hold_ms,
            "barrier_makespan_ms": max(baseline),
            "runahead_makespan_ms": max(async_times),
            "runahead_mean_completion_ms": sum(async_times) / len(async_times),
            "makespan_ratio_barrier_over_runahead": max(baseline) / max(async_times)}


def traced_fetch(layout_path, trace_path, step, fast_ms, per_miss_ms):
    with np.load(layout_path, allow_pickle=False) as source:
        hot = source["selected"]
    with np.load(trace_path, allow_pickle=False) as source:
        choices = source["choices"]
        metadata = json.loads(str(source["metadata"]))
    layers, stages, rows, steps, groups = choices.shape
    if not 0 <= step < steps:
        raise ValueError("step outside trace")
    candidates = metadata["n_candidates"]
    offsets = ((np.arange(stages)[:, None, None] * groups
                + np.arange(groups)[None, None, :]) * candidates)
    fetch = np.empty((rows, layers), dtype=float)
    cold = np.empty((rows, layers), dtype=np.int32)
    for layer in range(layers):
        keys = choices[layer, :, :, step, :] + offsets
        cold[:, layer] = (~np.isin(keys, hot[layer])).sum(axis=(0, 2))
    fetch[:] = fast_ms + cold * per_miss_ms
    return fetch.tolist(), cold.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--slow-ms", type=float, default=2.0)
    parser.add_argument("--fast-ms", type=float, default=0.05)
    parser.add_argument("--slow-every", type=int, default=4,
                        help="One request-layer pair in this many has a slow fetch")
    parser.add_argument("--launch-ms", type=float, default=0.10)
    parser.add_argument("--per-request-ms", type=float, default=0.05)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--hold-ms", type=float, default=0.0)
    parser.add_argument("--layout")
    parser.add_argument("--trace")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--per-miss-ms", type=float, default=0.2)
    args = parser.parse_args()
    if min(args.requests, args.layers, args.slow_every, args.max_batch) <= 0:
        parser.error("counts must be positive")
    if args.hold_ms < 0:
        parser.error("hold-ms must be nonnegative")
    if bool(args.layout) != bool(args.trace):
        parser.error("--layout and --trace must be supplied together")
    cold = None
    if args.trace:
        fetch, cold = traced_fetch(args.layout, args.trace, args.step,
                                   args.fast_ms, args.per_miss_ms)
    else:
        fetch = [[args.slow_ms if (i * 17 + layer * 13) % args.slow_every == 0
                  else args.fast_ms for layer in range(args.layers)]
                 for i in range(args.requests)]
    print(json.dumps({"input_fetch_ms": fetch, "cold_blocks": cold,
                      **summarize(fetch, args.launch_ms, args.per_request_ms,
                                  args.max_batch, args.hold_ms)}))


if __name__ == "__main__":
    main()
