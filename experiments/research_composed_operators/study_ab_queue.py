"""Deterministic A/B request-queue model with one GPU and one DMA engine.

This is a scheduling feasibility model, not an end-to-end benchmark. Both A
and B choices become known after attention because both routers consume x.
"""

import argparse
import heapq
import json

import numpy as np

from streaminfer_policy import DefragPolicy


def cold_from_trace(layout_path, trace_path, step=1, first=0, requests=8):
    with np.load(layout_path, allow_pickle=False) as source:
        hot = source["selected"]
    with np.load(trace_path, allow_pickle=False) as source:
        choices = source["choices"]
        metadata = json.loads(str(source["metadata"]))
    layers, stages, rows, steps, groups = choices.shape
    if stages != 2 or first < 0 or first + requests > rows or not 0 <= step < steps:
        raise ValueError("invalid trace slice")
    candidates = metadata["n_candidates"]
    cold = np.empty((requests, layers, 2), dtype=np.int32)
    for layer in range(layers):
        for stage in range(2):
            keys = choices[layer, stage, first:first + requests, step, :]
            keys = keys + (stage * groups + np.arange(groups)) * candidates
            cold[:, layer, stage] = (~np.isin(keys, hot[layer])).sum(axis=-1)
    return cold


def simulate(cold, *, prefetch_b, attention_ms, a_ms, b_ms, launch_ms,
             dma_start_ms, dma_per_miss_ms, max_batch=8, barrier=False):
    """Return per-request completion and resource usage for a fixed decode step."""
    cold = np.asarray(cold)
    if cold.ndim != 3 or cold.shape[2] != 2 or np.any(cold < 0):
        raise ValueError("cold must have shape [requests, layers, 2]")
    if min(cold.shape[:2]) < 1 or max_batch < 1:
        raise ValueError("positive request, layer and batch counts required")
    if min(attention_ms, a_ms, b_ms, launch_ms, dma_start_ms,
           dma_per_miss_ms) < 0:
        raise ValueError("negative service time")
    n, layers, _ = cold.shape
    ready = [[] for _ in range(layers * 3)]
    ready[0] = list(range(n))
    dma_queue = []
    dma_ready = np.zeros((n, layers, 2), dtype=bool)
    dma_submitted = np.zeros_like(dma_ready)
    phase = np.zeros((n, layers), dtype=np.int8)
    events = []
    serial = 0
    now = 0.0
    gpu_idle = dma_idle = True
    gpu_busy_ms = dma_busy_ms = 0.0
    gpu_launches = 0
    completed = [None] * n
    policy = DefragPolicy(layers)

    def submit_fetch(request, layer, stage):
        nonlocal serial
        if dma_submitted[request, layer, stage]:
            raise AssertionError("duplicate fetch")
        dma_submitted[request, layer, stage] = True
        misses = int(cold[request, layer, stage])
        if not misses:
            dma_ready[request, layer, stage] = True
            maybe_ready(request, layer)
        else:
            serial += 1
            # A first, then FIFO. B is known at the same point but need not
            # delay A's critical path on the single DMA engine.
            heapq.heappush(dma_queue, (stage, serial, request, layer, misses))

    def maybe_ready(request, layer):
        if phase[request, layer] == 1 and dma_ready[request, layer, 0]:
            phase[request, layer] = 2
            ready[3 * layer + 1].append(request)
        elif phase[request, layer] == 3 and dma_ready[request, layer, 1]:
            phase[request, layer] = 4
            ready[3 * layer + 2].append(request)

    while any(x is None for x in completed):
        if gpu_idle and any(ready):
            node = policy.choose([len(queue) for queue in ready])
            batch, ready[node] = ready[node][:max_batch], ready[node][max_batch:]
            layer, stage = divmod(node, 3)
            service = (attention_ms, a_ms, b_ms)[stage]
            duration = launch_ms + service * len(batch)
            gpu_busy_ms += duration
            gpu_launches += 1
            gpu_idle = False
            serial += 1
            heapq.heappush(events, (now + duration, serial, "gpu", layer, stage, batch))
        if dma_idle and dma_queue:
            stage, _, request, layer, misses = heapq.heappop(dma_queue)
            duration = dma_start_ms + misses * dma_per_miss_ms
            dma_busy_ms += duration
            dma_idle = False
            serial += 1
            heapq.heappush(events, (now + duration, serial, "dma", layer, stage, request))
        if not events:
            raise RuntimeError("scheduler deadlocked")
        now, _, kind, layer, stage, payload = heapq.heappop(events)
        if kind == "dma":
            dma_idle = True
            dma_ready[payload, layer, stage] = True
            maybe_ready(payload, layer)
        else:
            gpu_idle = True
            for request in payload:
                if stage == 0:
                    phase[request, layer] = 1
                    submit_fetch(request, layer, 0)
                    if prefetch_b:
                        submit_fetch(request, layer, 1)
                elif stage == 1:
                    phase[request, layer] = 3
                    if not prefetch_b:
                        submit_fetch(request, layer, 1)
                    maybe_ready(request, layer)
                else:
                    if layer + 1 == layers:
                        completed[request] = now
                    elif not barrier or all(phase[:, layer] == 5):
                        ready[3 * (layer + 1)].append(request)
                    phase[request, layer] = 5
            if barrier and stage == 2 and layer + 1 < layers and np.all(phase[:, layer] == 5):
                ready[3 * (layer + 1)].extend(range(n))
    return {"completion_ms": completed, "makespan_ms": max(completed),
            "mean_completion_ms": float(np.mean(completed)),
            "gpu_busy_ms": gpu_busy_ms, "dma_busy_ms": dma_busy_ms,
            "gpu_launches": gpu_launches}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--attention-ms", type=float, default=0.02)
    p.add_argument("--a-ms", type=float, default=0.03)
    p.add_argument("--b-ms", type=float, default=0.02)
    p.add_argument("--launch-ms", type=float, default=0.01)
    p.add_argument("--dma-start-ms", type=float, default=0.01)
    p.add_argument("--dma-per-miss-ms", type=float, default=0.02)
    args = p.parse_args()
    cold = cold_from_trace(args.layout, args.trace, args.step, requests=args.requests)
    cases = {}
    for barrier in (True, False):
        for prefetch in (False, True):
            name = f"{'barrier' if barrier else 'queue'}_{'prefetch' if prefetch else 'serial'}"
            cases[name] = simulate(cold, prefetch_b=prefetch,
                                   attention_ms=args.attention_ms, a_ms=args.a_ms,
                                   b_ms=args.b_ms, launch_ms=args.launch_ms,
                                   dma_start_ms=args.dma_start_ms,
                                   dma_per_miss_ms=args.dma_per_miss_ms,
                                   max_batch=args.requests, barrier=barrier)
    print(json.dumps({"step": args.step, "requests": args.requests,
                      "cold_reads": cold.sum(axis=(0, 1)).tolist(), "cases": cases}))


if __name__ == "__main__":
    main()
