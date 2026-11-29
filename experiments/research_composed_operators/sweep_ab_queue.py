"""Sweep measured decode routes through the A/B queue feasibility model."""

import argparse
import json

import numpy as np

from study_ab_queue import cold_from_trace, simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--attention-ms", type=float, default=0.02)
    p.add_argument("--a-ms", type=float, default=0.03)
    p.add_argument("--b-ms", type=float, default=0.02)
    p.add_argument("--dma-start-ms", type=float, default=0.01)
    p.add_argument("--launch-ms", nargs="+", type=float, default=[0.005, 0.02, 0.05])
    p.add_argument("--dma-per-miss-ms", nargs="+", type=float, default=[0.005, 0.02, 0.1])
    args = p.parse_args()
    with np.load(args.trace, allow_pickle=False) as source:
        steps = source["choices"].shape[3]
    for launch in args.launch_ms:
        for per_miss in args.dma_per_miss_ms:
            records = {name: [] for name in
                       ("barrier_serial", "barrier_prefetch", "queue_serial", "queue_prefetch")}
            for step in range(1, steps):  # step 0 is prompt prefill, not decode
                cold = cold_from_trace(args.layout, args.trace, step, requests=args.requests)
                for barrier in (True, False):
                    for prefetch in (False, True):
                        name = f"{'barrier' if barrier else 'queue'}_{'prefetch' if prefetch else 'serial'}"
                        records[name].append(simulate(
                            cold, prefetch_b=prefetch, barrier=barrier,
                            attention_ms=args.attention_ms, a_ms=args.a_ms,
                            b_ms=args.b_ms, launch_ms=launch,
                            dma_start_ms=args.dma_start_ms,
                            dma_per_miss_ms=per_miss,
                            max_batch=args.requests))
            summary = {name: {
                "mean_makespan_ms": float(np.mean([x["makespan_ms"] for x in runs])),
                "mean_completion_ms": float(np.mean([x["mean_completion_ms"] for x in runs])),
                "mean_gpu_launches": float(np.mean([x["gpu_launches"] for x in runs])),
            } for name, runs in records.items()}
            base = [x["makespan_ms"] for x in records["barrier_serial"]]
            for name, runs in records.items():
                summary[name]["fraction_beats_barrier_serial"] = float(np.mean(
                    [run["makespan_ms"] < baseline for run, baseline in zip(runs, base)]))
            print(json.dumps({"decode_steps": steps - 1, "launch_ms": launch,
                              "dma_per_miss_ms": per_miss, "cases": summary}), flush=True)


if __name__ == "__main__":
    main()
