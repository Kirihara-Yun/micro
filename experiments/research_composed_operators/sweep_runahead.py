"""Replay every measured decode step under explicit synthetic service costs."""

import argparse
import json

import numpy as np

from study_request_runahead import summarize, traced_fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout")
    parser.add_argument("trace")
    parser.add_argument("--fast-ms", type=float, default=0.05)
    parser.add_argument("--launch-ms", type=float, nargs="+", default=[0.05, 0.1, 0.5, 1.0])
    parser.add_argument("--per-request-ms", type=float, default=0.05)
    parser.add_argument("--per-miss-ms", type=float, nargs="+", default=[0.0, 0.02, 0.1, 0.5, 1.0])
    parser.add_argument("--hold-ms", type=float, nargs="+", default=[0.0])
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as source:
        steps = source["choices"].shape[3]
        batch = json.loads(str(source["metadata"]))["batch_size"]
    for launch in args.launch_ms:
        for per_miss in args.per_miss_ms:
            for hold in args.hold_ms:
                rows = []
                for step in range(steps):
                    fetch, _ = traced_fetch(args.layout, args.trace, step,
                                            args.fast_ms, per_miss)
                    rows.append(summarize(fetch, launch, args.per_request_ms, batch, hold))
                ratios = np.array([r["makespan_ratio_barrier_over_runahead"] for r in rows])
                print(json.dumps({"launch_ms": launch, "per_miss_ms": per_miss, "hold_ms": hold,
                                  "mean_ratio": float(ratios.mean()),
                                  "median_ratio": float(np.median(ratios)),
                                  "fraction_runahead_wins": float((ratios > 1.001).mean()),
                                  "min_ratio": float(ratios.min()),
                                  "max_ratio": float(ratios.max())}), flush=True)


if __name__ == "__main__":
    main()
