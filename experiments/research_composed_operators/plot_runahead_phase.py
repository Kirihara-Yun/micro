"""Plot the schedule-model phase boundary from a JSONL sweep."""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.source, encoding="utf-8")]
    launches = sorted({row["launch_ms"] for row in rows})
    misses = sorted({row["per_miss_ms"] for row in rows})
    ratio = np.array([[next(row["mean_ratio"] for row in rows
                            if row["launch_ms"] == a and row["per_miss_ms"] == m)
                       for m in misses] for a in launches])
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    image = ax.imshow(ratio, cmap="RdBu", vmin=0.6, vmax=1.6, aspect="auto")
    for i, a in enumerate(launches):
        for j, m in enumerate(misses):
            ax.text(j, i, f"{ratio[i, j]:.2f}×", ha="center", va="center",
                    fontsize=11, color="white" if ratio[i, j] < 0.76 or ratio[i, j] > 1.43 else "black")
    ax.set_xticks(range(len(misses)), [str(x) for x in misses])
    ax.set_yticks(range(len(launches)), [str(x) for x in launches])
    ax.set_xlabel("Synthetic wait per cold candidate (ms)")
    ax.set_ylabel("Synthetic GPU batch launch cost (ms)")
    ax.set_title("Barrier / runahead makespan; >1 favors runahead")
    fig.colorbar(image, ax=ax, label="Ratio")
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
