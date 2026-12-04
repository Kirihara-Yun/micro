"""Visualize layer-step cache misses for one DeepSeek-V2-Lite decode trace."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_cache_optimality import EXPERT_BYTES, event_keys, offline_misses
from replay_expert_cache import replay_frequency_keys, replay_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity-gib", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.trace.open(encoding="utf-8")]
    n = len(events)
    steps = n // 26
    slots = int(args.capacity_gib * 2**30 // EXPERT_BYTES)
    repeated = events * 2
    values = {
        "LRU": [len(batch) for batch in replay_keys(repeated, slots)][n:],
        "Online frequency": [len(batch) for batch in replay_frequency_keys(repeated, slots)][n:],
        "Future-aware reference": offline_misses(event_keys(repeated), slots)[n:],
    }
    vmax = max(max(v) for v in values.values())
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), dpi=160,
                             sharex=True, sharey=True)
    for ax, (label, counts) in zip(axes, values.items()):
        matrix = np.zeros((26, steps))
        for event, misses in zip(events, counts):
            matrix[int(event["layer"]) - 1, int(event["step"])] = misses
        im = ax.imshow(matrix, origin="lower", aspect="auto", cmap="YlOrRd",
                       vmin=0, vmax=vmax)
        ax.set(title=f"{label}  |  {sum(counts):,} misses",
               xlabel="Generated token step")
        ax.set_xticks([0, 7, 15, 23, 31])
        ax.set_yticks([0, 4, 9, 14, 19, 25], [1, 5, 10, 15, 20, 26])
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
    axes[0].set_ylabel("MoE layer")
    fig.colorbar(im, ax=axes, label="Expert-sized transfers per layer-step",
                 fraction=.025, pad=.02)
    fig.subplots_adjust(left=.06, right=.91, bottom=.13, top=.88, wspace=.08)
    fig.savefig(args.output, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
