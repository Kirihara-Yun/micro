"""Plot the paired route entropy and LRU miss curves from analyzer JSON."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swap", type=Path)
    parser.add_argument("no_swap", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.swap.open(encoding="utf-8") as stream:
        swap = json.load(stream)
    with args.no_swap.open(encoding="utf-8") as stream:
        no_swap = json.load(stream)
    left, right = swap["metadata"], no_swap["metadata"]
    if "token_sha256" in left and "token_sha256" in right:
        matching_key = "token_sha256"
    elif left.get("forward_mode") == right.get("forward_mode") == "fixed-token KV decode":
        matching_key = "fed_token_sha256"
    else:
        matching_key = "prompt_sha256"
    if left[matching_key] != right[matching_key]:
        raise ValueError(f"Compared traces must share {matching_key}")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    colors = {"Cross-group exchange": "#2563a5", "Identity mapping": "#d97732"}
    for label, summary in (("Cross-group exchange", swap), ("Identity mapping", no_swap)):
        entropy = [sum(stage["entropy_bits_mean"] for stage in layer["stages"]) / 2
                   for layer in summary["routes"]]
        axes[0].plot(range(len(entropy)), entropy, marker="o", lw=2, label=label, color=colors[label])
        capacity = [item["capacity_fraction"] for item in summary["cache"]]
        miss = [item["lru_miss_rate"] for item in summary["cache"]]
        axes[1].plot(capacity, miss, marker="o", lw=2, label=label, color=colors[label])
    axes[0].set(xlabel="Transformer layer", ylabel="Mean route entropy (bits)",
                title="Candidate use by layer")
    axes[0].set_xticks(range(len(swap["routes"])))
    axes[1].set(xlabel="HBM cache capacity / candidate bank", ylabel="LRU miss rate",
                title="Candidate access locality", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].grid(alpha=0.2)
    axes[0].grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.08))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
