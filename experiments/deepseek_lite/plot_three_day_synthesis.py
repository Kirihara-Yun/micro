"""Plot the paired workload, footprint, and cache-policy results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parents[2] / "reports/2026-12-04"


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))["rows"]


def main():
    runs = read("v2_three_day_summary.json")
    temporal = read("v2_three_day_temporal_analysis.json")
    optimal = (read("v2_cache_optimality_8_16g.json") +
               read("v2_cache_optimality_24g.json"))
    lookup = {(r["day"], r["case"]): r for r in runs}
    colors = {4: "#4f79a7", 8: "#d58a48", 16: "#6c9b80"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), dpi=160)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    for batch in (4, 8, 16):
        points = []
        for r in runs:
            if not r["case"].startswith(f"diverse_b{batch}_"):
                continue
            c = lookup[(r["day"], r["case"].replace("diverse", "correlated"))]
            points.append((r["unique_per_event"] - c["unique_per_event"],
                           r["tpot_ms"] - c["tpot_ms"]))
        ax.scatter(*zip(*points), s=31, alpha=.78, color=colors[batch],
                   label=f"batch {batch}")
    ax.axhline(0, color="#aeb5b8", linewidth=.8)
    ax.set(xlabel="Extra distinct experts / layer-step",
           ylabel="Extra resident TPOT (ms)",
           title="A. Matched workload effect")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for kind, color in (("diverse", "#d58a48"), ("correlated", "#4f79a7")):
        z = [r for r in temporal if r["case"].startswith(kind) and "_b1_" not in r["case"]]
        ax.scatter([r["footprint_gib"] for r in z],
                   [lookup[(r["day"], r["case"])]["replay"]["24"]["misses"][1]
                    / lookup[(r["day"], r["case"])]["events"] for r in z],
                   s=25, color=color, alpha=.55, label=kind)
    ax.axvline(24, linestyle="--", linewidth=1.2, color="#31383d")
    ax.set(xlabel="Distinct routed-expert footprint (GiB)",
           ylabel="24 GiB LRU miss / layer-step, pass 2",
           title="B. Cache capacity boundary")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    for i, kind in enumerate(("diverse", "correlated")):
        reductions = []
        for cap in (8, 16, 24):
            z = [r for r in optimal if r["capacity_gib"] == cap and
                 r["case"].startswith(kind) and "_b1_" not in r["case"]]
            lru = sum(r["lru_pass_misses"][1] for r in z)
            hindsight = sum(r["offline_pass_misses"][1] for r in z)
            reductions.append(100 * (1 - hindsight / lru))
        xs = [j + (i - .5) * .33 for j in range(3)]
        ax.bar(xs, reductions, width=.33,
               color="#d58a48" if kind == "diverse" else "#4f79a7",
               label=kind)
    ax.set_xticks(range(3), ["8 GiB", "16 GiB", "24 GiB"])
    ax.set_ylim(0, 90)
    ax.set(ylabel="Miss reduction with future knowledge (%)",
           title="C. Offline cache-policy headroom")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e7e9e9", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
    fig.tight_layout(w_pad=2.4)
    output = BASE / "v2_three_day_synthesis.png"
    fig.savefig(output, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
