"""Screen stage-aware GPU layouts on disjoint A/B decode-route traces.

The B/A weight ratio is a hypothesized critical-path cost ratio. This script
reports actual held-out misses by stage and never treats the weighted sum as
measured TPOT.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def read(path: Path, cohort: int):
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if meta.get("type") != "metadata" or meta.get("num_stages") != 2:
            raise ValueError("Expected two-stage micro route trace")
        layers, groups, candidates = (meta["num_layers"], meta["num_groups"],
                                      meta["num_candidates"])
        counts = np.zeros((layers, 2 * groups * candidates), dtype=np.int64)
        windows = defaultdict(set)
        seen = set()
        for line in stream:
            row = json.loads(line)
            if row.get("type") != "route":
                continue
            layer = row["layer"]
            position = row["position"]
            cohort_id = row["request"] // cohort
            for stage, stage_ids in enumerate(row["stages"]):
                for group, candidate in enumerate(stage_ids):
                    key = (stage * groups + group) * candidates + candidate
                    event = (cohort_id, position, layer, key)
                    if event in seen:
                        continue
                    seen.add(event)
                    counts[layer, key] += 1
                    windows[cohort_id, position, layer].add(key)
    return meta, counts, windows


def fit(counts, total_slots: int, b_weight: float, stage_keys: int):
    if not 0 < total_slots <= counts.size or b_weight <= 0:
        raise ValueError("Invalid GPU slot budget or stage weight")
    weighted = counts.astype(np.float64)
    weighted[:, stage_keys:] *= b_weight
    # Every layer receives a slot even when its calibration routes are absent.
    chosen = np.zeros_like(counts, dtype=bool)
    chosen[np.arange(len(counts)), weighted.argmax(axis=1)] = True
    order = np.argsort(-weighted.ravel(), kind="stable")
    remaining = order[~chosen.ravel()[order]][:total_slots-len(counts)]
    chosen.ravel()[remaining] = True
    return chosen


def replay(meta, windows, chosen):
    groups, candidates = meta["num_groups"], meta["num_candidates"]
    stage_keys = groups * candidates
    hits = [0, 0]
    misses = [0, 0]
    for (_, _, layer), keys in windows.items():
        for key in keys:
            stage = int(key >= stage_keys)
            if chosen[layer, key]:
                hits[stage] += 1
            else:
                misses[stage] += 1
    return {"hits": hits, "misses": misses,
            "total_cold_bytes": sum(misses) * meta["block_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--cohort", type=int, default=4)
    parser.add_argument("--b-weights", nargs="+", type=float,
                        default=(0.25, 0.5, 1, 2, 4))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cal_meta, counts, _ = read(args.calibration, args.cohort)
    held_meta, _, windows = read(args.heldout, args.cohort)
    for field in ("num_layers", "num_groups", "num_candidates", "block_bytes",
                  "checkpoint_sha256"):
        if cal_meta[field] != held_meta[field]:
            raise ValueError(f"Calibration and held-out differ in {field}")
    if cal_meta["row_offset"] == held_meta["row_offset"]:
        raise ValueError("Calibration and held-out request ranges must differ")
    stage_keys = cal_meta["num_groups"] * cal_meta["num_candidates"]
    rows = []
    for weight in args.b_weights:
        chosen = fit(counts, args.slots, weight, stage_keys)
        result = replay(held_meta, windows, chosen)
        rows.append({"b_weight": weight, "slots_by_layer": chosen.sum(axis=1).tolist(),
                     **result})
    result = {"calibration": str(args.calibration), "heldout": str(args.heldout),
              "cohort": args.cohort, "total_slots": args.slots, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["b_weight"], "A/B misses", row["misses"],
              "cold MB", round(row["total_cold_bytes"] / 1e6, 2))


if __name__ == "__main__":
    main()
