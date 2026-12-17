"""Fit a global-budget A/B hot layout and evaluate disjoint route misses."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_stage_aware_layout import fit, read, replay


def make_layout(calibration, heldout, output, *, slots, b_weight=1.0, cohort=4):
    calibration_meta, counts, _ = read(calibration, cohort)
    heldout_meta, _, windows = read(heldout, cohort)
    for key in ("num_layers", "num_groups", "num_candidates", "block_bytes",
                "checkpoint_sha256"):
        if calibration_meta[key] != heldout_meta[key]:
            raise ValueError(f"Mismatched route traces: {key}")
    cal_start = calibration_meta["row_offset"]
    held_start = heldout_meta["row_offset"]
    if max(cal_start, held_start) < min(
        cal_start + calibration_meta["requests"],
        held_start + heldout_meta["requests"],
    ):
        raise ValueError("Calibration and held-out rows must be disjoint")
    if slots < len(counts):
        raise ValueError("The global budget must give every layer at least one slot")
    stage_keys = calibration_meta["num_groups"] * calibration_meta["num_candidates"]
    mask = fit(counts, slots, b_weight, stage_keys)
    selected = np.full((len(mask), int(mask.sum(axis=1).max())), -1, dtype=np.int32)
    for layer, row in enumerate(mask):
        keys = np.flatnonzero(row)
        selected[layer, :len(keys)] = keys
    if int((selected >= 0).sum()) != slots:
        raise AssertionError("The layout does not meet its matrix budget")
    result = dict(
        calibration=str(calibration), heldout=str(heldout), total_slots=slots,
        b_weight=b_weight, cohort=cohort, slots_by_layer=mask.sum(axis=1).tolist(),
        **replay(heldout_meta, windows, mask),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, selected=selected,
                        metadata=np.array(json.dumps(result)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--heldout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--slots", required=True, type=int)
    parser.add_argument("--b-weight", type=float, default=1.0)
    parser.add_argument("--cohort", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(make_layout(
        args.calibration, args.heldout, args.output, slots=args.slots,
        b_weight=args.b_weight, cohort=args.cohort,
    ), indent=2))


if __name__ == "__main__":
    main()
