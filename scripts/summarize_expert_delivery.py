"""Validate direct-read expert delivery logs and summarize the measured trade-offs."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median


def summarize(record):
    trials = record["trials"]
    if record["schema"] != "micro-expert-delivery-v1" or not trials:
        raise ValueError("Expected at least one recorded expert delivery trial")
    disk_bytes = record["disk_read_bytes"]
    actual = [trial["kernel_read_bytes"] for trial in trials if "kernel_read_bytes" in trial]
    if any(count != disk_bytes for count in actual):
        raise ValueError(f"Kernel and requested read bytes differ in {record['run']}")
    if (record["explicit_host_buffers_bytes"] > record["host_budget_bytes"] or
            record["explicit_device_weight_buffers_bytes"] > record["gpu_budget_bytes"]):
        raise ValueError(f"Explicit buffers exceed the configured budget in {record['run']}")
    walls = sorted(trial["wall_ms"] for trial in trials)
    return dict(
        trials=len(trials), wall_p50_ms=median(walls), wall_p95_ms=walls[ceil(0.95 * len(walls)) - 1],
        first_compute_p50_ms=median(trial["first_compute_ms"] for trial in trials),
        read_p50_ms=median(sum(trial["read_ms"]) for trial in trials),
        copy_p50_ms=median(sum(trial["copy_ms"]) for trial in trials),
        compute_p50_ms=median(sum(trial["compute_ms"]) for trial in trials),
        disk_mib=disk_bytes / 2**20, host_mib=record["explicit_host_buffers_bytes"] / 2**20,
        gpu_mib=record["explicit_device_weight_buffers_bytes"] / 2**20,
        max_abs_error=record["max_abs_error"], source_sha256=record["source_sha256"],
        kernel_read_bytes_verified_trials=len(actual),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory with raw JSON results")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in sorted(args.input.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") == "micro-expert-delivery-v1":
            records.append(dict(run=path.stem, **record))
    data = {record["run"]: summarize(record) for record in records}
    if not data:
        parser.error("No delivery records found")
    with args.raw.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    keys = ("wall_p50_ms", "first_compute_p50_ms")
    whole = data["cold_L15_E3_native-whole"]
    pipeline = data["cold_L15_E3_pipeline"]
    output = dict(
        source="A100 single-expert replay, controls use the same FP16 values",
        mixtral=dict(whole=whole[keys[0]], pipeline=pipeline[keys[0]],
                     first_whole=whole[keys[1]], first_pipeline=pipeline[keys[1]]),
        geometry=[dict(tiles=tiles, **data[f"geom_{tiles}_pipeline"]) for tiles in (2, 4, 8, 16)],
        partial=[dict(resident_tiles=keep, **data[f"partial_{keep}"]) for keep in (0, 1, 2, 4, 6)],
        raw_runs=data,
    )
    with args.summary.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
