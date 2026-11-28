"""Build the slide data directly from the retained experiment records."""

import argparse
import json
from pathlib import Path
from math import ceil
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_bars(record):
    bars = []
    for layer, label in (("L0_E0", "L0"), ("L15_E3", "L15")):
        probe = record[layer]
        if not probe["bitwise_same_output"]:
            raise ValueError("DAC delivery outputs were not bitwise equal")
        for method, title in (("dac_native", "原生"), ("pinned_direct", "直读")):
            samples = [t for t in probe["trials"] if t["method"] == method]
            if {sample["kernel_read_bytes"] for sample in samples} != {probe["payload_bytes"]}:
                raise ValueError("Native and direct probes did not read equal weight bytes")
            bars.append(dict(label=f"{label} · {title}", direct=method == "pinned_direct",
                             ms=median(sample["complete_ms"] for sample in samples)))
    return bars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    base = read(args.directory / "expert_delivery_summary.json")
    result = {key: base[key] for key in ("mixtral", "geometry", "partial")}
    source = args.directory / "native_dac_delivery.json"
    if source.exists():
        result["dac_probe"] = benchmark_bars(read(source))
    joint = args.directory / "mixtral_joint_residency.json"
    independent = args.directory / "mixtral_independent_residency.json"
    if joint.exists() or independent.exists():
        case = read(joint)["sequential"] if joint.exists() else read(independent)
        selected = case["aggregate_across_layers"]["8"]
        policy_titles = [
            ("whole_mean", "整专家"),
            ("uniform", "均匀分片"),
            ("tiled_constrained_tail", "逐层优化"),
            ("joint_tiled_tail", "全路径优化"),
        ]
        result["residency"] = [
            dict(label=title, mean=selected[policy]["mean_missing_tiles"],
                 p95=selected[policy]["p95_missing_tiles"], whole=policy == "whole_mean")
            for policy, title in policy_titles if policy in selected
        ]
    cache = args.directory / "native_dac_cache_replay.json"
    if cache.exists():
        data = read(cache)
        bars = []
        for layer, record in sorted(data.items(), key=lambda item: int(item[0])):
            for row in record["runs"]:
                direct = row["method"] == "pinned_direct"
                samples = sorted(token["ms"] for token in row["tokens"])
                p95 = samples[(95 * len(samples) + 99) // 100 - 1]
                bars.append(dict(label=f"L{layer} · {'直读' if direct else '原生'}",
                                 direct=direct, p95=p95, p50=median(samples)))
        result["dac_cache"] = bars
    physical = args.directory / "physical_tile_residency.json"
    if physical.exists():
        cases = read(physical)
        rows = []
        for direction in ("forward", "reverse"):
            run = cases[direction]
            if not run["bitwise_same_output"]:
                raise ValueError("Unequal physical replay output")
            starts = {(policy["resident_bytes"], policy["gpu_staging_bytes"])
                      for policy in run["trials"].values()}
            if len(starts) != 1:
                raise ValueError("Unequal physical replay byte budget")
        for key, title in (("whole_mean", "整专家"), ("joint_tiled_tail", "联合分片"),
                           ("uniform", "均匀分片")):
            samples = [sorted(row["ms"] for row in case["trials"][key]["trials"])
                       for case in cases.values()]
            rows.append(dict(label=title, whole=key == "whole_mean",
                             mean=mean(mean(sample) for sample in samples),
                             p95=mean(sample[ceil(0.95 * len(sample)) - 1] for sample in samples)))
        result["physical"] = rows
    fineweb = args.directory / "fineweb_incremental_residency.json"
    if fineweb.exists():
        sample = read(fineweb)
        records = sample["aggregate_across_layers"]["8"]
        result["fineweb"] = [
            dict(label=title, mean=records[key]["mean_missing_tiles"],
                 p95=records[key]["p95_missing_tiles"], whole=key in ("whole_mean", "online_whole_lru"))
            for key, title in (("whole_mean", "整专家静态"), ("online_whole_lru", "整专家 LRU"),
                               ("joint_tiled_tail", "联合分片"), ("uniform", "均匀分片"))
        ]
    target = args.directory / "deck_evidence.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
