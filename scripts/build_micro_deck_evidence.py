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


def summarize_physical(cases, scale, policies):
    rows = []
    for run in cases.values():
        if not run["bitwise_same_output"]:
            raise ValueError("Unequal physical replay output")
        starts = {(policy["resident_bytes"], policy["gpu_staging_bytes"])
                  for policy in run["trials"].values()}
        if len(starts) != 1:
            raise ValueError("Unequal physical replay byte budget")
    for key, title in policies:
        samples = [sorted(row["ms"] for row in case["trials"][key]["trials"])
                   for case in cases.values()]
        rows.append(dict(label=title, whole="whole" in key,
                         mean=mean(mean(sample) for sample in samples) / scale,
                         p95=mean(sample[ceil(0.95 * len(sample)) - 1] for sample in samples) / scale))
    return rows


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
    for suffix, key, scale in (("", "physical", 1), ("_16", "physical16", 1000)):
        physical = args.directory / f"physical_tile_residency{suffix}.json"
        if physical.exists():
            labels = [("whole_mean", "整专家"), ("joint_tiled_tail", "联合分片"), ("uniform", "均匀分片")]
            result[key] = summarize_physical(read(physical), scale, labels)
    physical_global = args.directory / "physical_global_residency.json"
    if physical_global.exists():
        raw = read(physical_global)
        labels = [("global_whole_tail", "跨层整专家"), ("global_tiled_tail", "跨层分片"), ("uniform", "均匀分片")]
        result["physical_global"] = dict(runs=len(raw), rows=summarize_physical(raw, 1000, labels),
                                         tokens=next(iter(raw.values()))["tokens"])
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
    full = args.directory / "mixtral_native_vs_direct_e2e.json"
    if full.exists():
        pair = read(full)["full"]
        native, direct = pair["dac_native"], pair["pinned_direct"]
        if native["cache_by_layer"] != direct["cache_by_layer"]:
            raise ValueError("End-to-end replay changed cache statistics")
        rows = []
        for name, title in (("dac_native", "DAC 原生"), ("pinned_direct", "对齐 pinned 直读")):
            run = pair[name]
            trial = run["trials"][0]
            rows.append(dict(label=title, whole=name == "dac_native",
                             ttft=trial["prefill"]["ms"] / 1000,
                             decode_p50=median(entry["ms"] for entry in trial["decode"]) / 1000))
        reference = native["trials"][0]
        actual = direct["trials"][0]
        a = [reference["prefill"], *reference["decode"]]
        b = [actual["prefill"], *actual["decode"]]
        if len(a) != len(b) or any(x["logit_sha256"] != y["logit_sha256"] for x, y in zip(a, b)):
            raise ValueError("End-to-end replay changed logits")
        result["e2e"] = rows
    ablation = args.directory / "dac_staging_ablation.json"
    if ablation.exists():
        data = read(ablation)
        labels = {
            "dac_native": "原生冷读",
            "dac_buffered_pinned": "缓冲读入 pinned",
            "pinned_direct": "pinned 直读",
            "dac_buffered_warm": "原生热页缓存",
            "dac_buffered_pinned_warm": "热页直接进入 pinned",
        }
        rows = {}
        for regime, record in data.items():
            rows[regime] = []
            for method in labels:
                samples = [r for r in record["trials"] if r["method"] == method]
                if samples:
                    rows[regime].append(dict(label=labels[method], whole=method == "dac_native",
                                             ms=median(row["complete_ms"] for row in samples)))
        result["staging"] = rows
    partial_pages = args.directory / "dac_partial_page_cache.json"
    if partial_pages.exists():
        record = read(partial_pages)
        if not record["bitwise_same_output"]:
            raise ValueError("Adaptive reader changed the output")
        trials = record["trials"]
        result["partial_pages"] = {
            method: [dict(fraction=fraction, ms=median(t["complete_ms"] for t in trials
                                                      if t["geometry"] == "prefix" and t["method"] == method
                                                      and t["fraction"] == fraction))
                     for fraction in sorted({t["fraction"] for t in trials})]
            for method in ("direct", "buffered", "adaptive")
        }
    host = args.directory / "host_cache_cgroup.json"
    if host.exists():
        rows = []
        for record in read(host).values():
            if not isinstance(record, dict):
                continue
            samples = sorted(trial["ms"] for trial in record["trials"])
            rows.append(dict(limit=record["limit_bytes"] // 2**30,
                             explicit=record["method"] == "explicit_lru",
                             read_gib=sum(t["kernel_read_bytes"] for t in record["trials"]) / 2**30,
                             p95=samples[ceil(0.95 * len(samples)) - 1]))
        result["host"] = sorted(rows, key=lambda row: (row["limit"], row["explicit"]))
    global_residency = args.directory / "fineweb_global_residency.json"
    if global_residency.exists():
        records = read(global_residency)["aggregate_across_layers"]["8"]
        titles = [("whole_mean", "逐层整专家"), ("global_whole_tail", "跨层整专家"),
                  ("global_tiled_tail", "跨层分片"), ("uniform", "均匀分片")]
        result["global_residency"] = [
            dict(label=label, mean=records[key]["mean_missing_tiles"],
                 p95=records[key]["p95_missing_tiles"], whole="whole" in key)
            for key, label in titles
        ]
    bounds = args.directory / "fineweb_placement_bounds.json"
    if bounds.exists():
        result["placement_bounds"] = [
            dict(label="原序拆分" if name == "sequential" else f"拆分 {name}",
                 p95=run["heldout_paired_bootstrap"]["deltas"]["p95_missing_tiles"],
                 tail=run["heldout_paired_bootstrap"]["deltas"]["tail_mean_missing_tiles"])
            for name, run in read(bounds).items()
        ]
    order_sweep = args.directory / "dac_order_sweep.json"
    if order_sweep.exists():
        selected = {row["batch"]: row["outcomes"]["1+2"] for row in read(order_sweep)["records"]
                    if row["dispatch"] == "id" and row["layout"] == "interleaved" and row["batch"] in (1, 4)}
        labels = (("native", "DAC 原生"), ("hbm-first", "先用显存"), ("resident-first", "两级命中先用"))
        result["dac_order"] = {str(batch): [
            dict(label=label, disk=rows[method]["disk"]["total"], copies=rows[method]["h2d"]["total"],
                 disk_p95=rows[method]["disk"]["p95"], extra_disk=rows[method]["extra_disk"]["total"],
                 extra_h2d=rows[method]["extra_h2d"]["total"])
            for method, label in labels
        ] for batch, rows in selected.items()}
    tier_budget = args.directory / "dac_tier_budget.json"
    if tier_budget.exists():
        groups = read(tier_budget)["dac_tier_budget_b4"]["outcomes"]
        result["dac_tier_budget"] = {
            method: {setup: values["heldout"]["disk"] for setup, values in setups.items()}
            for method, setups in groups.items()
        }
    a100_order = args.directory / "dac_cache_order_a100.json"
    if a100_order.exists():
        records = read(a100_order)
        directions = [records["audit"][name] for name in ("forward", "reverse") if name in records["audit"]]
        if directions:
            labels = (("native", "DAC 原生"), ("hbm-first", "先用显存"), ("resident-first", "两级命中先用"))
            result["dac_order_a100"] = dict(runs=len(directions), rows=[
                dict(label=label, whole=key == "native",
                     disk=mean(run[key]["actual_read_bytes"]/2**30 for run in directions),
                     p95=mean(run[key]["timing"]["p95"]/1000 for run in directions),
                     copies=mean(run[key]["h2d_experts"] for run in directions))
                for key, label in labels
            ])
    batched = args.directory / "mixtral_batched_delivery.json"
    if batched.exists():
        report = read(batched)
        variants = report["raw"].get("batched_full", {})
        audits = report["audit"].get("batched_full", {})
        labels = (("dac_native", "DAC 原生"), ("pinned_direct", "对齐直读"), ("hbm_first", "直读 + 显存先用"))
        result["batched_full"] = [
            dict(label=label, whole=mode == "dac_native", first=variants[mode]["trials"][0]["prefill"]["ms"]/1000,
                 decode=median(s["ms"]/1000 for s in variants[mode]["trials"][0]["decode"]))
            for mode, label in labels if mode in audits and all(audits[mode].values())
        ]
    training = args.directory / "matched_training_100m.json"
    if training.exists():
        runs = read(training)["runs"]
        pair = runs["two_no_swap"]["val_nll"] - runs["two"]["val_nll"]
        result["matched_training"] = dict(swap_gain=pair, **runs)
    decode = args.directory / "composed_decode_followup.json"
    if decode.exists():
        report = read(decode)
        result["resident_graph"] = []
        for kind in ("single", "two", "two_no_swap"):
            verified = {row["policy"]: row for row in report.get(f"resident_graph_{kind}", [])
                        if row.get("passed") and row["max_abs_logit_delta"] == 0}
            eager = verified.get("resident")
            graph = verified.get("resident-graph")
            if eager and graph:
                result["resident_graph"].append(dict(
                    kind=kind, p50=median(graph["p50_ms_by_round"]), eager=median(eager["p50_ms_by_round"]),
                    device_peak=graph["peak_allocated_bytes"], eager_peak=eager["peak_allocated_bytes"],
                ))
    target = args.directory / "deck_evidence.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
