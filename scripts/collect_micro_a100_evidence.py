"""Import only completed A100 artifacts and recheck the matched controls."""

import argparse
import json
from math import ceil
from pathlib import Path
import shutil
from statistics import mean, median

from replay_dac_cache_order import CacheModel


EXPERT_BYTES = 336 * 2**20


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, document):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(document, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    stage.replace(path)


def nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def summarize(values):
    ordered = sorted(values)
    n = len(ordered)
    return dict(mean=mean(ordered), p50=median(ordered), p95=ordered[ceil(.95*n)-1], n=n)


def collect_training(source, output):
    header = output / "matched_training_100m.json"
    existing = read(header)
    for kind in ("two", "two_no_swap", "single"):
        run = source / f"train_100m_{kind}"
        metrics, decode = run/"metrics.jsonl", run/"decode.jsonl"
        if not (nonempty(metrics) and nonempty(decode)):
            continue
        curves = read_lines(metrics)
        expected = list(range(1, existing["steps"]+1))
        if [row["step"] for row in curves] != expected or curves[-1]["target_tokens"] != existing["train_tokens"]:
            raise ValueError(f"Trained token budget or step order disagrees in {kind}")
        timing = read_lines(decode)
        if len(timing) != 3 or any(row["kind"] != kind for row in timing):
            raise ValueError(f"Incomplete or mixed decode trials in {kind}")
        existing["runs"][kind] = dict(val_nll=curves[-1]["val_nll"],
                                     decode_ms=median(row["p50_ms"] for row in timing),
                                     eval=[row for row in curves if "val_nll" in row],
                                     median_train_tok_s=median(row["tokens_per_s"] for row in curves[100:]))
        retained = output / "matched_training_runs" / kind
        retained.mkdir(parents=True, exist_ok=True)
        for path in (metrics, decode):
            shutil.copyfile(path, retained/path.name)
    write(header, existing)


def collect_global(source, output):
    raw = {}
    settings = set()
    for direction in ("forward", "reverse"):
        path = source / f"physical_global_{direction}.json"
        if not nonempty(path):
            continue
        case = read(path)
        if not case["bitwise_same_output"]:
            raise ValueError("Cross-layer placement changed output")
        raw[direction] = case
        for trial in case["trials"].values():
            rows = trial["trials"]
            if any(row["kernel_read_bytes"] != case["tile_bytes"]*row["missing_tiles"] for row in rows):
                raise ValueError("Physical reads exceed the missing-tile accounting")
            settings.add((case["capture_sha256"], case["plan_sha256"], trial["resident_bytes"],
                          trial["gpu_staging_bytes"], tuple(row["capture_index"] for row in rows)))
    if not raw:
        return
    if len(settings) != 1:
        raise ValueError("Cross-layer placement compared different captures or budgets")
    write(output/"physical_global_residency.json", raw)


def collect_delivery(source, output):
    raw = {}
    for stem in ("batched_smoke", "batched_full"):
        group = {suffix: read(source/f"{stem}_{suffix}.json")
                 for suffix in ("dac_native", "pinned_direct", "pinned_buffered", "pinned_adaptive", "hbm_first")
                 if nonempty(source/f"{stem}_{suffix}.json")}
        if group:
            raw[stem] = group
    if not raw:
        return
    audit = {}
    for group, cases in raw.items():
        if "dac_native" not in cases:
            continue
        compare = ("depth", "batch_size", "hbm_slots", "host_slots", "ssd_prefetch", "prompt_sha256", "fit_capture_sha256")
        reference = cases["dac_native"]
        settings = tuple(reference[k] for k in compare)
        sequence = lambda run: [(x["token"], x["logit_sha256"]) for trial in run["trials"]
                                for x in (trial["prefill"], *trial["decode"])]
        audit[group] = {name: dict(config_match=tuple(run[k] for k in compare)==settings,
                                  prompt_match=[r["prompt_ids"] for r in run["trials"]]
                                  ==[r["prompt_ids"] for r in reference["trials"]],
                                  matched_output=sequence(run)==sequence(reference))
                        for name, run in cases.items()}
    write(output/"mixtral_batched_delivery.json", dict(raw=raw, audit=audit))


def collect_order(source, output):
    raw, audit = {}, {}
    for direction in ("forward", "reverse", "decode1"):
        path = source/f"dac_order_{direction}.json"
        if not nonempty(path):
            continue
        case = read(path)
        if not case["bitwise_same_output"]:
            raise ValueError("Order-only replay changed outputs")
        raw[direction] = case
        rows = {}
        for trial in case["runs"]:
            model = CacheModel(case["rank"], case["hbm_slots"], case["host_slots"])
            expected_reads, actual_reads, copies = 0, 0, 0
            for token in trial["tokens"]:
                raw_ids = token["expert_ids"]
                ids = [key for row in raw_ids for key in row] if isinstance(raw_ids[0], list) else raw_ids
                keys = list(dict.fromkeys(ids))
                if case["dispatch"] == "id":
                    keys.sort()
                expected = model.dispatch(keys, trial["cache_order"])
                if token["h2d_experts"] != expected["h2d"]:
                    raise ValueError(f"Native H2D submissions diverged from model in {direction}")
                expected_reads += expected["disk"]
                actual_reads += token["kernel_read_bytes"]
                copies += token["h2d_experts"]
            rows[trial["cache_order"]] = dict(timing=summarize([r["ms"] for r in trial["tokens"]]),
                                              h2d_experts=copies, expected_disk_experts=expected_reads,
                                              actual_read_bytes=actual_reads,
                                              residual_read_bytes=actual_reads-expected_reads*EXPERT_BYTES)
        audit[direction] = rows
    if raw:
        write(output/"dac_cache_order_a100.json", dict(raw=raw, audit=audit))


def collect_fusions(source, output):
    runs = {f.stem: read_lines(f) for pattern in ("fused_isolated_*.jsonl", "resident_graph_*.jsonl")
            for f in source.glob(pattern) if nonempty(f)}
    if runs:
        write(output/"composed_decode_followup.json", runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted files from a completed run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for collect in (collect_training, collect_global, collect_delivery, collect_order, collect_fusions):
        collect(args.source, args.output)


if __name__ == "__main__":
    main()
