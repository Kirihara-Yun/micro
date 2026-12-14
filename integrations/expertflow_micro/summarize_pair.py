"""Summarize matched ExpertFlow teacher-forced benchmark logs."""

import argparse
import json
import re
from pathlib import Path


def value(text: str, label: str) -> float:
    match = re.search(rf"^{re.escape(label)}:\s+([0-9.]+)", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Missing {label}")
    return float(match.group(1))


def record(text: str, prefix: str) -> dict | None:
    match = re.search(rf"^{re.escape(prefix)}\s+(\{{.*\}})$", text, re.MULTILINE)
    return json.loads(match.group(1)) if match else None


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    if "Traceback" in text or "ChildFailedError" in text:
        raise ValueError(f"Failed benchmark: {path}")
    batch_match = re.search(r"\bbatch_size=(\d+)", text)
    tokens_match = re.search(r"\bmax_new_tokens=(\d+)", text)
    if not batch_match or not tokens_match:
        raise ValueError(f"Missing workload config: {path}")
    batch_size = int(batch_match.group(1))
    new_tokens = int(tokens_match.group(1))
    latency = record(text, "MICRO_LATENCY_SUMMARY")
    if latency is None:
        raise ValueError(f"Missing latency summary: {path}")
    warmed_batches = latency["warmed_batches"]
    elapsed_ms = value(text, "Elapsed time")
    top1 = [
        json.loads(line.removeprefix("MICRO_FINAL_TOP1 "))
        for line in text.splitlines()
        if line.startswith("MICRO_FINAL_TOP1 ")
    ]
    return {
        "path": str(path),
        "batch_size": batch_size,
        "new_tokens": new_tokens,
        "warmed_batches": warmed_batches,
        "elapsed_ms": elapsed_ms,
        "throughput_tok_s": batch_size * new_tokens * warmed_batches * 1000 / elapsed_ms,
        "hit_rate": value(text, "Final hit rate"),
        "peak_gpu_gb": value(text, "Max GPU memory usage"),
        "prefill_step_p50_ms": latency["prefill_step_p50_ms"],
        "decode_step_p50_ms": latency["decode_step_p50_ms"],
        "transfer": record(text, "MICRO_TRANSFER"),
        "final_top1": top1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    records = {path.stem: parse_log(path) for path in args.logs}
    print(json.dumps(records, indent=2, ensure_ascii=False))
    hashes = [entry["final_top1"] for entry in records.values() if entry["final_top1"]]
    if len(hashes) > 1:
        print("final_top1_equal=" + str(all(item == hashes[0] for item in hashes[1:])))


if __name__ == "__main__":
    main()
