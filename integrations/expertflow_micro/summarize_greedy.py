"""Validate and summarize a matched ExpertFlow greedy generation pair."""

import argparse
import json
from pathlib import Path


def read_log(path: Path) -> tuple[dict, dict, list[dict]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if "Traceback" in text or "ChildFailedError" in text:
        raise ValueError(f"Failed run: {path}")

    def records(prefix: str) -> list[dict]:
        return [
            json.loads(line[len(prefix) :])
            for line in text.splitlines()
            if line.startswith(prefix)
        ]

    prompts = records("MICRO_GREEDY_PROMPTS ")
    batches = records("MICRO_GREEDY_BATCH ")
    summaries = records("MICRO_GREEDY_SUMMARY ")
    if len(summaries) != 1 or len(prompts) > 1:
        raise ValueError(f"Incomplete run: {path}")
    if len(batches) != summaries[0]["warmed_batches"] + 1:
        raise ValueError(f"Missing batches: {path}")
    if not prompts:
        count = summaries[0]["batch_size"] * len(batches)
        prompts = [{"indices": list(range(count)), "selection": "first"}]
        summaries[0]["prompt_selection"] = "first"
    return prompts[0], summaries[0], batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("no_prefetch", type=Path)
    parser.add_argument("online_predict", type=Path)
    args = parser.parse_args()
    no_prompts, no_summary, no_batches = read_log(args.no_prefetch)
    on_prompts, on_summary, on_batches = read_log(args.online_predict)
    if no_prompts != on_prompts:
        raise ValueError("Prompt selections differ")
    if no_summary["output_sha256"] != on_summary["output_sha256"]:
        raise ValueError("Generated outputs differ")
    for key in ("batch_size", "new_tokens", "warmed_batches", "prompt_selection"):
        if no_summary[key] != on_summary[key]:
            raise ValueError(f"Workload field {key} differs")
    if [row["batch"] for row in no_batches] != [row["batch"] for row in on_batches]:
        raise ValueError("Batch indices differ")

    fields = ("ttft_p50_ms", "tpot_p50_ms", "throughput_tok_s", "h2d_bytes", "num_misses")
    changes = {
        key: (on_summary[key] / no_summary[key] - 1) * 100
        for key in fields
    }
    print(json.dumps({
        "prompts": no_prompts,
        "outputs_equal": True,
        "no_prefetch": no_summary,
        "online_predict": on_summary,
        "online_vs_no_prefetch_change_pct": changes,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
