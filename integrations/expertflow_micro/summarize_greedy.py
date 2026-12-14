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
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    ref_prompts, ref_summary, ref_batches = read_log(args.reference)
    cand_prompts, cand_summary, cand_batches = read_log(args.candidate)
    if ref_prompts != cand_prompts:
        raise ValueError("Prompt selections differ")
    if ref_summary["output_sha256"] != cand_summary["output_sha256"]:
        raise ValueError("Generated outputs differ")
    for key in ("batch_size", "new_tokens", "warmed_batches", "prompt_selection"):
        if ref_summary[key] != cand_summary[key]:
            raise ValueError(f"Workload field {key} differs")
    if [row["batch"] for row in ref_batches] != [row["batch"] for row in cand_batches]:
        raise ValueError("Batch indices differ")

    fields = ("ttft_p50_ms", "tpot_p50_ms", "throughput_tok_s", "h2d_bytes", "num_misses")
    changes = {
        key: (cand_summary[key] / ref_summary[key] - 1) * 100
        for key in fields
    }
    print(json.dumps({
        "prompts": ref_prompts,
        "outputs_equal": True,
        "reference": ref_summary,
        "candidate": cand_summary,
        "candidate_vs_reference_change_pct": changes,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
