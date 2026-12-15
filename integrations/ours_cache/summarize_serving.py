"""Summarize the paired ours / KT / paged SGLang runs."""

import argparse
import json
from pathlib import Path
from statistics import median


FIELDS = ("ttft_p50_ms", "tpot_p50_ms", "tok_s")


def read(path: Path, prompt: int, batch: int, tokens: int):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"Empty benchmark file: {path}")
    if any((row["prompt_tokens"], row["batch"], row["new_tokens"]) !=
           (prompt, batch, tokens) for row in rows):
        raise ValueError(f"Workload mismatch: {path}")
    return {**{field: median(row[field] for row in rows) for field in FIELDS},
            "rounds": len(rows),
            "output_hashes": sorted({row["output_sha256"] for row in rows})}


def summarize(directory: Path, prompts, batches, tokens):
    result = []
    for prompt in prompts:
        for batch in batches:
            measured = {}
            for variant in ("ours", "paged", "kt"):
                first = read(directory / f"{variant}_p{prompt}_b{batch}.jsonl", prompt, batch, tokens)
                repeat = read(directory / f"{variant}_repeat_p{prompt}_b{batch}.jsonl",
                              prompt, batch, tokens)
                measured[variant] = {
                    **{field: median((first[field], repeat[field])) for field in FIELDS},
                    "first": first, "repeat": repeat,
                    "output_stable": len(set(first["output_hashes"] + repeat["output_hashes"])) == 1,
                }
            result.append({"prompt_tokens": prompt, "batch": batch, "new_tokens": tokens,
                           "methods": measured,
                           "ours_vs_paged_tpot_reduction_pct":
                               (1 - measured["ours"]["tpot_p50_ms"] /
                                measured["paged"]["tpot_p50_ms"]) * 100,
                           "ours_vs_kt_tpot_reduction_pct":
                               (1 - measured["ours"]["tpot_p50_ms"] /
                                measured["kt"]["tpot_p50_ms"]) * 100})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    body = json.dumps(summarize(args.directory, args.prompt_lengths, args.batches,
                                args.new_tokens), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    else:
        print(body)


if __name__ == "__main__":
    main()
