"""Summarize matched carried-routing serving runs and verify token parity."""

import argparse
import json
from pathlib import Path
from statistics import median


METRICS = ("ttft_p50_ms", "tpot_p50_ms", "tok_s")
BASE_VARIANTS = ("control", "carry_late", "carry_early")


def load(path, rounds):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != rounds or [row["round"] for row in rows] != list(range(1, rounds + 1)):
        raise ValueError(f"Incomplete measurement: {path}")
    hashes = {row["output_sha256"] for row in rows}
    if len(hashes) != 1:
        raise ValueError(f"Generated tokens changed between rounds: {path}")
    return {"metrics": {key: median(row[key] for row in rows) for key in METRICS},
            "output_sha256": next(iter(hashes))}


def peak_gpu_mib(path):
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(",")
        if len(parts) != 2:
            continue
        try:
            values.append(int(parts[1].strip().split()[0]))
        except ValueError:
            continue
    if not values:
        raise ValueError(f"Missing GPU memory samples: {path}")
    return max(values)


def summarize(folder, rounds, prompt_lengths, batches):
    output = {}
    for prompt in prompt_lengths:
        for batch in batches:
            key = f"p{prompt}_b{batch}"
            variants = {}
            for variant in BASE_VARIANTS:
                first = load(folder / f"{variant}_{key}.jsonl", rounds)
                repeat = load(folder / f"{variant}_repeat_{key}.jsonl", rounds)
                if first["output_sha256"] != repeat["output_sha256"]:
                    raise ValueError(f"Output changed on repeat: {variant}, {key}")
                variants[variant] = {
                    "metrics": {metric: median((first["metrics"][metric],
                                                repeat["metrics"][metric]))
                                for metric in METRICS},
                    "output_sha256": first["output_sha256"],
                    "run_metrics": [first["metrics"], repeat["metrics"]],
                    "peak_gpu_mib": max(peak_gpu_mib(
                        folder / f"{name}_gpu_memory.csv")
                        for name in (variant, variant + "_repeat")),
                }
            if variants["carry_late"]["output_sha256"] != variants["carry_early"]["output_sha256"]:
                raise ValueError(f"Early prefetch changed generated tokens: {key}")
            late = variants["carry_late"]["metrics"]
            early = variants["carry_early"]["metrics"]
            control = variants["control"]["metrics"]
            output[key] = {
                "variants": variants,
                "early_vs_late": {
                    "ttft_reduction_pct": 100 * (1 - early["ttft_p50_ms"] / late["ttft_p50_ms"]),
                    "tpot_reduction_pct": 100 * (1 - early["tpot_p50_ms"] / late["tpot_p50_ms"]),
                    "throughput_gain_pct": 100 * (early["tok_s"] / late["tok_s"] - 1),
                },
                "early_vs_control": {
                    "ttft_reduction_pct": 100 * (1 - early["ttft_p50_ms"] / control["ttft_p50_ms"]),
                    "tpot_reduction_pct": 100 * (1 - early["tpot_p50_ms"] / control["tpot_p50_ms"]),
                    "throughput_gain_pct": 100 * (early["tok_s"] / control["tok_s"] - 1),
                },
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--prompts", type=int, nargs="+", default=(32, 128, 256))
    parser.add_argument("--batches", type=int, nargs="+", default=(1, 4))
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.rounds, args.prompts, args.batches),
                     indent=2))


if __name__ == "__main__":
    main()
