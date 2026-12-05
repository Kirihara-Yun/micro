"""Measure prompt-token NLL through the same SGLang HTTP endpoint."""

import argparse
import json
import math
from pathlib import Path

from three_day_workload import post, prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("diverse", "correlated"), required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", choices=("short", "long"), default="short")
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    response = post(args.url, {
        "text": prompts(args.kind, args.batch, args.length, args.seed),
        "sampling_params": {"temperature": 0, "max_new_tokens": 1,
                            "ignore_eos": True},
        "return_logprob": True,
        "return_text_in_logprobs": False,
        "logprob_start_len": 0,
    })
    if not isinstance(response, list) or len(response) != args.batch:
        raise RuntimeError("Unexpected logprob response")
    values = []
    for item in response:
        for entry in item["meta_info"]["input_token_logprobs"]:
            if entry is None or entry[0] is None:
                continue
            value = float(entry[0])
            if not math.isfinite(value):
                raise RuntimeError("Nonfinite input logprob")
            values.append(value)
    if not values:
        raise RuntimeError("SGLang returned no input token logprobs")
    result = {"kind": args.kind, "batch": args.batch, "length": args.length,
              "seed": args.seed,
              "tokens": len(values), "mean_nll": -sum(values) / len(values)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
