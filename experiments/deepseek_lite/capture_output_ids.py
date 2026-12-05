"""Capture identical greedy requests from resident and KT-cache variants."""

import argparse
import json
from pathlib import Path

from three_day_workload import post, prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("diverse", "correlated"), required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    result = post(args.url, {"text": prompts(args.kind, args.batch, "short", args.seed),
                             "sampling_params": {"temperature": 0,
                                                 "max_new_tokens": args.tokens,
                                                 "ignore_eos": True}})
    if not isinstance(result, list) or len(result) != args.batch:
        raise RuntimeError("Unexpected batch response")
    ids = [item["output_ids"] for item in result]
    if any(len(row) != args.tokens for row in ids):
        raise RuntimeError("A request returned the wrong number of tokens")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"config": vars(args) | {"output": str(args.output)},
                                       "output_ids": ids}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
