"""Measure batched greedy generation for any reference checkpoint variant."""

import argparse
import hashlib
import json

import numpy as np

from compare_generation import generate
from decode_v2 import add_decode_arguments, load_decode_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_decode_arguments(parser)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Rounds must be positive")
    model, prompts, kind = load_decode_inputs(args, parser)
    generate(model, prompts, args.new_tokens)
    ttfts, tpots, totals = [], [], []
    reference = None
    for _ in range(args.rounds):
        ttft, steps, tokens = generate(model, prompts, args.new_tokens)
        if reference is None:
            reference = tokens
        elif not np.array_equal(reference.numpy(), tokens.numpy()):
            raise AssertionError("Generated tokens changed between rounds")
        ttfts.append(ttft)
        tpots.extend(steps)
        totals.append(ttft + sum(steps))
    print(json.dumps(dict(
        kind=kind, batch=args.requests, prompt_tokens=args.prompt_len,
        new_tokens=args.new_tokens, rounds=args.rounds,
        ttft_p50_ms=float(np.median(ttfts)),
        tpot_p50_ms=float(np.median(tpots)),
        tpot_p95_ms=float(np.percentile(tpots, 95)),
        total_p50_ms=float(np.median(totals)),
        generated_sha256=hashlib.sha256(reference.numpy().tobytes()).hexdigest(),
    )))


if __name__ == "__main__":
    main()
