"""Compare actual greedy generation, including prefill, argmax, and KV decode."""

import argparse
from functools import partial
import hashlib
import json
import time

import numpy as np
import torch

from decode_v2 import add_decode_arguments, load_decode_inputs
from execution_runtime import CUDA_POLICIES, GRAPH_POLICY, POLICIES, SHARED_A_POLICIES, install_policy
from model_v2 import KVCache


@torch.inference_mode()
def generate(model, prompts, count):
    cache = KVCache(prompts.size(1) + count - 1)

    def sync():
        if prompts.is_cuda:
            torch.cuda.synchronize(prompts.device)

    sync()
    start = time.perf_counter()
    logits = model(prompts, cache)
    token = logits[:, -1:].argmax(dim=-1)
    sync()
    ttft = (time.perf_counter() - start) * 1000
    output = [token]
    steps = []
    for _ in range(count - 1):
        start = time.perf_counter()
        logits = model(token, cache)
        token = logits[:, -1:].argmax(dim=-1)
        sync()
        steps.append((time.perf_counter() - start) * 1000)
        output.append(token)
    return ttft, steps, torch.cat(output, dim=1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_decode_arguments(parser)
    parser.add_argument("--decode-batch-size", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--policies", nargs="+", default=["resident", "staged-joint-pinned", "mapped-pull"],
                        choices=(*POLICIES, *CUDA_POLICIES, GRAPH_POLICY, *SHARED_A_POLICIES))
    args = parser.parse_args()
    if args.decode_batch_size < 1 or args.requests != args.decode_batch_size or args.rounds < 1:
        parser.error("This entry expects one batch: requests must equal decode-batch-size")
    if len(set(args.policies)) != len(args.policies):
        parser.error("Use distinct policies")

    reference = None
    for policy in ("reference", *args.policies):
        configure = None if policy == "reference" else partial(install_policy, policy=policy)
        model, prompts, kind = load_decode_inputs(args, parser, configure=configure)
        if kind not in ("single", "two", "two_no_swap", "two_shared_a", "two_a4"):
            parser.error("Expected a composed FFN checkpoint")
        generate(model, prompts, args.new_tokens)
        if prompts.is_cuda:
            torch.cuda.reset_peak_memory_stats(prompts.device)
        ttfts, tpots, totals = [], [], []
        for _ in range(args.rounds):
            ttft, steps, tokens = generate(model, prompts, args.new_tokens)
            if reference is None:
                reference = tokens
            elif not torch.equal(reference, tokens):
                raise AssertionError(f"Generated tokens differ for {policy}")
            ttfts.append(ttft)
            tpots.extend(steps)
            totals.append(ttft + sum(steps))
        result = dict(
            kind=kind, policy=policy, batch=args.decode_batch_size,
            prompt_tokens=args.prompt_len, new_tokens=args.new_tokens, rounds=args.rounds,
            ttft_p50_ms=float(np.median(ttfts)),
            ttft_p95_ms=float(np.percentile(ttfts, 95)),
            tpot_p50_ms=float(np.median(tpots)),
            tpot_p95_ms=float(np.percentile(tpots, 95)),
            generation_total_p50_ms=float(np.median(totals)),
            generated_throughput_p50_tok_s=float(np.median(
                prompts.size(0) * args.new_tokens * 1000 / np.asarray(totals))),
            generated_sha256=hashlib.sha256(reference.numpy().tobytes()).hexdigest(),
        )
        if prompts.is_cuda:
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(prompts.device)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
