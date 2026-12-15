"""Measure trained A/B with the reference ExpertFlow candidate cache.

This is an in-process correctness/performance probe, not the optimized SGLang
serving path. Timings include Python candidate staging and exclude HTTP.
"""

import argparse
import hashlib
import json
import statistics
import time

import numpy as np
import torch

from expertflow_ab import install_expertflow_ab
from model import ModelConfig
from model_v2 import CausalTransformer, KVCache


def generate(model, prompts: torch.Tensor, new_tokens: int):
    cache = KVCache(prompts.shape[1] + new_tokens)
    step_ms = []
    output = []
    token = prompts
    with torch.inference_mode():
        for step in range(new_tokens):
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits = model(token, cache)
            token = logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - start) * 1000)
            output.append(token.cpu().numpy().tobytes())
    return step_ms, hashlib.sha256(b"".join(output)).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--hot-layout", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--prefetch-b", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    cfg = ModelConfig(**settings["config"])
    if settings["kind"] != "two":
        parser.error("Expected a two-stage A/B checkpoint")
    model = CausalTransformer(cfg, "two")
    model.load_state_dict(state["model"])
    del state
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    layout = np.load(args.hot_layout)["selected"]
    cache = install_expertflow_ab(model, layout, prefetch_b=args.prefetch_b,
                                  dtype=torch.bfloat16, device=torch.device("cuda"))
    data = np.load(args.prompts, mmap_mode="r")
    prompts = torch.from_numpy(np.asarray(data[:args.batch, :args.prompt_length],
                                          dtype=np.int64)).cuda()
    if prompts.shape != (args.batch, args.prompt_length):
        parser.error("Prompt matrix is too small")
    measured = []
    for round_index in range(-args.warmups, args.rounds):
        before = cache.stats()
        steps, output_hash = generate(model, prompts, args.new_tokens)
        after = cache.stats()
        if round_index < 0:
            continue
        row = {
            "round": round_index,
            "prefetch_b": args.prefetch_b,
            "batch": args.batch,
            "prompt_length": args.prompt_length,
            "new_tokens": args.new_tokens,
            "ttft_ms": steps[0],
            "tpot_p50_ms": statistics.median(steps[1:]),
            "throughput_tok_s": args.batch * args.new_tokens / (sum(steps) / 1000),
            "h2d_bytes": after["h2d_bytes"] - before["h2d_bytes"],
            "d2h_bytes": after["d2h_bytes"] - before["d2h_bytes"],
            "prefetch_swaps": after["prefetch_swaps"] - before["prefetch_swaps"],
            "demand_misses": after["num_misses"] - before["num_misses"],
            "output_sha256": output_hash,
        }
        print(json.dumps(row), flush=True)
        measured.append(row)
    if len({row["output_sha256"] for row in measured}) != 1:
        raise AssertionError("Generated output changed between rounds")


if __name__ == "__main__":
    main()
