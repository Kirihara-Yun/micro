"""Trace the matrices actually selected by a trained carried A/B decoder.

The carried A route at layer l is the B route at layer l-1. Router1 at those
layers is intentionally unused, so ordinary router hooks would misreport it.
The output schema is accepted by fit_hot_from_jsonl.py and the stage-aware
layout fitter.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

SOURCE = Path(os.environ.get(
    "MICRO_VERTICAL_BASE",
    Path(__file__).resolve().parents[1] / "research_composed_operators",
))
sys.path.insert(0, str(SOURCE))

from model import ModelConfig, _router_top1  # noqa: E402
from model_v2 import KVCache  # noqa: E402
from model_vertical import VerticalTransformer  # noqa: E402


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


@torch.inference_mode()
def export(checkpoint, prompts, output, *, row_offset=0, requests=32,
           prompt_len=32, new_tokens=32, mode="greedy", device="cpu", bf16=False):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if settings["kind"] != "two_vertical_carry":
        raise ValueError("Expected a two_vertical_carry checkpoint")
    cfg = ModelConfig(**settings["config"])
    data = np.load(prompts, mmap_mode="r")
    if (data.ndim != 2 or requests < 1 or row_offset < 0 or
            row_offset + requests > len(data) or prompt_len < 1 or
            new_tokens < 2 or prompt_len + new_tokens - 1 > min(data.shape[1], cfg.context)):
        raise ValueError("Requests or sequence length exceed data/model capacity")
    if mode not in ("greedy", "fixed"):
        raise ValueError("mode must be greedy or fixed")
    model = VerticalTransformer(cfg, settings["kind"])
    model.load_state_dict(state["model"], strict=True)
    model.to(device=device, dtype=torch.bfloat16 if bf16 else torch.float32).eval()
    captured = {}
    hooks = []

    def observe(layer, stage):
        def hook(_module, _input, logits):
            shaped = logits.unflatten(-1, (cfg.n_groups, cfg.n_candidates))
            _, ids = _router_top1(shaped, cfg.router_temp)
            captured[layer, stage] = ids[:, -1].detach().cpu()
        return hook

    for layer, block in enumerate(model.layers):
        if layer == 0:
            hooks.append(block.ffn.router1.register_forward_hook(observe(layer, 0)))
        hooks.append(block.ffn.router2.register_forward_hook(observe(layer, 1)))

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as stream:
            metadata = dict(
                type="metadata", schema="micro-routes-v1", kind=settings["kind"],
                checkpoint_sha256=digest(checkpoint), tokens_sha256=digest(prompts),
                row_offset=row_offset, requests=requests, route_mode=mode,
                prompt_len=prompt_len, decode_steps=new_tokens - 1,
                num_layers=cfg.n_layers, num_stages=2, num_groups=cfg.n_groups,
                num_candidates=cfg.n_candidates, block_bytes=cfg.group_dim**2 *
                (2 if bf16 else 4), dtype="bfloat16" if bf16 else "float32",
            )
            stream.write(json.dumps(metadata) + "\n")
            for request in range(requests):
                tokens = torch.from_numpy(np.asarray(
                    data[row_offset + request, :prompt_len + new_tokens - 1],
                    dtype=np.int64).copy()).to(device)
                cache = KVCache(prompt_len + new_tokens - 1)
                captured.clear()
                logits = model(tokens[None, :prompt_len], cache)
                token = logits[:, -1:].argmax(dim=-1)
                for position in range(prompt_len, prompt_len + new_tokens - 1):
                    captured.clear()
                    if mode == "fixed":
                        token = tokens[None, position:position + 1]
                    logits = model(token, cache)
                    for layer in range(cfg.n_layers):
                        a = captured[0, 0] if layer == 0 else captured[layer - 1, 1]
                        b = captured[layer, 1]
                        stream.write(json.dumps(dict(
                            type="route", request=request, position=position,
                            layer=layer, stages=[a[0].tolist(), b[0].tolist()],
                        )) + "\n")
                    token = logits[:, -1:].argmax(dim=-1)
    finally:
        for hook in hooks:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--row-offset", type=int, default=0)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--mode", choices=("greedy", "fixed"), default="greedy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    export(args.checkpoint, args.prompts, args.output, row_offset=args.row_offset,
           requests=args.requests, prompt_len=args.prompt_len,
           new_tokens=args.new_tokens, mode=args.mode, device=args.device, bf16=args.bf16)


if __name__ == "__main__":
    main()
