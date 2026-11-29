"""Trace A/B choices during KV-cache decode with fixed or greedy continuations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig
from model_v2 import CausalTransformer, KVCache


def trace_decode(checkpoint, data_path, output, *, rows, prompt_len, new_tokens,
                 batch_size, mode, device, bf16, seed, sampling="random"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if settings["kind"] not in ("two", "two_no_swap"):
        raise ValueError("A/B route tracing requires a two-stage checkpoint")
    cfg = ModelConfig(**settings["config"])
    data = np.load(data_path, mmap_mode="r")
    total_length = prompt_len + new_tokens - 1
    if (data.ndim != 2 or rows < 1 or rows > len(data) or prompt_len < 1
            or new_tokens < 2 or batch_size < 1
            or total_length > min(data.shape[1], cfg.context)):
        raise ValueError("Requested rows or decode length exceed the dataset or context")
    if mode not in ("fixed", "greedy"):
        raise ValueError("mode must be fixed or greedy")
    if cfg.n_candidates > np.iinfo(np.uint16).max:
        raise ValueError("uint16 trace cannot represent this many candidates")

    if sampling == "first":
        row_ids = np.arange(rows)
    elif sampling == "random":
        row_ids = np.random.default_rng(seed).choice(len(data), size=rows, replace=False)
    else:
        raise ValueError("sampling must be first or random")
    input_stream = np.asarray(data[row_ids, :total_length], dtype=np.int64)
    model = CausalTransformer(cfg, settings["kind"])
    model.load_state_dict(state["model"])
    model.to(device=device, dtype=torch.bfloat16 if bf16 else torch.float32).eval()
    choices = np.empty((cfg.n_layers, 2, rows, new_tokens, cfg.n_groups), dtype=np.uint16)
    scores = np.empty_like(choices, dtype=np.float16)
    predicted = np.empty((rows, new_tokens), dtype=np.int64)
    current = [0, 0, 0]
    hooks = []

    def capture(layer, stage):
        def hook(_module, _inputs, output_logits):
            first, last, step = current
            logits = output_logits.detach().float().reshape(
                last - first, -1, cfg.n_groups, cfg.n_candidates
            )[:, -1]
            ids = logits.argmax(dim=-1)
            probability = torch.softmax(logits / cfg.router_temp, dim=-1)
            confidence = probability.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            choices[layer, stage, first:last, step] = ids.cpu().numpy().astype(np.uint16)
            scores[layer, stage, first:last, step] = confidence.cpu().numpy().astype(np.float16)
        return hook

    for layer_id, layer in enumerate(model.layers):
        hooks.append(layer.ffn.router1.register_forward_hook(capture(layer_id, 0)))
        hooks.append(layer.ffn.router2.register_forward_hook(capture(layer_id, 1)))
    try:
        with torch.inference_mode():
            for first in range(0, rows, batch_size):
                last = min(first + batch_size, rows)
                current[:2] = [first, last]
                prompt = torch.from_numpy(input_stream[first:last, :prompt_len].copy()).to(device)
                cache = KVCache(total_length)
                current[2] = 0
                logits = model(prompt, cache)
                token = logits[:, -1:].argmax(dim=-1)
                predicted[first:last, 0] = token[:, 0].cpu().numpy()
                for step in range(1, new_tokens):
                    current[2] = step
                    if mode == "fixed":
                        token = torch.from_numpy(
                            input_stream[first:last, prompt_len + step - 1:prompt_len + step].copy()
                        ).to(device)
                    logits = model(token, cache)
                    token = logits[:, -1:].argmax(dim=-1)
                    predicted[first:last, step] = token[:, 0].cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()

    fed_stream = (input_stream if mode == "fixed" else
                  np.concatenate((input_stream[:, :prompt_len], predicted[:, :-1]), axis=1))
    metadata = {
        "checkpoint": str(checkpoint), "step": state.get("step"),
        "kind": settings["kind"], "data": str(data_path),
        "source_window_sha256": hashlib.sha256(input_stream.tobytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(input_stream[:, :prompt_len].tobytes()).hexdigest(),
        "fed_token_sha256": hashlib.sha256(fed_stream.tobytes()).hexdigest(),
        "rows": rows, "batch_size": batch_size,
        "prompt_length": prompt_len, "sequence_length": new_tokens,
        "n_layers": cfg.n_layers, "n_groups": cfg.n_groups,
        "n_candidates": cfg.n_candidates, "dtype": "bfloat16" if bf16 else "float32",
        "row_ids": row_ids.tolist(), "seed": seed,
        "sampling": sampling,
        "forward_mode": "greedy KV decode" if mode == "greedy" else "fixed-token KV decode",
        "access_order": "decode_batch_stage_major",
        "trace_order": ["layer", "stage", "row", "generation_step", "group"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, choices=choices, scores=scores,
                        input_stream=input_stream, fed_stream=fed_stream,
                        predicted=predicted,
                        metadata=np.array(json.dumps(metadata)))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mode", choices=("fixed", "greedy"), default="greedy")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--sampling", choices=("first", "random"), default="random")
    args = parser.parse_args()
    print(json.dumps(trace_decode(
        args.checkpoint, args.data, args.output, rows=args.rows,
        prompt_len=args.prompt_len, new_tokens=args.new_tokens,
        batch_size=args.batch_size, mode=args.mode, device=args.device,
        bf16=args.bf16, seed=args.seed, sampling=args.sampling,
    )), flush=True)


if __name__ == "__main__":
    main()
