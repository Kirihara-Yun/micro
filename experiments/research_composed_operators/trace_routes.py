"""Collect exact A/B router choices from a trained two-stage checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig
from model_v2 import CausalTransformer


def trace(checkpoint, data_path, output, *, rows, length, batch_size, device, bf16,
          sampling="first", seed=20261129):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if settings["kind"] not in ("two", "two_no_swap"):
        raise ValueError("A/B route tracing requires a two-stage checkpoint")
    cfg = ModelConfig(**settings["config"])
    data = np.load(data_path, mmap_mode="r")
    if data.ndim != 2 or rows < 1 or rows > len(data) or length < 1 or length > min(data.shape[1], cfg.context):
        raise ValueError("Requested rows or length exceed the dataset or checkpoint context")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if cfg.n_candidates > np.iinfo(np.uint16).max:
        raise ValueError("uint16 trace cannot represent this many candidates")

    model = CausalTransformer(cfg, settings["kind"])
    model.load_state_dict(state["model"])
    model.to(device=device, dtype=torch.bfloat16 if bf16 else torch.float32).eval()
    if sampling == "first":
        row_ids = np.arange(rows)
    elif sampling == "random":
        row_ids = np.random.default_rng(seed).choice(len(data), size=rows, replace=False)
    else:
        raise ValueError("sampling must be first or random")
    tokens = np.asarray(data[row_ids, :length], dtype=np.int64)
    choices = np.empty((cfg.n_layers, 2, rows, length, cfg.n_groups), dtype=np.uint16)
    scores = np.empty_like(choices, dtype=np.float16)
    current = [0, 0]
    hooks = []

    def capture(layer, stage):
        def hook(_module, _inputs, output_logits):
            first, last = current
            logits = output_logits.detach().float().reshape(last - first, length, cfg.n_groups, cfg.n_candidates)
            ids = logits.argmax(dim=-1)
            probabilities = torch.softmax(logits / cfg.router_temp, dim=-1)
            confidence = probabilities.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            choices[layer, stage, first:last] = ids.cpu().numpy().astype(np.uint16)
            scores[layer, stage, first:last] = confidence.cpu().numpy().astype(np.float16)
        return hook

    for layer_id, layer in enumerate(model.layers):
        hooks.append(layer.ffn.router1.register_forward_hook(capture(layer_id, 0)))
        hooks.append(layer.ffn.router2.register_forward_hook(capture(layer_id, 1)))
    try:
        with torch.inference_mode():
            for first in range(0, rows, batch_size):
                last = min(first + batch_size, rows)
                current[:] = [first, last]
                ids = torch.from_numpy(tokens[first:last].copy()).to(device)
                model(ids)
    finally:
        for hook in hooks:
            hook.remove()

    metadata = {
        "checkpoint": str(checkpoint), "step": state.get("step"),
        "kind": settings["kind"], "data": str(data_path),
        "token_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
        "rows": rows, "batch_size": batch_size,
        "sequence_length": length, "n_layers": cfg.n_layers,
        "n_groups": cfg.n_groups, "n_candidates": cfg.n_candidates,
        "dtype": "bfloat16" if bf16 else "float32",
        "trace_order": ["layer", "stage", "row", "position", "group"],
        "sampling": sampling,
        "seed": seed if sampling == "random" else None,
        "row_ids": row_ids.tolist(),
        "forward_mode": "teacher-forced full causal forward",
        "access_order": "prefill_batch_stage_major",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, choices=choices, scores=scores, tokens=tokens,
                        metadata=np.array(json.dumps(metadata)))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--sampling", choices=("first", "random"), default="first")
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    print(json.dumps(trace(args.checkpoint, args.data, args.output, rows=args.rows,
                           length=args.length, batch_size=args.batch_size,
                           device=args.device, bf16=args.bf16,
                           sampling=args.sampling, seed=args.seed)), flush=True)


if __name__ == "__main__":
    main()
