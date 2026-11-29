"""Export a trained micro two-stage checkpoint for SGLang's model loader."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export(checkpoint: Path, output: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if settings["kind"] not in ("two", "two_no_swap"):
        raise ValueError("This SGLang adapter currently supports only two-stage checkpoints")
    cfg = settings["config"]
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "gpt2",
        "architectures": ["MicroComposedForCausalLM"],
        "vocab_size": cfg["vocab_size"],
        "n_embd": cfg["d_model"],
        "n_layer": cfg["n_layers"],
        "n_head": cfg["n_heads"],
        "n_positions": cfg["context"],
        "n_ctx": cfg["context"],
        "n_groups": cfg["n_groups"],
        "group_dim": cfg["group_dim"],
        "n_candidates": cfg["n_candidates"],
        "router_temp": cfg["router_temp"],
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    weights = {}
    for name, tensor in state["model"].items():
        if name == "lm_head.weight":
            continue
        weights[name] = tensor.detach().contiguous()
    save_file(weights, output / "model.safetensors")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config, weights = export(args.checkpoint, args.output)
    print(f"Exported {len(weights)} tensors to {args.output}; architecture={config['architectures'][0]}")


if __name__ == "__main__":
    main()
