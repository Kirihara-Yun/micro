"""Export a trained micro two-stage checkpoint for SGLang's model loader."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export(checkpoint: Path, output: Path, expert_alignment: int = 1):
    if expert_alignment < 1:
        raise ValueError("Expert alignment must be positive")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if settings["kind"] not in ("two", "two_no_swap", "two_vertical_carry", "moe"):
        raise ValueError("Expected a two-stage or one-expert-per-token MoE checkpoint")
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
    native = settings["kind"] == "moe"
    if settings["kind"] == "two_vertical_carry":
        config["micro_kind"] = "two_vertical_carry"
    if native:
        intermediate = cfg["moe_intermediate"]
        padding = (-intermediate) % expert_alignment
        config.update(micro_kind="moe", n_routed_experts=cfg["n_experts"],
                      num_local_experts=cfg["n_experts"], num_experts_per_tok=1,
                      moe_intermediate_size=intermediate + padding,
                      micro_original_moe_intermediate=intermediate,
                      moe_gate_scale=cfg.get("moe_gate_scale", 1.0))
    for name, tensor in state["model"].items():
        if name == "lm_head.weight":
            continue
        if native and name.rsplit(".", 1)[0].endswith(".ffn"):
            _, layer, _, projection = name.split(".")
            if projection in ("gate", "up", "down"):
                for expert, matrix in enumerate(tensor):
                    key = f"model.layers.{layer}.mlp.experts.{expert}.{projection}_proj.weight"
                    weight = matrix.T.detach().to(torch.bfloat16)
                    if padding:
                        pad = (0, padding) if projection == "down" else (0, 0, 0, padding)
                        weight = torch.nn.functional.pad(weight, pad)
                    weights[key] = weight.contiguous()
                continue
        weights[name] = tensor.detach().contiguous()
    save_file(weights, output / "model.safetensors")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expert-alignment", type=int, default=1,
                        help="Pad native MoE intermediate dimensions with zeros for the KT kernel")
    args = parser.parse_args()
    config, weights = export(args.checkpoint, args.output, args.expert_alignment)
    print(f"Exported {len(weights)} tensors to {args.output}; architecture={config['architectures'][0]}")


if __name__ == "__main__":
    main()
