"""Capture authentic Mixtral gate inputs and top-k IDs in a pretrained layer prefix."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


def moe_name(layer):
    return "block_sparse_moe" if hasattr(layer, "block_sparse_moe") else "mlp"


def load_prefix(snapshot, depth, device):
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    if config.model_type != "mixtral" or not 1 <= depth <= config.num_hidden_layers:
        raise ValueError("Expected a Mixtral checkpoint and a valid prefix depth")
    config.num_hidden_layers = depth
    config._attn_implementation = "sdpa"
    index = snapshot / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    dtype = torch.float16

    def tensor(name):
        with safe_open(snapshot / weight_map[name], framework="pt", device="cpu") as file:
            return file.get_tensor(name)

    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(config)
    params = dict(model.named_parameters())
    for name in params:
        if ".experts." not in name:
            original = name.replace(".mlp.", ".block_sparse_moe.")
            set_module_tensor_to_device(model, name, device, value=tensor(f"model.{original}"), dtype=dtype)
    for index, layer in enumerate(model.layers):
        module = moe_name(layer)
        parent = f"layers.{index}.{module}.experts"
        bank = getattr(layer, module).experts
        gate_up = torch.empty(bank.gate_up_proj.shape, device=device, dtype=dtype)
        down = torch.empty(bank.down_proj.shape, device=device, dtype=dtype)
        for expert in range(config.num_local_experts):
            prefix = f"model.layers.{index}.block_sparse_moe.experts.{expert}"
            gate, up = gate_up[expert].chunk(2)
            gate.copy_(tensor(f"{prefix}.w1.weight"))
            up.copy_(tensor(f"{prefix}.w3.weight"))
            down[expert].copy_(tensor(f"{prefix}.w2.weight"))
        set_module_tensor_to_device(model, f"{parent}.gate_up_proj", device, value=gate_up, dtype=dtype)
        set_module_tensor_to_device(model, f"{parent}.down_proj", device, value=down, dtype=dtype)
    if any(parameter.dtype != dtype for parameter in model.parameters()):
        raise RuntimeError("Mixtral prefix contains a parameter with unexpected precision")
    return model.to(device).eval()


def collect_gate(gate_inputs, gate_outputs, *, index, mask, activations, routes):
    routes[index].append(gate_outputs[2][mask].cpu())
    if index in activations:
        activations[index].append(gate_inputs[0][mask].cpu())


@torch.inference_mode()
def capture(args):
    source = args.prompts.read_bytes()
    prompts = json.loads(source)
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p for p in prompts):
        raise ValueError("Prompts must be a nonempty JSON list of strings")
    device = torch.device(args.device)
    model = load_prefix(args.snapshot, args.depth, device)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                       truncation=True, max_length=args.max_tokens).to(device)
    valid = inputs.attention_mask.bool()
    mask = None
    routes = {layer: [] for layer in range(args.depth)}
    activations = {layer: [] for layer in args.capture_layers}
    with ExitStack() as handles:
        for index, layer in enumerate(model.layers):
            def hook(_module, x, result, *, layer_index=index):
                if mask is not None:
                    collect_gate(x, result, index=layer_index, mask=mask,
                                 activations=activations, routes=routes)

            handles.callback(getattr(layer, moe_name(layer)).gate.register_forward_hook(hook).remove)
        if args.mode == "prefill":
            sizes = valid.sum(dim=1).cpu().tolist()
            mask = valid.flatten()
            model(**inputs, use_cache=False)
        else:
            sizes = []
            single = torch.ones(1, dtype=torch.bool, device=device)
            for row, row_mask in zip(inputs.input_ids, valid):
                tokens = row[row_mask].unsqueeze(0)
                if tokens.size(1) <= args.warm_tokens:
                    raise ValueError("Each incremental prompt must exceed the KV prefill length")
                mask = None
                past = model(input_ids=tokens[:, :args.warm_tokens], use_cache=True).past_key_values
                mask = single
                for offset in range(args.warm_tokens, tokens.size(1)):
                    past = model(input_ids=tokens[:, offset:offset + 1], use_cache=True,
                                 past_key_values=past).past_key_values
                sizes.append(tokens.size(1) - args.warm_tokens)
    if any(not chunks for chunks in (*routes.values(), *activations.values())):
        raise RuntimeError("Incomplete capture")
    routes = {layer: torch.cat(chunks) for layer, chunks in routes.items()}
    activations = {layer: torch.cat(chunks) for layer, chunks in activations.items()}
    if any(rows.shape[0] != sum(sizes) for rows in routes.values()):
        raise RuntimeError("Gate rows differ from nonpadding token count")
    result = dict(
        schema="micro-mixtral-prefix-v1", snapshot=str(args.snapshot.resolve()),
        checkpoint_index_sha256=hashlib.sha256((args.snapshot / "model.safetensors.index.json").read_bytes()).hexdigest(),
        prompts_sha256=hashlib.sha256(source).hexdigest(), depth=args.depth,
        dtype="float16", device=str(device), mode=args.mode,
        warm_tokens=args.warm_tokens if args.mode == "incremental" else 0,
        num_experts=model.config.num_local_experts, prompt_lengths=sizes,
        routes=routes, activations=activations,
    )
    with args.output.open("xb") as stream:
        torch.save(result, stream)
    print(f"{len(prompts)} input sequences, {sum(sizes)} unpadded tokens, {len(routes)} layers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON list of text prompts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--capture-layers", nargs="*", type=int, default=[0])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--mode", choices=("prefill", "incremental"), default="prefill")
    parser.add_argument("--warm-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.max_tokens < 1 or not all(0 <= layer < args.depth for layer in args.capture_layers):
        parser.error("Layers must be inside the prefix and max tokens must be positive")
    if args.mode == "incremental" and not 0 < args.warm_tokens < args.max_tokens:
        parser.error("KV prefill must be shorter than the configured prompt limit")
    capture(args)


if __name__ == "__main__":
    main()
