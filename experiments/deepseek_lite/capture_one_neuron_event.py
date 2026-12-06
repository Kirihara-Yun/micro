"""Capture one real routed expert event for a readable parameter-use figure."""

import argparse
import json
import math
from pathlib import Path

import torch


def decile_mass(gate):
    values = gate.detach().abs().float().flatten().sort(descending=True).values
    width = values.numel()
    mass = values.sum().clamp_min(1e-12)
    boundaries = [math.floor(width * i / 10) for i in range(11)]
    portions = [float(values[boundaries[i]:boundaries[i+1]].sum() / mass)
                for i in range(10)]
    return portions


def self_test():
    values = torch.arange(1, 11, dtype=torch.float32)
    portions = decile_mass(values)
    assert len(portions) == 10
    assert abs(sum(portions)-1) < 1e-6
    assert abs(portions[0]-10/55) < 1e-6
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--text-file", type=Path, required=False)
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.output or not args.text_file:
        parser.error("--output and --text-file are required")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).eval().cuda()
    experts = model.model.layers[args.layer].mlp.experts
    captured = {}
    hooks = []
    for expert_id, expert in enumerate(experts):
        if expert is None:
            continue

        def hook(module, inputs, _expert_id=expert_id):
            if captured or not inputs[0].numel():
                return
            hidden = inputs[0].reshape(-1, inputs[0].shape[-1])[:1]
            gate = module.act_fn(module.gate_proj(hidden))
            portions = decile_mass(gate)
            captured.update({"layer": args.layer, "expert": _expert_id,
                             "neurons": gate.numel(), "decile_gate_mass": portions,
                             "top_30_gate_mass": sum(portions[:3]),
                             "top_50_gate_mass": sum(portions[:5])})

        hooks.append(expert.register_forward_pre_hook(hook))
    text = next(line.strip() for line in args.text_file.open(encoding="utf-8") if line.strip())
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).input_ids.cuda()
    with torch.inference_mode():
        model(input_ids=ids, use_cache=False)
    for hook in hooks:
        hook.remove()
    if not captured:
        raise RuntimeError("No routed expert event captured")
    captured["input_tokens"] = int(ids.shape[1])
    captured["model"] = args.model
    captured["text_source"] = str(args.text_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(captured, indent=2), encoding="utf-8")
    print(json.dumps(captured))


if __name__ == "__main__":
    main()
