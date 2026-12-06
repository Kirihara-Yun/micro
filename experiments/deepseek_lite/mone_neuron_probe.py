"""Measure within-expert neuron demand on the local DeepSeek-V2-Lite checkpoint.

Profile: for real routed expert inputs, rank |SiLU(W_gate x)|, record retained
gate mass and exact expert-output error at each neuron ratio. Ablate: patch
every routed expert with that top-k mask and measure teacher-forced token NLL.
This does not claim that dynamic top-k already reduces H2D bytes or latency.
"""

import argparse
import json
import math
import types
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F


DEFAULT_MODEL = "/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite"
RATIOS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
TOPICS = (
    "Explain how a red-black tree maintains balance after insertion.",
    "Write a short poem about winter rain and a railway station.",
    "What are the main causes of inflation in a small open economy?",
    "In Python, how can I parse a CSV file with quoted commas?",
    "Describe the role of mitochondria in cellular respiration.",
    "Plan a three-day visit to Kyoto focused on temples and food.",
    "Prove that the square root of two is irrational.",
    "Translate into French: the meeting starts tomorrow morning.",
    "Compare a lunar eclipse with a solar eclipse for a student.",
    "Explain the difference between TCP congestion control and flow control.",
    "Suggest a vegetarian dinner using mushrooms, beans and rice.",
    "Summarize the causes of the fall of the Roman Republic.",
    "What does a p-value mean in a randomized clinical trial?",
    "Design a small SQL schema for a public library catalog.",
    "Describe how a violin produces different pitches.",
    "Explain why a compiler might inline a short function.",
)


def topk_mask(gate, ratio):
    width = gate.shape[-1]
    k = max(1, min(width, math.ceil(width * ratio)))
    if k == width:
        return torch.ones_like(gate, dtype=torch.bool)
    indices = gate.abs().topk(k, dim=-1, sorted=False).indices
    return torch.zeros_like(gate, dtype=torch.bool).scatter_(-1, indices, True)


def masked_expert(expert, hidden, ratio, random_control=False):
    gate = expert.act_fn(expert.gate_proj(hidden))
    up = expert.up_proj(hidden)
    product = gate * up
    mask = topk_mask(torch.rand_like(gate) if random_control else gate, ratio)
    output = expert.down_proj(product * mask)
    return output


def routed_experts(model, layers=None):
    wanted = None if layers is None else set(layers)
    for layer_id, layer in enumerate(model.model.layers):
        if wanted is not None and layer_id not in wanted:
            continue
        if not hasattr(layer.mlp, "experts"):
            continue
        for expert_id, expert in enumerate(layer.mlp.experts):
            if expert is not None:
                yield layer_id, expert_id, expert


class ExpertPatch:
    def __init__(self, model, ratio=None, profile_layers=(), rows_per_layer=128,
                 random_control=False):
        self.model = model
        self.ratio = ratio
        self.profile_layers = set(profile_layers)
        self.rows_per_layer = rows_per_layer
        self.random_control = random_control
        self.original = []
        self.rows_seen = defaultdict(int)
        self.records = []
        self.calls = 0

    def __enter__(self):
        for layer_id, expert_id, expert in routed_experts(self.model):
            original = expert.forward
            self.original.append((expert, original))
            do_profile = layer_id in self.profile_layers

            def patched(this, hidden, _original=original,
                        _layer=layer_id, _expert=expert_id,
                        _profile=do_profile):
                self.calls += 1
                if _profile and self.rows_seen[_layer] < self.rows_per_layer:
                    self._profile_rows(this, hidden, _original, _layer, _expert)
                if self.ratio is None or self.ratio == 1.0:
                    return _original(hidden)
                return masked_expert(this, hidden, self.ratio,
                                     random_control=self.random_control)

            expert.forward = types.MethodType(patched, expert)
        if not self.original:
            raise RuntimeError("No routed experts found in model.model.layers")
        return self

    def __exit__(self, *_):
        for expert, original in self.original:
            expert.forward = original
        self.original.clear()

    @torch.no_grad()
    def _profile_rows(self, expert, hidden, original, layer_id, expert_id):
        if hidden.numel() == 0:
            return
        flat = hidden.reshape(-1, hidden.shape[-1])
        take = min(len(flat), self.rows_per_layer - self.rows_seen[layer_id])
        flat = flat[:take]
        gate = expert.act_fn(expert.gate_proj(flat))
        product = gate * expert.up_proj(flat)
        reference = original(flat).float()
        for ratio in RATIOS:
            mask = topk_mask(gate, ratio)
            kept_gate = (gate.abs() * mask).sum(-1)
            all_gate = gate.abs().sum(-1).clamp_min(1e-12)
            approx = expert.down_proj(product * mask).float()
            rel_l2 = (approx - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-12)
            cosine = F.cosine_similarity(approx, reference, dim=-1)
            values = torch.stack((kept_gate / all_gate, rel_l2, cosine), dim=-1).cpu().tolist()
            self.records.extend({"layer": layer_id, "expert": expert_id,
                                 "ratio": ratio, "gate_mass": v[0],
                                 "output_rel_l2": v[1], "output_cosine": v[2]}
                                for v in values)
        self.rows_seen[layer_id] += take


def summarize_profile(records):
    import statistics
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["layer"], row["ratio"])].append(row)
    output = []
    for (layer, ratio), rows in sorted(grouped.items()):
        output.append({"layer": layer, "ratio": ratio, "samples": len(rows),
                       "unique_experts": len({r["expert"] for r in rows}),
                       **{key + "_median": statistics.median(r[key] for r in rows)
                          for key in ("gate_mass", "output_rel_l2", "output_cosine")}})
    return output


def load_texts(path, count):
    if path:
        texts = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    else:
        texts = [(topic + " Give a careful answer with a concrete example. " * 12)
                 for topic in TOPICS[:count]]
    if len(texts) < count:
        raise ValueError(f"Need {count} nonempty texts; found {len(texts)}")
    return texts[:count]


@torch.inference_mode()
def nll_for_texts(model, tokenizer, texts, max_length):
    total_loss = 0.0
    total_tokens = 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=max_length).input_ids.to(model.device)
        if ids.shape[1] < 2:
            continue
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
        targets = ids[:, 1:]
        total_loss += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                      targets.reshape(-1), reduction="sum").item()
        total_tokens += targets.numel()
    if total_tokens == 0:
        raise RuntimeError("No next-token targets")
    return {"tokens": total_tokens, "nll": total_loss / total_tokens}


def save_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(path)


def self_test():
    class Expert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(7, 11, bias=False)
            self.up_proj = torch.nn.Linear(7, 11, bias=False)
            self.down_proj = torch.nn.Linear(11, 7, bias=False)
            self.act_fn = F.silu

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    torch.manual_seed(7)
    expert = Expert()
    x = torch.randn(5, 7)
    assert torch.allclose(masked_expert(expert, x, 1.0), expert(x), atol=1e-7)
    gate = expert.act_fn(expert.gate_proj(x))
    for ratio in RATIOS:
        mask = topk_mask(gate, ratio)
        assert (mask.sum(dim=-1) == math.ceil(11 * ratio)).all()
    class Layer:
        def __init__(self, ex):
            self.mlp = types.SimpleNamespace(experts=[ex])
    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[Layer(expert)]))
    with ExpertPatch(model, ratio=0.3, profile_layers=(0,), rows_per_layer=3) as patch:
        changed = expert(x)
        assert patch.rows_seen[0] == 3
        assert len(patch.records) == len(RATIOS) * 3
        assert patch.calls == 1
        assert not torch.allclose(changed, masked_expert(expert, x, 1.0))
    assert torch.allclose(expert(x), masked_expert(expert, x, 1.0), atol=1e-7)
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--texts", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--profile-layers", type=int, nargs="*", default=[1, 13, 26])
    parser.add_argument("--rows-per-layer", type=int, default=128)
    parser.add_argument("--ablate-ratios", type=float, nargs="*", default=[1.0, 0.7, 0.5, 0.3, 0.2])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.output:
        parser.error("--output is required unless --self-test is used")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).eval().cuda()
    texts = load_texts(args.text_file, args.texts)
    with ExpertPatch(model, profile_layers=args.profile_layers,
                     rows_per_layer=args.rows_per_layer) as patch:
        nll = nll_for_texts(model, tokenizer, texts, args.max_length)
        profile = summarize_profile(patch.records)
        if not patch.calls or not profile:
            raise RuntimeError("Routed expert hooks did not execute; inspect model forward path")
    result = {"model": str(args.model), "text_source": str(args.text_file or "built-in prompt bank"),
              "texts": len(texts), "max_length": args.max_length,
              "profile_layers": args.profile_layers, "rows_per_layer": args.rows_per_layer,
              "full_model_nll": nll, "profile": profile, "ablation": []}
    save_json(args.output, result)
    ablation = []
    for ratio in args.ablate_ratios:
        if not 0 < ratio <= 1:
            raise ValueError(f"Invalid retention ratio {ratio}")
        with ExpertPatch(model, ratio=ratio) as ablation_patch:
            result = nll_for_texts(model, tokenizer, texts, args.max_length)
        if not ablation_patch.calls:
            raise RuntimeError("Ablation did not run routed experts")
        ablation.append({"ratio": ratio, **result})
        print(json.dumps(ablation[-1]), flush=True)
        if ratio == 1.0 and abs(result["nll"] - nll["nll"]) > 1e-4:
            raise RuntimeError("Full-model NLL changed when profile hooks were removed")
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        saved["ablation"] = ablation
        save_json(args.output, saved)
    torch.manual_seed(20261206)
    with ExpertPatch(model, ratio=0.3, random_control=True) as random_patch:
        random_result = nll_for_texts(model, tokenizer, texts, args.max_length)
        if not random_patch.calls:
            raise RuntimeError("Random control did not run routed experts")
    result = json.loads(args.output.read_text(encoding="utf-8"))
    result["random_30pct_control"] = random_result
    save_json(args.output, result)
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
