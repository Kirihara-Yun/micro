"""Run actual DeepSeek-V2-Lite generation with a bounded GPU expert cache.

The HF model is an intentionally simple correctness and end-to-end prototype.
Expert parameters have pinned CPU masters; selected experts are copied to GPU
before their native MLP runs. Resident, LRU and frequency share the same decode.
"""

import argparse
import hashlib
import json
import statistics
import time
import types
from collections import Counter, OrderedDict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from three_day_workload import prompts


class ExpertCache:
    def __init__(self, model, capacity_gib, policy, pin=True):
        self.policy = policy
        self.capacity_bytes = int(capacity_gib * 2**30)
        self.entries = {}
        self.resident = OrderedDict()
        self.counts = Counter()
        self.touch = {}
        self.tick = 0
        self.used_bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.h2d_bytes = 0
        self.pinned = pin
        self._install(model)

    def _install(self, model):
        for layer_id, layer in enumerate(model.model.layers):
            moe = layer.mlp
            if not hasattr(moe, "experts"):
                continue
            for expert_id, expert in enumerate(moe.experts):
                if expert is None:
                    continue
                params = tuple(expert.parameters())
                masters = tuple(p.data.detach().cpu().pin_memory()
                                if self.pinned else p.data.detach().cpu().clone()
                                for p in params)
                size = sum(t.numel() * t.element_size() for t in masters)
                for param, master in zip(params, masters):
                    param.data = master
                self.entries[(layer_id, expert_id)] = (params, masters, size)
            original = moe.moe_infer

            def cached_infer(this, x, topk_ids, topk_weight,
                             _layer=layer_id, _original=original):
                selected = topk_ids.detach().flatten().unique().cpu().tolist()
                self.ensure((_layer, int(expert)) for expert in selected)
                return _original(x, topk_ids, topk_weight)

            moe.moe_infer = types.MethodType(cached_infer, moe)
        if not self.entries:
            raise RuntimeError("No routed experts found")
        largest = max(entry[2] for entry in self.entries.values())
        if largest > self.capacity_bytes:
            raise ValueError("Cache cannot hold a single expert")
        torch.cuda.empty_cache()

    def ensure(self, keys):
        keys = list(dict.fromkeys(keys))
        needed = set(keys)
        required = sum(self.entries[key][2] for key in needed)
        if required > self.capacity_bytes:
            raise ValueError("Current MoE layer needs more than the cache budget")
        for key in keys:
            self.counts[key] += 1
            self.tick += 1
            self.touch[key] = self.tick
            if key in self.resident:
                self.hits += 1
                self.resident.move_to_end(key)
                continue
            self.misses += 1
            params, masters, size = self.entries[key]
            while self.used_bytes + size > self.capacity_bytes:
                candidates = (old for old in self.resident if old not in needed)
                if self.policy == "lru":
                    victim = next(candidates, None)
                else:
                    victim = min(candidates,
                                 key=lambda old: (self.counts[old], self.touch[old]),
                                 default=None)
                if victim is None:
                    raise RuntimeError("No evictable expert while filling current layer")
                self._evict(victim)
            for param, master in zip(params, masters):
                param.data = master.to("cuda", non_blocking=self.pinned)
            self.resident[key] = None
            self.used_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
            self.h2d_bytes += size

    def _evict(self, key):
        params, masters, size = self.entries[key]
        for param, master in zip(params, masters):
            param.data = master
        del self.resident[key]
        self.used_bytes -= size
        self.evictions += 1

    def counters(self):
        return {"hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "h2d_bytes": self.h2d_bytes}


def generate(model, tokenizer, texts, new_tokens):
    encoded = tokenizer(texts, return_tensors="pt", padding=True)
    input_ids = encoded.input_ids.cuda()
    mask = encoded.attention_mask.cuda()
    outputs = []
    times = []
    past = None
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(new_tokens):
            result = model(input_ids=input_ids, attention_mask=mask,
                           past_key_values=past, use_cache=True, return_dict=True)
            next_ids = result.logits[:, -1].argmax(dim=-1, keepdim=True)
            past = result.past_key_values
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            outputs.append(next_ids.cpu())
            input_ids = next_ids
            mask = torch.cat((mask, torch.ones_like(next_ids)), dim=1)
    ids = torch.cat(outputs, dim=1).tolist()
    return {"output_ids": ids, "ttft_ms": times[0],
            "tpot_ms": (times[-1] - times[0]) / (new_tokens - 1),
            "throughput_tok_s": len(texts) * new_tokens / (times[-1] / 1000),
            "wall_ms": times[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--policy", choices=["resident", "lru", "frequency"], required=True)
    parser.add_argument("--budget-gib", type=float, default=24)
    parser.add_argument("--kind", choices=["diverse", "correlated"], default="diverse")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", choices=["short", "long"], default="short")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).eval().cuda()
    cache = None if args.policy == "resident" else ExpertCache(
        model, args.budget_gib, args.policy)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    texts = prompts(args.kind, args.batch, args.length, 20261203)
    rows = []
    for round_id in range(args.rounds):
        before = cache.counters() if cache is not None else None
        result = generate(model, tokenizer, texts, args.tokens)
        ids = result.pop("output_ids")
        result.update({"round": round_id,
                       "output_hash": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                       "output_ids": ids})
        if cache is not None:
            after = cache.counters()
            result["cache_delta"] = {k: after[k] - before[k] for k in after}
            result["cache_resident_gib"] = cache.used_bytes / 2**30
            result["cache_peak_gib"] = cache.peak_bytes / 2**30
        result["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        rows.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "output_ids"}), flush=True)
    measured = rows[1:] if len(rows) > 1 else rows
    summary = {key: statistics.median(row[key] for row in measured)
               for key in ("ttft_ms", "tpot_ms", "throughput_tok_s", "wall_ms")}
    summary["matching_output_hashes"] = len({row["output_hash"] for row in rows}) == 1
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump({"config": vars(args), "summary": summary, "rounds": rows}, file, indent=2)


if __name__ == "__main__":
    main()
