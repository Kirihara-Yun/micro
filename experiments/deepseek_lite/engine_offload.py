"""Opt-in DeepSeek-V2-Lite expert offload for the SGLang inference engine.

This replaces only routed expert computation. SGLang retains request scheduling,
attention, KV cache, sampling, and its HTTP API. The same PyTorch expert kernel
is used for LRU and LFU, so their comparison isolates cache admission/eviction.
"""

import atexit
import json
import os
import time
import types
from collections import Counter, OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F


class EngineExpertCache:
    def __init__(self, model, policy, capacity_gib, report_path):
        self.policy = policy
        self.capacity = int(capacity_gib * 2**30)
        self.report_path = Path(report_path)
        self.masters = {}
        self.resident = OrderedDict()
        self.counts = Counter()
        self.tick = 0
        self.used = 0
        self.peak = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.h2d_bytes = 0
        self.h2d_ms = 0.0
        self.calls = 0
        self.modules = []
        self.parity_probe = None
        probe = None
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        for moe in model.modules():
            if not isinstance(moe, DeepseekV2MoE):
                continue
            expert = moe.experts
            if not hasattr(expert, "w13_weight") or not hasattr(expert, "w2_weight"):
                raise RuntimeError("Only BF16/FP16 unquantized FusedMoE is supported")
            if expert.use_triton_kernels or expert.num_fused_shared_experts:
                raise RuntimeError("Use --moe-runner-backend triton and --disable-shared-experts-fusion")
            w13, w2 = expert.w13_weight, expert.w2_weight
            if w13.ndim != 3 or w2.ndim != 3 or w13.shape[0] != 64:
                raise RuntimeError(f"Unexpected DeepSeek routed weight shapes: {w13.shape}, {w2.shape}")
            if w13.shape[1] != 2 * w2.shape[2]:
                raise RuntimeError("Expected gate/up concatenation in w13")
            if probe is None and os.environ.get("MICRO_OFFLOAD_PARITY_PROBE") == "1":
                with torch.inference_mode():
                    x = torch.randn(8, expert.hidden_size, device="cuda", dtype=w13.dtype) * 0.1
                    routed = moe.topk(x, moe.gate(x))
                    expected = expert(x.clone(), routed).detach().float().clone()
                probe = (expert, x, routed, expected)
            layer = int(moe.layer_id)
            master13 = w13.data.detach().cpu().pin_memory()
            master2 = w2.data.detach().cpu().pin_memory()
            w13.data = master13
            w2.data = master2
            for expert_id in range(64):
                self.masters[(layer, expert_id)] = (master13[expert_id], master2[expert_id])
            expert.forward = types.MethodType(self._forward, expert)
            self.modules.append(layer)
        if len(self.modules) != 26:
            raise RuntimeError(f"Expected 26 routed layers, found {len(self.modules)}")
        self.expert_bytes = sum(x.numel() * x.element_size() for x in next(iter(self.masters.values())))
        if self.capacity < 64 * self.expert_bytes:
            raise RuntimeError("Cache budget must hold one full routed layer")
        if probe is not None:
            expert, x, routed, expected = probe
            with torch.inference_mode():
                actual = expert(x.clone(), routed).detach().float()
                diff = (actual - expected).abs()
                self.parity_probe = {
                    "max_abs": float(diff.max().item()),
                    "mean_abs": float(diff.mean().item()),
                    "ref_abs_mean": float(expected.abs().mean().item()),
                    "max_rel_to_ref_mean": float(diff.max().item() / (expected.abs().mean().item() + 1e-12)),
                }
            self.resident.clear()
            self.counts.clear()
            self.used = self.peak = self.hits = self.misses = 0
            self.evictions = self.h2d_bytes = self.calls = 0
            self.h2d_ms = 0.0
        torch.cuda.empty_cache()
        self.write_report()
        atexit.register(self.write_report)

    def _evict(self, key):
        del self.resident[key]
        self.used -= self.expert_bytes
        self.evictions += 1

    def _ensure(self, keys):
        unique = list(dict.fromkeys(keys))
        needed = set(unique)
        if len(unique) * self.expert_bytes > self.capacity:
            raise RuntimeError("Current batch exceeds expert cache budget")
        for key in unique:
            self.counts[key] += 1
            self.tick += 1
            if key in self.resident:
                self.hits += 1
                w13, w2, _ = self.resident[key]
                self.resident[key] = (w13, w2, self.tick)
                self.resident.move_to_end(key)
                continue
            self.misses += 1
            while self.used + self.expert_bytes > self.capacity:
                candidates = [old for old in self.resident if old not in needed]
                if not candidates:
                    raise RuntimeError("No evictable expert")
                victim = candidates[0] if self.policy == "lru" else min(
                    candidates, key=lambda old: (self.counts[old], self.resident[old][2]))
                self._evict(victim)
            start = time.perf_counter()
            cpu13, cpu2 = self.masters[key]
            w13 = cpu13.to("cuda", non_blocking=True)
            w2 = cpu2.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            self.h2d_ms += (time.perf_counter() - start) * 1000
            self.h2d_bytes += self.expert_bytes
            self.resident[key] = (w13, w2, self.tick)
            self.used += self.expert_bytes
            self.peak = max(self.peak, self.used)

    def _forward(self, layer, hidden_states, topk_output):
        ids = topk_output.topk_ids
        weights = topk_output.topk_weights
        if ids.ndim != 2:
            raise RuntimeError(f"Unexpected route shape {ids.shape}")
        layer_id = int(layer.layer_id)
        unique_ids = [int(x) for x in ids.detach().flatten().unique().cpu().tolist()]
        if any(x < 0 or x >= 64 for x in unique_ids):
            raise RuntimeError(f"Unexpected routed expert IDs: {unique_ids}")
        self._ensure((layer_id, expert_id) for expert_id in unique_ids)
        self.calls += 1
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        y = torch.zeros_like(x, dtype=torch.float32)
        for expert_id in unique_ids:
            rows, slots = torch.where(ids == expert_id)
            w13, w2, _ = self.resident[(layer_id, expert_id)]
            gate_up = F.linear(x.index_select(0, rows), w13)
            gate, up = gate_up.chunk(2, dim=-1)
            value = F.linear(F.silu(gate) * up, w2)
            y.index_add_(0, rows, value.float() * weights[rows, slots, None])
        factor = layer.moe_runner_config.routed_scaling_factor
        if factor is not None:
            y *= factor
        if self.calls % 1000 == 0:
            self.write_report()
        return y.to(hidden_states.dtype).reshape(hidden_states.shape)

    def write_report(self):
        row = {"policy": self.policy, "capacity_gib": self.capacity / 2**30,
               "layers": self.modules, "calls": self.calls,
               "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
               "h2d_bytes": self.h2d_bytes, "h2d_ms": self.h2d_ms,
               "resident_gib": self.used / 2**30, "peak_cache_gib": self.peak / 2**30,
               "expert_bytes": self.expert_bytes, "parity_probe": self.parity_probe}
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(row, indent=2), encoding="utf-8")
        os.replace(temp, self.report_path)


def install():
    from sglang.srt.model_executor.model_runner import ModelRunner
    original = ModelRunner.load_model

    def load_model(self):
        result = original(self)
        if self.device == "cuda":
            self._micro_expert_cache = EngineExpertCache(
                self.model, os.environ["MICRO_OFFLOAD_POLICY"],
                float(os.environ.get("MICRO_OFFLOAD_GIB", "24")),
                os.environ["MICRO_OFFLOAD_REPORT"])
        return result

    ModelRunner.load_model = load_model
