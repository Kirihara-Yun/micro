"""Route-aware BF16 expert cache on KTransformers' existing GPU/CPU MoE path.

The KT fused GPU expert kernel and CPU expert kernel remain unchanged. This
module changes only which logical experts occupy KT's fixed GPU expert slots.
It is opt-in via MICRO_KT_CACHE_POLICY and is loaded by sitecustomize.
"""

import atexit
import json
import os
import time
from collections import Counter, OrderedDict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


class LayerCache:
    def __init__(self, layer, method, masters, policy):
        self.layer = layer
        self.method = method
        self.masters = masters
        self.policy = policy
        self.slots = OrderedDict(
            (int(expert_id), slot)
            for slot, expert_id in enumerate(method.gpu_index_to_logical.tolist())
        )
        self.counts = Counter()
        self.hits = self.misses = self.evictions = 0
        self.deferred = 0
        self.h2d_bytes = 0
        self.h2d_ms = 0.0
        self.policy_ms = 0.0
        self.calls = 0
        self.pending = None
        self.copy_stream = torch.cuda.Stream() if policy in ("deferred", "deferred_async") else None
        self.observe_stream = torch.cuda.Stream() if policy == "deferred_async" else None
        self.observation = None
        self.observations_skipped = 0
        self.admit_after = int(os.environ.get("MICRO_KT_ADMIT_AFTER", "2"))
        self.expert_bytes = sum(t.numel() * t.element_size() for t in masters[0])
        if len(self.slots) != method.num_gpu_experts:
            raise RuntimeError("KT GPU slot count does not match its expert mapping")
        if method.num_gpu_experts < 1:
            raise RuntimeError("KT cached execution needs at least one GPU slot")
        if layer.w13_weight.shape[0] != method.num_gpu_experts:
            raise RuntimeError("KT fused GPU weights are not indexed by GPU slot")

    def ensure(self, topk_ids):
        start = time.perf_counter()
        requested = [int(x) for x in topk_ids.detach().flatten().cpu().tolist() if int(x) >= 0]
        unique = list(dict.fromkeys(requested))
        required = set(unique)
        if any(x < 0 or x >= len(self.masters) for x in unique):
            raise RuntimeError("Invalid routed expert ID")
        copied = 0
        for expert_id in requested:
            self.counts[expert_id] += 1
        if len(required) > len(self.slots):
            # A prefill batch can touch all 64 experts. Leave KT's hybrid
            # CPU/GPU execution intact for that call; decode batches fit.
            self.hits += sum(expert_id in self.slots for expert_id in unique)
            missing = sum(expert_id not in self.slots for expert_id in unique)
            self.misses += missing
            self.deferred += missing
            self.policy_ms += (time.perf_counter() - start) * 1000
            self.calls += 1
            return
        for expert_id in unique:
            if expert_id in self.slots:
                self.hits += 1
                self.slots.move_to_end(expert_id)
                continue
            self.misses += 1
            candidates = [old for old in self.slots if old not in required]
            if not candidates:
                raise RuntimeError("No evictable KT expert slot")
            victim = (candidates[0] if self.policy == "lru" else
                      min(candidates, key=lambda old: self.counts[old]))
            slot = self.slots.pop(victim)
            self.evictions += 1
            src13, src2 = self.masters[expert_id]
            self.layer.w13_weight[slot].copy_(src13, non_blocking=True)
            self.layer.w2_weight[slot].copy_(src2, non_blocking=True)
            self.slots[expert_id] = slot
            copied += self.expert_bytes
        if copied:
            self._publish_mapping()
            torch.cuda.synchronize()
            self.h2d_bytes += copied
            self.h2d_ms += (time.perf_counter() - start) * 1000
        self.policy_ms += (time.perf_counter() - start) * 1000
        self.calls += 1

    def _publish_mapping(self):
        # C++ holds a pointer to wrapper.gpu_experts_mask: update in place.
        mask = torch.zeros(len(self.masters), dtype=torch.bool)
        logical_to_slot = torch.full((len(self.masters),), -1, dtype=torch.int32)
        slot_to_logical = torch.empty(len(self.slots), dtype=torch.int32)
        for expert_id, slot in self.slots.items():
            mask[expert_id] = True
            logical_to_slot[expert_id] = slot
            slot_to_logical[slot] = expert_id
        self.method.gpu_experts_mask.copy_(mask)
        self.method.gpu_experts_mask_cuda.copy_(mask, non_blocking=True)
        self.method.logical_to_gpu_index.copy_(logical_to_slot)
        self.method.logical_to_gpu_index_cuda.copy_(logical_to_slot, non_blocking=True)
        self.method.gpu_index_to_logical.copy_(slot_to_logical)
        self.method.wrapper.gpu_experts_mask.copy_(mask)

    def publish_completed(self):
        if self.pending is None:
            return
        victim, new_expert, slot, event = self.pending
        # The current CUDA stream waits for the background transfer. CPU mask
        # changes before KT submits CPU work; GPU mapping changes on that same
        # stream before the fused GPU kernel reads the new slot.
        torch.cuda.current_stream().wait_event(event)
        del self.slots[victim]
        self.slots[new_expert] = slot
        self._publish_mapping()
        self.evictions += 1
        self.pending = None

    def schedule_promotion(self, topk_ids):
        start = time.perf_counter()
        requested = [int(x) for x in topk_ids.detach().flatten().cpu().tolist() if int(x) >= 0]
        self._schedule_promotion_ids(requested, start)

    def observe_routes_async(self, topk_ids):
        """Observe routes one call later without synchronizing the compute stream."""
        start = time.perf_counter()
        if self.observation is not None:
            buffer, event = self.observation
            if not event.query():
                self.observations_skipped += 1
                self.policy_ms += (time.perf_counter() - start) * 1000
                return
            self.observation = None
            self._schedule_promotion_ids(buffer.flatten().tolist())
            start = time.perf_counter()
        buffer = torch.empty(topk_ids.shape, dtype=topk_ids.dtype,
                             device="cpu", pin_memory=True)
        self.observe_stream.wait_stream(torch.cuda.current_stream())
        event = torch.cuda.Event()
        with torch.cuda.stream(self.observe_stream):
            buffer.copy_(topk_ids.detach(), non_blocking=True)
            event.record()
        self.observation = (buffer, event)
        self.policy_ms += (time.perf_counter() - start) * 1000

    def _schedule_promotion_ids(self, requested, start=None):
        if start is None:
            start = time.perf_counter()
        requested = [int(x) for x in requested if int(x) >= 0]
        unique = list(dict.fromkeys(requested))
        if any(x >= len(self.masters) for x in unique):
            raise RuntimeError("Invalid routed expert ID")
        for expert_id in requested:
            self.counts[expert_id] += 1
        self.hits += sum(expert_id in self.slots for expert_id in unique)
        missing = [expert_id for expert_id in unique if expert_id not in self.slots]
        self.misses += len(missing)
        self.calls += 1
        if len(unique) > len(self.slots) or self.pending is not None:
            self.deferred += len(missing)
            self.policy_ms += (time.perf_counter() - start) * 1000
            return
        candidates = [old for old in self.slots if old not in unique]
        if not missing or not candidates:
            self.policy_ms += (time.perf_counter() - start) * 1000
            return
        chosen = max(missing, key=lambda expert_id: self.counts[expert_id])
        victim = min(candidates, key=lambda expert_id: self.counts[expert_id])
        if self.counts[chosen] < self.admit_after or self.counts[chosen] <= self.counts[victim]:
            self.deferred += len(missing)
            self.policy_ms += (time.perf_counter() - start) * 1000
            return
        slot = self.slots[victim]
        src13, src2 = self.masters[chosen]
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        event = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            self.layer.w13_weight[slot].copy_(src13, non_blocking=True)
            self.layer.w2_weight[slot].copy_(src2, non_blocking=True)
            event.record()
        self.pending = (victim, chosen, slot, event)
        self.h2d_bytes += self.expert_bytes
        self.deferred += len(missing)
        self.policy_ms += (time.perf_counter() - start) * 1000

    def stats(self):
        return {"layer": int(self.method.kt_config.layer_idx),
                "slots": len(self.slots), "calls": self.calls,
                "hits": self.hits, "misses": self.misses,
                "deferred": self.deferred,
                "evictions": self.evictions, "h2d_bytes": self.h2d_bytes,
                "h2d_and_policy_ms": self.h2d_ms, "policy_ms": self.policy_ms,
                "expert_bytes": self.expert_bytes,
                "pending": self.pending is not None,
                "observation_pending": self.observation is not None,
                "observations_skipped": self.observations_skipped,
                "admit_after": self.admit_after if self.policy in ("deferred", "deferred_async") else None}


class KTExpertCache:
    def __init__(self, model, model_path, policy, report_path):
        from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod

        self.policy = policy
        self.report_path = Path(report_path)
        self.layers = {}
        self.global_calls = 0
        index = json.loads((Path(model_path) / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        with ExitStack() as stack:
            shards = {}

            def tensor(key):
                filename = weight_map[key]
                if filename not in shards:
                    shards[filename] = stack.enter_context(
                        safe_open(str(Path(model_path) / filename), framework="pt", device="cpu"))
                return shards[filename].get_tensor(key)

            for module in model.modules():
                method = getattr(module, "quant_method", None)
                if not isinstance(method, KTEPWrapperMethod):
                    continue
                layer_id = int(method.kt_config.layer_idx)
                if method.kt_config.method.upper() != "BF16":
                    raise RuntimeError("KT cache currently supports BF16 only")
                masters = []
                for expert_id in range(method.global_num_experts):
                    prefix = f"model.layers.{layer_id}.mlp.experts.{expert_id}."
                    gate = tensor(prefix + "gate_proj.weight")
                    up = tensor(prefix + "up_proj.weight")
                    down = tensor(prefix + "down_proj.weight")
                    w13 = torch.cat((gate, up), dim=0).pin_memory()
                    w2 = down.contiguous().pin_memory()
                    if w13.shape != module.w13_weight.shape[1:] or w2.shape != module.w2_weight.shape[1:]:
                        raise RuntimeError(f"Layer {layer_id} expert {expert_id}: weight layout mismatch")
                    masters.append((w13, w2))
                method._micro_kt_cache = LayerCache(module, method, masters, policy)
                self.layers[layer_id] = method._micro_kt_cache
        if len(self.layers) != 26:
            raise RuntimeError(f"Expected 26 KT MoE layers, got {len(self.layers)}")
        self.write_report()
        atexit.register(self.write_report)

    def write_report(self):
        rows = [cache.stats() for _, cache in sorted(self.layers.items())]
        report = {"policy": self.policy, "layers": rows,
                  "calls": sum(x["calls"] for x in rows),
                  "misses": sum(x["misses"] for x in rows),
                  "h2d_bytes": sum(x["h2d_bytes"] for x in rows),
                  "h2d_and_policy_ms": sum(x["h2d_and_policy_ms"] for x in rows),
                  "policy_ms": sum(x["policy_ms"] for x in rows)}
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temp, self.report_path)


def install():
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod

    original_load = ModelRunner.load_model
    original_apply = KTEPWrapperMethod.apply

    def load_model(self):
        result = original_load(self)
        if self.device == "cuda":
            self._micro_kt_expert_cache = KTExpertCache(
                self.model, self.server_args.model_path,
                os.environ["MICRO_KT_CACHE_POLICY"],
                os.environ["MICRO_KT_CACHE_REPORT"])
        return result

    def apply(self, layer, dispatch_output):
        cache = getattr(self, "_micro_kt_cache", None)
        if cache is not None:
            if cache.policy in ("deferred", "deferred_async"):
                cache.publish_completed()
            else:
                cache.ensure(dispatch_output.topk_output.topk_ids)
        result = original_apply(self, layer, dispatch_output)
        if cache is not None:
            if cache.policy == "deferred":
                cache.schedule_promotion(dispatch_output.topk_output.topk_ids)
            elif cache.policy == "deferred_async":
                cache.observe_routes_async(dispatch_output.topk_output.topk_ids)
            _ACTIVE_CACHE.global_calls += 1
            if _ACTIVE_CACHE.global_calls % 26 == 0:
                # Emit approximately once per model token to retain near-final
                # counters even when the server shuts down via SIGTERM.
                _ACTIVE_CACHE.write_report()
        return result

    global _ACTIVE_CACHE
    _ACTIVE_CACHE = None

    def load_and_register(self):
        result = load_model(self)
        global _ACTIVE_CACHE
        _ACTIVE_CACHE = getattr(self, "_micro_kt_expert_cache", None)
        return result

    ModelRunner.load_model = load_and_register
    KTEPWrapperMethod.apply = apply
