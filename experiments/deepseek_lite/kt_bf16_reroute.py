"""Execute KT's BF16 GPU experts with cold routes mapped to similar hot experts."""

import atexit
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


class RerouteLayer:
    def __init__(self, method, gate_weight):
        self.method = method
        hot = [int(x) for x in method.gpu_index_to_logical.tolist()]
        if not hot or gate_weight.shape[0] != method.global_num_experts:
            raise RuntimeError("KT hot slots or gate weight do not match DeepSeek experts")
        logical_to_slot = torch.full((method.global_num_experts,), -1, dtype=torch.int32)
        for slot, expert_id in enumerate(hot):
            logical_to_slot[expert_id] = slot
        normalized = F.normalize(gate_weight.float(), dim=-1)
        scores = normalized @ normalized[hot].T
        replacements = {}
        similarities = []
        for expert_id in range(method.global_num_experts):
            if logical_to_slot[expert_id] >= 0:
                continue
            nearest_slot = int(scores[expert_id].argmax())
            logical_to_slot[expert_id] = nearest_slot
            replacements[expert_id] = hot[nearest_slot]
            similarities.append(float(scores[expert_id, nearest_slot]))
        self.slot_map = logical_to_slot.to(device="cuda", non_blocking=True)
        self.replacements = replacements
        self.mean_similarity = sum(similarities) / len(similarities) if similarities else 1.0

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        topk = dispatch_output.topk_output
        mapped_ids = self.slot_map[topk.topk_ids.long()]
        mapped = dispatch_output._replace(
            topk_output=topk._replace(topk_ids=mapped_ids))
        result = self.method.gpu_method.apply(layer, mapped)
        return StandardCombineInput(hidden_states=result.hidden_states)

    def stats(self):
        return {"layer": int(self.method.kt_config.layer_idx),
                "hot_experts": self.method.num_gpu_experts,
                "cold_replacements": self.replacements,
                "mean_gate_cosine": self.mean_similarity}


class RerouteBank:
    def __init__(self, model, model_path, report_path):
        from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod

        self.report_path = Path(report_path)
        self.layers = {}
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
                if method.kt_config.method.upper() != "BF16":
                    raise RuntimeError("Rerouting requires BF16 KT expert weights")
                layer_id = int(method.kt_config.layer_idx)
                gate = tensor(f"model.layers.{layer_id}.mlp.gate.weight")
                method._micro_reroute = RerouteLayer(method, gate)
                self.layers[layer_id] = method._micro_reroute
        if len(self.layers) != 26:
            raise RuntimeError(f"Expected 26 routed layers, found {len(self.layers)}")
        self.write_report()
        atexit.register(self.write_report)

    def write_report(self):
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps({
            "layers": [layer.stats() for _, layer in sorted(self.layers.items())]},
            indent=2), encoding="utf-8")


def install():
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod

    original_load = ModelRunner.load_model
    original_apply = KTEPWrapperMethod.apply

    def load_model(self):
        result = original_load(self)
        if self.device == "cuda":
            self._micro_reroute_bank = RerouteBank(
                self.model, self.server_args.model_path,
                os.environ["MICRO_KT_REROUTE_REPORT"])
        return result

    def apply(self, layer, dispatch_output):
        reroute = getattr(self, "_micro_reroute", None)
        if reroute is None:
            return original_apply(self, layer, dispatch_output)
        return reroute.apply(layer, dispatch_output)

    ModelRunner.load_model = load_model
    KTEPWrapperMethod.apply = apply
