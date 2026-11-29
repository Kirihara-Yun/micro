"""Compare queued and ordinary multi-request decode on a trained two-stage model."""

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import ModelConfig
from model_v2 import CausalTransformer, KVCache
from streaminfer_single_gpu import Request, SingleGPUQueueExecutor


class FP32Router(nn.Module):
    """Keep expert arithmetic BF16 while evaluating router logits in FP32."""

    def __init__(self, router):
        super().__init__()
        self.router = router.float()

    def forward(self, x):
        return F.linear(x.float(), self.router.weight, self.router.bias)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--fp32-router", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if settings["kind"] != "two":
        parser.error("a two-stage checkpoint is required")
    cfg = ModelConfig(**settings["config"])
    model = CausalTransformer(cfg, "two")
    model.load_state_dict(state["model"])
    model = model.to(device="cuda", dtype=torch.float32 if args.fp32 else torch.bfloat16).eval()
    if args.fp32_router:
        for layer in model.layers:
            layer.ffn.router1 = FP32Router(layer.ffn.router1)
            layer.ffn.router2 = FP32Router(layer.ffn.router2)
    data = np.load(args.data, mmap_mode="r")
    lengths = (32, 48, 64)
    if data.shape[0] < len(lengths) or cfg.context < max(lengths) + args.steps:
        parser.error("data or context too short")
    requests = []
    reference_caches = []
    for row, length in enumerate(lengths):
        prompt = torch.tensor(data[row:row + 1, :length].astype(np.int64), device="cuda")
        a, b = KVCache(cfg.context), KVCache(cfg.context)
        expected = model(prompt, a)[:, -1:].argmax(dim=-1)
        actual = model(prompt, b)[:, -1:].argmax(dim=-1)
        assert torch.equal(expected, actual)
        reference_caches.append(a)
        requests.append(Request(actual, b))
    executor = SingleGPUQueueExecutor(model)
    maximum = 0.0
    total_mismatch = 0
    route_mismatch = 0
    route_compared = 0
    route_mismatch_details = []
    step_errors = []
    capture = {"mode": "reference", "request": 0, "reference": {}, "queued": {}}
    hooks = []
    for layer_index, layer in enumerate(model.layers):
        for stage, router in enumerate((layer.ffn.router1, layer.ffn.router2)):
            def record(_module, _inputs, logits, layer_index=layer_index, stage=stage):
                ids = logits.reshape(logits.shape[0], -1, cfg.n_groups,
                                     cfg.n_candidates).argmax(dim=-1).detach().cpu()
                if capture["mode"] == "reference":
                    capture["reference"][(capture["request"], layer_index, stage)] = ids[0]
                else:
                    for row, value in enumerate(ids):
                        capture["queued"][(row, layer_index, stage)] = value
            hooks.append(router.register_forward_hook(record))
    for step in range(args.steps):
        capture["reference"].clear()
        capture["queued"].clear()
        expected = []
        capture["mode"] = "reference"
        for row, (req, cache) in enumerate(zip(requests, reference_caches)):
            capture["request"] = row
            expected.append(model(req.token, cache))
        capture["mode"] = "queued"
        actual = executor.step(requests)
        assert capture["reference"].keys() == capture["queued"].keys()
        for key, left_ids in capture["reference"].items():
            right_ids = capture["queued"][key]
            differences = (left_ids != right_ids).nonzero(as_tuple=False)
            route_mismatch += len(differences)
            for position in differences:
                route_mismatch_details.append({
                    "step": step, "request": key[0], "layer": key[1],
                    "stage": "A" if key[2] == 0 else "B",
                    "group": int(position[-1]),
                    "reference_candidate": int(left_ids[tuple(position)]),
                    "queued_candidate": int(right_ids[tuple(position)]),
                })
            route_compared += left_ids.numel()
        current_error = 0.0
        for req, left, right, cache in zip(requests, expected, actual, reference_caches):
            maximum = max(maximum, float((left - right).abs().max()))
            current_error = max(current_error, float((left - right).abs().max()))
            assert cache.length == req.cache.length
            token = left[:, -1:].argmax(dim=-1)
            total_mismatch += int(not torch.equal(token, right[:, -1:].argmax(dim=-1)))
            req.token = token
        step_errors.append(current_error)
    for hook in hooks:
        hook.remove()
    print(json.dumps({"requests": len(requests), "steps": args.steps,
                      "fp32_router": args.fp32_router,
                      "prefix_lengths": lengths, "max_abs_logit_error": maximum,
                      "argmax_mismatches": total_mismatch,
                      "route_mismatches": route_mismatch,
                      "routes_compared": route_compared,
                      "route_mismatch_details": route_mismatch_details,
                      "step_max_abs_errors": step_errors,
                      "output_equal": total_mismatch == 0}))


if __name__ == "__main__":
    main()
