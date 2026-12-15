"""Compare trained A/B checkpoint logits before and after the ECE adapter."""

import argparse
import json

import numpy as np
import torch

from expertflow_ab import install_expertflow_ab
from model import ModelConfig
from model_v2 import CausalTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--hot-layout", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--prefetch-b", action="store_true")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    cfg = ModelConfig(**settings["config"])
    if settings["kind"] != "two":
        parser.error(f"expected trained two-stage A/B, got {settings['kind']}")
    model = CausalTransformer(cfg, settings["kind"])
    model.load_state_dict(state["model"])
    del state
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    data = np.load(args.prompts, mmap_mode="r")
    ids = torch.from_numpy(np.asarray(data[:1, :args.length], dtype=np.int64)).cuda()
    layout = np.load(args.hot_layout)["selected"]

    with torch.inference_mode():
        expected = model(ids).float()
        cache = install_expertflow_ab(model, layout, prefetch_b=args.prefetch_b,
                                      dtype=torch.bfloat16, device=torch.device("cuda"))
        actual = model(ids).float()
        torch.cuda.synchronize()
    result = {
        "prefetch_b": args.prefetch_b,
        "length": args.length,
        "max_abs_error": (expected - actual).abs().max().item(),
        "top1_agreement": (expected.argmax(-1) == actual.argmax(-1)).float().mean().item(),
        "cache": cache.stats(),
    }
    print(json.dumps(result))
    if result["max_abs_error"] > 0.15 or result["top1_agreement"] < 1.0:
        raise AssertionError("Trained A/B output changed after ECE installation")


if __name__ == "__main__":
    main()
