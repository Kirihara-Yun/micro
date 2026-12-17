"""Check mapped A/B delivery and early carry against the BF16 training model."""

import os
from pathlib import Path
import sys

import torch

SOURCE = Path(os.environ.get(
    "MICRO_VERTICAL_BASE",
    Path(__file__).resolve().parents[1] / "research_composed_operators",
))
sys.path.insert(0, str(SOURCE))

from execution_runtime import MAPPED_HOT_FUSED_INPUT_POLICY, RoutedFFN  # noqa: E402
from model import ModelConfig  # noqa: E402
from model_vertical import VerticalTransformer, forward_carry_ffn  # noqa: E402


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires CUDA")
    torch.manual_seed(29)
    cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4,
                      context=16, n_groups=4, group_dim=16, n_candidates=4)
    model = VerticalTransformer(cfg, "two_vertical_carry").to(
        device="cuda", dtype=torch.bfloat16).eval()
    keys = list(range(cfg.n_groups * cfg.n_candidates))
    first, second = [RoutedFFN(model.layers[index].ffn,
                               MAPPED_HOT_FUSED_INPUT_POLICY, torch.bfloat16,
                               hot_keys=keys).to("cuda") for index in (0, 1)]
    for batch in (1, 4):
        x0 = torch.randn(batch, 1, cfg.d_model, device="cuda", dtype=torch.bfloat16)
        x1 = torch.randn_like(x0)
        ref0, route = forward_carry_ffn(model.layers[0].ffn, x0, None)
        ref1, _ = forward_carry_ffn(model.layers[1].ffn, x1, route)
        for early in (False, True):
            out0, route = first(x0, next_ffn=second, early_prefetch=early)
            out1, _ = second(x1, carried=route, early_prefetch=early)
            torch.testing.assert_close(out0, ref0, atol=0.03, rtol=0.03)
            torch.testing.assert_close(out1, ref1, atol=0.03, rtol=0.03)
    torch.cuda.synchronize()
    print("BF16 mapped A/B and early route-carried A delivery passed")


if __name__ == "__main__":
    main()
