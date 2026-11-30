"""Check top-1 MoE scale control without changing its selected expert."""

import json
from dataclasses import replace

import torch

from model import ModelConfig
from model_v2 import CausalTransformer


def main():
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                      context=16, n_groups=4, group_dim=8, n_experts=8,
                      moe_intermediate=32, seed=20261130)
    torch.manual_seed(20261130)
    old = CausalTransformer(cfg, "moe")
    torch.manual_seed(20261130)
    scaled = CausalTransformer(replace(cfg, moe_gate_scale=8.0,
                                       moe_down_init_scale=4.0), "moe")
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    x = old.layers[0].norm2(old.tok(tokens))
    old_out = old.layers[0].ffn(x)
    new_out = scaled.layers[0].ffn(x)
    torch.testing.assert_close(new_out, old_out * 32, rtol=1e-5, atol=1e-5)
    scaled(tokens).sum().backward()
    router_grad = scaled.layers[0].ffn.router.weight.grad
    assert router_grad is not None and torch.isfinite(router_grad).all()
    print(json.dumps({"initial_output_scale_ratio": 32.0, "router_grad_finite": True,
                      "old_rms": old_out.square().mean().sqrt().item(),
                      "scaled_rms": new_out.square().mean().sqrt().item()}))


if __name__ == "__main__":
    main()
