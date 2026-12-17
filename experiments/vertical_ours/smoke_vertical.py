"""Causal, cached-decode, gradient, and paired-initialization checks."""

import os
import sys
from pathlib import Path

SOURCE = Path(os.environ.get(
    "MICRO_VERTICAL_BASE",
    Path(__file__).resolve().parents[1] / "research_composed_operators",
))
sys.path.insert(0, str(SOURCE))

import torch  # noqa: E402
from model import ModelConfig  # noqa: E402
from model_v2 import CausalTransformer, KVCache  # noqa: E402
from execution_runtime import RoutedFFN  # noqa: E402
from model_vertical import VerticalTransformer, forward_carry_ffn  # noqa: E402


def main():
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=3, n_heads=4,
                      context=16, n_groups=4, group_dim=8, n_candidates=4)
    control = CausalTransformer(cfg, "two")
    carried = VerticalTransformer(cfg, "two_vertical_carry")
    wrapped_control = VerticalTransformer(cfg, "two")
    shared = VerticalTransformer(cfg, "two_vertical_shared_a")
    combined = VerticalTransformer(cfg, "two_vertical_carry_shared_a")
    carried.load_state_dict(control.state_dict(), strict=True)
    wrapped_control.load_state_dict(control.state_dict(), strict=True)
    for variant in (shared, combined):
        assert variant.layers[0].ffn.blocks1 is variant.layers[1].ffn.blocks1
        assert variant.layers[2].ffn.blocks1 is not variant.layers[1].ffn.blocks1
    assert all(torch.equal(a, b) for a, b in zip(control.state_dict().values(),
                                                   carried.state_dict().values()))
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    altered = ids.clone()
    altered[:, 5:] = (altered[:, 5:] + 1) % cfg.vocab_size
    control.eval()
    carried.eval()
    wrapped_control.eval()
    with torch.no_grad():
        direct = carried(ids)
        prefix = carried(altered)
        assert torch.equal(direct[:, :5], prefix[:, :5])
        torch.testing.assert_close(control(ids), wrapped_control(ids), atol=0, rtol=0)
        assert torch.isfinite(shared(ids)).all()
        assert torch.isfinite(combined(ids)).all()
        cache = KVCache(ids.size(1))
        chunks = [carried(ids[:, left:right], cache) for left, right in ((0, 4), (4, 7), (7, 10))]
        cached = torch.cat(chunks, dim=1)
        torch.testing.assert_close(direct, cached, atol=2e-4, rtol=2e-4)
        # The serving FFN must reproduce the trained carried route and score.
        first, second = (RoutedFFN(carried.layers[i].ffn, "resident", torch.float32)
                         for i in (0, 1))
        first_input = torch.randn(2, 3, cfg.d_model)
        second_input = torch.randn_like(first_input)
        expected_first, expected_route = forward_carry_ffn(
            carried.layers[0].ffn, first_input, None)
        expected_second, _ = forward_carry_ffn(
            carried.layers[1].ffn, second_input, expected_route)
        actual_first, route = first(first_input, next_ffn=second)
        actual_second, _ = second(second_input, carried=route)
        torch.testing.assert_close(actual_first, expected_first, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual_second, expected_second, atol=1e-5, rtol=1e-5)
    carried.train()
    logits = carried(ids)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:])
    loss.backward()
    for index, layer in enumerate(carried.layers):
        gradient = layer.ffn.router2.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all(), index
        if index > 0:
            assert layer.ffn.router1.weight.grad is None
    print("vertical variants: paired weights, shared A identity, causal prefix, KV cache, and gradients passed")


if __name__ == "__main__":
    main()
