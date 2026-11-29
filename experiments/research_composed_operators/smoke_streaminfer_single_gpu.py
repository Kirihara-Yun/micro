"""Check queued A/B execution against ordinary causal decode."""

import argparse

import torch

from model import ModelConfig
from model_v2 import CausalTransformer, KVCache
from streaminfer_single_gpu import Request, SingleGPUQueueExecutor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(20261130)
    cfg = ModelConfig(vocab_size=101, d_model=32, n_layers=3, n_heads=4,
                      n_groups=4, group_dim=8, n_candidates=4, context=32)
    model = CausalTransformer(cfg, "two").to(
        device=args.device, dtype=torch.bfloat16 if args.bf16 else torch.float32).eval()
    prompts = [torch.randint(0, cfg.vocab_size, (1, length), device=args.device)
               for length in (4, 7, 10)]
    tokens = [torch.randint(0, cfg.vocab_size, (1, 1), device=args.device) for _ in prompts]
    reference, queued = [], []
    for prompt in prompts:
        a, b = KVCache(16), KVCache(16)
        model(prompt, a)
        model(prompt, b)
        reference.append(a)
        queued.append(b)
    expected = [model(token, cache) for token, cache in zip(tokens, reference)]
    requests = [Request(token, cache) for token, cache in zip(tokens, queued)]
    actual = SingleGPUQueueExecutor(model).step(requests)
    for left, right, a, b in zip(expected, actual, reference, queued):
        torch.testing.assert_close(left, right,
                                   atol=3e-3 if args.bf16 else 1e-5,
                                   rtol=1e-2 if args.bf16 else 1e-5)
        assert a.length == b.length
    print("queued attention/A/B decode matches reference for unequal prefix lengths")


if __name__ == "__main__":
    main()
