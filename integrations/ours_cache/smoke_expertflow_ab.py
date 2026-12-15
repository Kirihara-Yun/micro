"""Check A/B output parity after adapting its candidates to ExpertFlow ECE."""

import argparse

import numpy as np
import torch

from expertflow_ab import CandidateECE, ExpertFlowABFFN
from model import ModelConfig, TwoStageFFN


class Layer:
    def __init__(self, ffn):
        self.ffn = ffn


def run(device: torch.device, dtype: torch.dtype, prefetch_b: bool):
    torch.manual_seed(11)
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, n_groups=4,
                      group_dim=16, n_candidates=4)
    original = TwoStageFFN(cfg).to(device=device, dtype=dtype).eval()
    x = torch.randn(2, 3, cfg.d_model, device=device, dtype=dtype)
    layout = np.array([[0, 4, 8, 12, 16, 20, 24, 28]], dtype=np.int64)
    with torch.inference_mode():
        expected = original(x)
        cache = CandidateECE([Layer(original)], layout, dtype, device)
        adapted = ExpertFlowABFFN(original, cache, 0, prefetch_b=prefetch_b).eval()
        got = adapted(x)
        torch.cuda.synchronize()
    error = (expected - got).abs().max().item()
    tolerance = 0.01 if dtype == torch.bfloat16 else 1e-5
    print(dict(prefetch_b=prefetch_b, dtype=str(dtype), max_abs_error=error,
               tolerance=tolerance, stats=cache.stats()))
    if error > tolerance:
        raise AssertionError(f"ECE adapter changed A/B output by {error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires CUDA")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    for prefetch_b in (False, True):
        run(torch.device("cuda"), dtype, prefetch_b)


if __name__ == "__main__":
    main()
