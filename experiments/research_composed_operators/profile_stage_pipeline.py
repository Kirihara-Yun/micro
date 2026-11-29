"""Attribute host and device costs in the two-stage offloaded FFN decode path."""

import argparse
import json
import statistics
import time

import torch

from execution_runtime import RoutedFFN, select_into_staging
from model import ModelConfig, TwoStageFFN, _swiglu


def median(records, key):
    return statistics.median(row[key] for row in records)


@torch.inference_mode()
def profile(groups, width, batch, trials, reuse_staging):
    cfg = ModelConfig(
        d_model=groups * width, n_groups=groups, group_dim=width,
        n_candidates=16, n_heads=groups,
    )
    ffn = RoutedFFN(TwoStageFFN(cfg), "staged-async-copy", torch.bfloat16).to(
        device="cuda", dtype=torch.bfloat16,
    ).eval()
    x = torch.randn(batch, 1, cfg.d_model, device="cuda", dtype=torch.bfloat16)
    staging_shape = (2 * batch * groups, width, width)
    reusable = torch.empty(staging_shape, dtype=torch.bfloat16, pin_memory=True) if reuse_staging else None
    records = []
    for iteration in range(trials + 10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        routes = [ffn.route(x, router) for router in ffn.routers]
        t1 = time.perf_counter()
        ids = torch.stack([route[0] for route in routes]).to("cpu")
        t2 = time.perf_counter()
        staging = reusable if reusable is not None else torch.empty(
            staging_shape, dtype=torch.bfloat16, pin_memory=True,
        )
        t2a = time.perf_counter()
        selected = select_into_staging(ffn.bank, ids, pin_memory=True, out=staging)
        t3 = time.perf_counter()
        pending = ffn.enqueue_stages(selected, x.device)
        t4 = time.perf_counter()
        h = _swiglu(ffn.w_gate(x), ffn.w_up(x)).unflatten(-1, (groups, width))
        t5 = time.perf_counter()
        for stage in range(2):
            if stage:
                h = h.flatten(-2).index_select(-1, ffn.swap_idx).reshape_as(h)
            weights, ready = pending[stage]
            stream = torch.cuda.current_stream(x.device)
            stream.wait_event(ready)
            weights.record_stream(stream)
            h = ffn.multiply(h, weights) * routes[stage][1]
            if stage == 0:
                t6 = time.perf_counter()
        y = ffn.w_out(h.flatten(-2))
        t7 = time.perf_counter()
        torch.cuda.synchronize()
        t8 = time.perf_counter()
        if iteration >= 10:
            records.append(dict(
                route_submit_ms=(t1 - t0) * 1000,
                route_d2h_ms=(t2 - t1) * 1000,
                host_allocate_ms=(t2a - t2) * 1000,
                host_gather_ms=(t3 - t2a) * 1000,
                copy_submit_ms=(t4 - t3) * 1000,
                projections_submit_ms=(t5 - t4) * 1000,
                a_submit_ms=(t6 - t5) * 1000,
                b_output_submit_ms=(t7 - t6) * 1000,
                final_wait_ms=(t8 - t7) * 1000,
                total_ms=(t8 - t0) * 1000,
            ))
    return dict(groups=groups, width=width, batch=batch, trials=trials,
                reuse_staging=reuse_staging,
                medians_ms={key: median(records, key) for key in records[0]},
                output_finite=bool(torch.isfinite(y).all().item()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["8,48,1", "8,48,8", "8,192,8", "8,256,8"])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--reuse-staging", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    for case in args.cases:
        groups, width, batch = map(int, case.split(","))
        print(json.dumps(profile(groups, width, batch, args.trials, args.reuse_staging)), flush=True)


if __name__ == "__main__":
    main()
