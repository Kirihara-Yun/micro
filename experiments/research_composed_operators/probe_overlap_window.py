"""Measure the physical B-copy/A-compute window without routing or host gather.

This is a device mechanism probe, not an end-to-end inference benchmark.  Both
schedules execute the same BF16 projections and A/B grouped multiplications;
only the order of the pinned B H2D copy differs.
"""

import argparse
import json
import statistics
import time

import torch
from torch.nn import functional as F


def run_case(groups, width, batch, trials):
    device = "cuda"
    dtype = torch.bfloat16
    dim = groups * width
    x = torch.randn(batch, dim, device=device, dtype=dtype)
    w_gate = torch.randn(dim, dim, device=device, dtype=dtype) / dim**0.5
    w_up = torch.randn(dim, dim, device=device, dtype=dtype) / dim**0.5
    a = torch.randn(batch, groups, width, width, device=device, dtype=dtype) / width**0.5
    b_host = torch.randn(batch, groups, width, width, dtype=dtype).pin_memory()
    b_device = torch.empty_like(a)
    copy_stream = torch.cuda.Stream()
    main = torch.cuda.current_stream()

    def compute_a():
        h = F.silu(F.linear(x, w_gate)) * F.linear(x, w_up)
        return torch.einsum("bgi,bgio->bgo", h.reshape(batch, groups, width), a)

    def compute_b(h):
        return torch.einsum("bgi,bgio->bgo", h, b_device)

    def execute(overlap):
        start = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        start.record(main)
        if overlap:
            copy_stream.wait_event(start)
            with torch.cuda.stream(copy_stream):
                b_device.copy_(b_host, non_blocking=True)
                copied = torch.cuda.Event(enable_timing=True)
                copied.record(copy_stream)
            h = compute_a()
            main.wait_event(copied)
        else:
            h = compute_a()
            b_device.copy_(b_host, non_blocking=True)
        y = compute_b(h)
        done.record(main)
        done.synchronize()
        return y, start.elapsed_time(done)

    # Initialize kernels and pinned copy path before sampling.
    for _ in range(10):
        execute(False)
        execute(True)
    samples = {"serial": [], "overlap": []}
    outputs = {}
    for i in range(trials):
        for name, enabled in (("serial", False), ("overlap", True)) if i % 2 == 0 else (("overlap", True), ("serial", False)):
            wall_start = time.perf_counter()
            output, device_ms = execute(enabled)
            samples[name].append((device_ms, (time.perf_counter() - wall_start) * 1000))
            outputs[name] = output
    torch.testing.assert_close(outputs["serial"], outputs["overlap"], rtol=0, atol=0)
    result = {
        "groups": groups,
        "width": width,
        "batch": batch,
        "selected_b_bytes": b_host.numel() * b_host.element_size(),
        "trials": trials,
        "device_ms_median": {k: statistics.median(v[0] for v in values) for k, values in samples.items()},
        "wall_ms_median": {k: statistics.median(v[1] for v in values) for k, values in samples.items()},
        "device_ms_p95": {k: sorted(v[0] for v in values)[int(0.95 * (len(values) - 1))] for k, values in samples.items()},
    }
    result["device_speedup"] = result["device_ms_median"]["serial"] / result["device_ms_median"]["overlap"]
    result["wall_speedup"] = result["wall_ms_median"]["serial"] / result["wall_ms_median"]["overlap"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["8,48,1", "8,48,8", "8,256,8", "8,512,8"])
    parser.add_argument("--trials", type=int, default=60)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    for case in args.cases:
        groups, width, batch = map(int, case.split(","))
        print(json.dumps(run_case(groups, width, batch, args.trials)), flush=True)


if __name__ == "__main__":
    main()
