"""Measure isolated A compute and pinned B transfer on one CUDA device."""

import argparse
import json
import statistics

import torch
from torch.nn import functional as F


def measure(groups, width, batch, trials):
    dim = groups * width
    x = torch.randn(batch, dim, device="cuda", dtype=torch.bfloat16)
    wg = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16)
    wu = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(batch, groups, width, width, device="cuda", dtype=torch.bfloat16)
    b_host = torch.randn(batch, groups, width, width, dtype=torch.bfloat16).pin_memory()
    b = torch.empty_like(a)
    samples = {"a_ms": [], "b_copy_ms": [], "serial_ms": [], "overlap_ms": []}
    copy_stream = torch.cuda.Stream()
    main_stream = torch.cuda.current_stream()

    def execute(overlap):
        start = torch.cuda.Event(enable_timing=True)
        copy_start = torch.cuda.Event(enable_timing=True)
        copy_done = torch.cuda.Event(enable_timing=True)
        a_done = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        start.record(main_stream)
        if overlap:
            copy_stream.wait_event(start)
            with torch.cuda.stream(copy_stream):
                copy_start.record(copy_stream)
                b.copy_(b_host, non_blocking=True)
                copy_done.record(copy_stream)
        h = F.silu(F.linear(x, wg)) * F.linear(x, wu)
        h = torch.einsum("bgi,bgio->bgo", h.reshape(batch, groups, width), a)
        a_done.record(main_stream)
        if overlap:
            main_stream.wait_event(copy_done)
        else:
            copy_start.record(main_stream)
            b.copy_(b_host, non_blocking=True)
            copy_done.record(main_stream)
        y = torch.einsum("bgi,bgio->bgo", h, b)
        done.record(main_stream)
        done.synchronize()
        return (float(y.float().sum()), start.elapsed_time(a_done),
                copy_start.elapsed_time(copy_done), start.elapsed_time(done))

    for _ in range(10):
        execute(False)
        execute(True)
    for trial in range(trials):
        for overlap in ((False, True) if trial % 2 == 0 else (True, False)):
            _, a_ms, copy_ms, total_ms = execute(overlap)
            if overlap:
                samples["overlap_ms"].append(total_ms)
            else:
                samples["a_ms"].append(a_ms)
                samples["b_copy_ms"].append(copy_ms)
                samples["serial_ms"].append(total_ms)
    return {"groups": groups, "width": width, "batch": batch,
            "selected_b_bytes": b_host.numel() * b_host.element_size(),
            "trials": trials,
            "median_ms": {key: statistics.median(values) for key, values in samples.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", default=["8,48,8", "8,192,8", "8,256,8"])
    p.add_argument("--trials", type=int, default=40)
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error("CUDA required")
    with torch.inference_mode():
        for case in args.cases:
            print(json.dumps(measure(*map(int, case.split(",")), args.trials)), flush=True)


if __name__ == "__main__":
    main()
