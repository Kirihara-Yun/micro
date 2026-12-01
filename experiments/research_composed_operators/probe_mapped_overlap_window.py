"""Measure A compute versus B mapped-host pull on the same A100 path."""

import argparse
import json
import os
import statistics

import torch
from torch.nn import functional as F

from mapped_bank import select_mapped


def measure(groups, width, batch, trials):
    dim = groups * width
    bank = torch.randn(2, groups, 16, width, width, dtype=torch.bfloat16).pin_memory()
    ids = torch.randint(16, (batch, 1, groups), device="cuda")
    x = torch.randn(batch, 1, dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) / dim**0.5
    up = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) / dim**0.5
    main = torch.cuda.current_stream()
    transfer = torch.cuda.Stream()

    def run(early):
        trace = bool(os.environ.get("MICRO_NVTX"))
        if trace:
            torch.cuda.nvtx.range_push(f"mapped_{'early' if early else 'serial'}_b{batch}_w{width}")
        start = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        start.record(main)
        transfer.wait_event(start)
        with torch.cuda.stream(transfer):
            a = select_mapped(bank, ids, 0)
            a_ready = transfer.record_event()
        if early:
            with torch.cuda.stream(transfer):
                b = select_mapped(bank, ids, 1)
                b_ready = transfer.record_event()
        main.wait_event(a_ready)
        a.record_stream(main)
        h = F.silu(F.linear(x, gate)) * F.linear(x, up)
        h = torch.einsum("bsgi,bsgio->bsgo", h.unflatten(-1, (groups, width)), a)
        if not early:
            transfer.wait_stream(main)
            with torch.cuda.stream(transfer):
                b = select_mapped(bank, ids, 1)
                b_ready = transfer.record_event()
        main.wait_event(b_ready)
        b.record_stream(main)
        out = torch.einsum("bsgi,bsgio->bsgo", h, b)
        done.record(main)
        done.synchronize()
        if trace:
            torch.cuda.nvtx.range_pop()
        return out, start.elapsed_time(done)

    for _ in range(10):
        run(False)
        run(True)
    samples = {"serial": [], "early": []}
    outputs = {}
    for trial in range(trials):
        order = (False, True) if trial % 2 == 0 else (True, False)
        for early in order:
            result, ms = run(early)
            key = "early" if early else "serial"
            samples[key].append(ms)
            outputs[key] = result
    torch.testing.assert_close(outputs["serial"], outputs["early"], rtol=0, atol=0)
    return {"groups": groups, "width": width, "batch": batch,
            "selected_b_bytes": batch * groups * width * width * 2,
            "trials": trials,
            "device_ms_median": {key: statistics.median(values) for key, values in samples.items()},
            "device_ms_p95": {key: sorted(values)[int(.95 * (len(values) - 1))]
                              for key, values in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["8,256,1", "8,256,8"])
    parser.add_argument("--trials", type=int, default=60)
    args = parser.parse_args()
    for item in args.cases:
        print(json.dumps(measure(*map(int, item.split(",")), args.trials)), flush=True)


if __name__ == "__main__":
    main()
