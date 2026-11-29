"""Check exact mapped-hot selection and measure its kernel-level size crossover."""

import argparse
import json

import torch

from mapped_bank import select_mapped
from mapped_hot import select_mapped_hot


def elapsed_ms(fn, repeats):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return sorted(samples)[len(samples) // 2]


def run(width, seq, hot_fraction, repeats):
    stages, groups, candidates, batch = 2, 4, 32, 8
    bank = torch.randn(stages, groups, candidates, width, width,
                       dtype=torch.bfloat16).pin_memory()
    hot_choices = torch.arange(8, dtype=torch.int64)
    keys = torch.tensor([(stage * groups + group) * candidates + int(choice)
                         for stage in range(stages) for group in range(groups)
                         for choice in hot_choices], dtype=torch.int64)
    slots = torch.full((stages, groups, candidates), -1, dtype=torch.int32)
    slots.flatten()[keys] = torch.arange(keys.numel(), dtype=torch.int32)
    hot = bank.reshape(-1, width, width).index_select(0, keys).cuda()
    slots = slots.cuda()
    generator = torch.Generator().manual_seed(20261130 + width + seq)
    choices = torch.randint(0, 8, (batch, seq, groups), generator=generator)
    cold = torch.randint(8, candidates, (batch, seq, groups), generator=generator)
    is_hot = torch.rand(batch, seq, groups, generator=generator) < hot_fraction
    ids = torch.where(is_hot, choices, cold).cuda()
    mapped_fn = lambda: select_mapped(bank, ids, 0)
    hot_fn = lambda: select_mapped_hot(bank, ids, 0, hot, slots)
    baseline = mapped_fn()
    actual = hot_fn()
    if not torch.equal(baseline, actual):
        raise AssertionError(f"mapped-hot mismatch at width={width}, seq={seq}")
    mapped_ms = elapsed_ms(mapped_fn, repeats)
    hot_ms = elapsed_ms(hot_fn, repeats)
    return {"width": width, "seq": seq, "requested_hot_fraction": hot_fraction,
            "actual_hot_fraction": float(is_hot.float().mean()),
            "logical_all_mapped_mib": ids.numel() * width * width * 2 / 1048576,
            "mapped_ms": mapped_ms, "mapped_hot_ms": hot_ms,
            "speedup": mapped_ms / hot_ms, "exact_equal": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[48, 96, 192, 384])
    parser.add_argument("--seqs", type=int, nargs="+", default=[1, 128])
    parser.add_argument("--hot-fractions", type=float, nargs="+", default=[0.0, 0.9, 1.0])
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if any(w <= 0 or w % 8 for w in args.widths):
        parser.error("all widths must be positive multiples of 8")
    for width in args.widths:
        for seq in args.seqs:
            for fraction in args.hot_fractions:
                print(json.dumps(run(width, seq, fraction, args.repeats)), flush=True)


if __name__ == "__main__":
    main()
