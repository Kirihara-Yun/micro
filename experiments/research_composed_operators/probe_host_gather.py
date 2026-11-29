"""Compare CPU candidate-block gathers into a pinned H2D staging buffer."""

import argparse
import json
import statistics
import time

import numpy as np
import torch


def bench(groups, width, batch, candidates, trials):
    stages = 2
    bank = torch.randn(stages, groups, candidates, width, width, dtype=torch.bfloat16)
    ids = torch.randint(candidates, (stages, batch, 1, groups))
    offsets = (
        torch.arange(stages).reshape(stages, 1, 1, 1) * groups * candidates
        + torch.arange(groups).reshape(1, 1, 1, groups) * candidates + ids
    ).reshape(-1)
    flat = bank.reshape(-1, width, width)
    pinned = torch.empty((len(offsets), width, width), dtype=bank.dtype,
                         pin_memory=torch.cuda.is_available())
    source_np = flat.view(torch.int16).numpy()
    target_np = pinned.view(torch.int16).numpy()
    indices_np = offsets.numpy()

    def torch_select():
        torch.index_select(flat, 0, offsets, out=pinned)

    def numpy_take():
        np.take(source_np, indices_np, axis=0, out=target_np)

    def numpy_copyto():
        for index, source_index in enumerate(indices_np):
            np.copyto(target_np[index], source_np[source_index])

    methods = {"torch_index_select": torch_select,
               "numpy_take": numpy_take, "numpy_copyto": numpy_copyto}
    reference = flat.index_select(0, offsets)
    results = {}
    for name, fn in methods.items():
        for _ in range(5):
            fn()
        if not torch.equal(pinned, reference):
            raise AssertionError(f"{name} selected wrong blocks")
        samples = []
        for _ in range(trials):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000)
        results[name] = statistics.median(samples)
    return dict(groups=groups, width=width, batch=batch,
                bytes=pinned.numel() * pinned.element_size(),
                trials=trials, median_ms=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["8,48,8", "8,192,8", "8,256,8"])
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    for case in args.cases:
        groups, width, batch = map(int, case.split(","))
        print(json.dumps(bench(groups, width, batch, args.candidates, args.trials)), flush=True)


if __name__ == "__main__":
    main()
