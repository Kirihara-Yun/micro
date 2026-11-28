"""Measure CPU execution versus pinned-weight transfer on captured expert inputs."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from probe_expert_delivery import kernel_read_bytes, sha256, swiglu


def measure(fn, synchronize, warmups, trials):
    for _ in range(warmups):
        fn()
    synchronize()
    samples = []
    for _ in range(trials):
        start = perf_counter()
        output = fn()
        synchronize()
        samples.append((perf_counter()-start)*1000)
    return output.cpu(), samples


@torch.inference_mode()
def run(args):
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    split = sum(capture["prompt_lengths"][:args.fit_requests])
    selected = (capture["routes"][args.layer][split:] == args.expert).any(dim=1)
    hidden = capture["activations"][args.layer][split:][selected].to(torch.float16)
    if hidden.ndim != 2 or len(hidden) < max(args.batches):
        raise ValueError("Capture lacks sufficient held-out rows for the selected expert")
    width, intermediate = hidden.shape[1], args.intermediate
    values = 3*width*intermediate
    if args.weights.stat().st_size != values*2:
        raise ValueError("Expected a native FP16 expert with matching dimensions")
    weights = torch.from_file(str(args.weights), size=values, dtype=torch.float16).clone()
    torch.set_num_threads(min(args.threads))
    wanted = hidden[:max(args.batches)]
    reference_weights = weights.float()
    reference = swiglu(wanted.float(), reference_weights, width, intermediate)
    del reference_weights
    rows = []

    def record(method, threads, batch, fn, synchronize):
        before = kernel_read_bytes()
        result, samples = measure(fn, synchronize, args.warmups, args.trials)
        reads = kernel_read_bytes()-before
        delta = result.float()-reference[:batch]
        if not torch.isfinite(result).all():
            raise RuntimeError("Nonfinite expert output")
        rows.append(dict(method=method, threads=threads, batch=batch, ms=samples, kernel_read_bytes=reads,
                         max_abs_error=delta.abs().max().item(),
                         relative_l2=(delta.norm()/reference[:batch].norm().clamp_min(1e-8)).item()))

    if args.device == "cpu":
        for threads in args.threads:
            torch.set_num_threads(threads)
            for batch in args.batches:
                x = wanted[:batch]
                record("cpu_resident_fp16", threads, batch,
                       lambda: swiglu(x, weights, width, intermediate), lambda: None)
    else:
        host = weights.pin_memory()
        gpu = host.to("cuda")
        for batch in args.batches:
            x = wanted[:batch].to("cuda")

            def dma_compute():
                live = host.to("cuda", non_blocking=True)
                return swiglu(x, live, width, intermediate)

            record("gpu_resident_fp16", None, batch, lambda: swiglu(x, gpu, width, intermediate),
                   torch.cuda.synchronize)
            record("h2d_pinned_then_gpu_fp16", None, batch, dma_compute, torch.cuda.synchronize)
    return dict(schema="micro-expert-compute-crossover-v1", device=args.device,
                device_name=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                torch_version=torch.__version__, allowed_cpus=len(os.sched_getaffinity(0)),
                weight_sha256=sha256(args.weights), capture_sha256=sha256(args.capture),
                layer=args.layer, expert=args.expert, payload_bytes=values*2,
                warmups=args.warmups, trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--expert", type=int, default=3)
    parser.add_argument("--fit-requests", type=int, default=10)
    parser.add_argument("--intermediate", type=int, default=14336)
    parser.add_argument("--threads", type=int, nargs="+", default=(1, 4, 8))
    parser.add_argument("--batches", type=int, nargs="+", default=(1, 4, 8))
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()
    if min(args.intermediate, args.trials, *args.threads, *args.batches) < 1 or args.warmups < 0:
        parser.error("Require positive sizes and trials and nonnegative warmup")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
