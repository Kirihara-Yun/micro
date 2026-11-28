"""Compare the native DAC FP16 store with an aligned pinned-read adapter."""

import argparse
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time

import torch

from dac_pinned_store import direct_load, load_pinned
from probe_expert_delivery import kernel_read_bytes, sha256


def timed_delivery(fetch, x):
    torch.cuda.synchronize()
    before = kernel_read_bytes()
    start = time.perf_counter()
    source = fetch()
    after_read = time.perf_counter()
    if not all(weight.is_pinned() for weight in (source.w1, source.w3, source.w2)):
        raise RuntimeError("Expert weights must enter GPU delivery from pinned memory")
    expert = source.to("cuda", non_blocking=True)
    output = expert(x)
    torch.cuda.synchronize()
    finished = time.perf_counter()
    distinct_storage = {weight.untyped_storage().data_ptr(): weight.untyped_storage().nbytes()
                        for weight in (source.w1, source.w3, source.w2)}
    return output, dict(
        host_load_ms=(after_read - start) * 1000,
        complete_ms=(finished - start) * 1000,
        kernel_read_bytes=kernel_read_bytes() - before,
        return_pinned_bytes=sum(distinct_storage.values()),
    )


@torch.inference_mode()
def run(args):
    root = args.mecc_root.resolve()
    e2e = root / "mecc_package" / "e2e"
    source_path = e2e / "tiered_engine.py"
    if not source_path.is_file() or not args.store_root.is_dir() or not hasattr(os, "O_DIRECT"):
        raise ValueError("Expected a native DAC checkout, an existing FP16 store and Linux")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    sys.path.insert(0, str(e2e))
    from tiered_engine import ExpertWeights, SSDExpertStore

    uid = (args.layer, args.expert)
    store = SSDExpertStore(str(args.store_root), args.hidden, args.intermediate, dtype=torch.float16)
    path = Path(store.path(uid))
    if not store.has(uid):
        raise ValueError(f"Missing matching source expert {path}")
    methods = {
        "pinned_direct": lambda: direct_load(path, store.shapes, ExpertWeights),
    }
    if args.warm_buffered:
        methods["dac_buffered_warm"] = lambda: store.load_to_cpu(uid, cold=False).pin()
        methods["dac_buffered_pinned_warm"] = lambda: load_pinned(
            path, store.shapes, ExpertWeights, direct=False, drop_cache=False
        )
        # Populate ordinary file cache outside the timed region.
        store.load_to_cpu(uid, cold=False)
    else:
        methods["dac_native"] = lambda: store.load_to_cpu(uid, cold=True).pin()
        if args.isolate_staging:
            methods["dac_buffered_pinned"] = lambda: load_pinned(
                path, store.shapes, ExpertWeights, direct=False
            )
    torch.manual_seed(args.seed)
    x = torch.randn((args.tokens, args.hidden), dtype=torch.float16, device="cuda")
    rng = Random(args.seed)
    reference = None
    trials = []
    for i in range(args.rounds + args.warmup):
        order = list(methods)
        rng.shuffle(order)
        for method in order:
            output, metrics = timed_delivery(methods[method], x)
            if reference is None:
                reference = output
            torch.testing.assert_close(output, reference, rtol=0, atol=0)
            if i >= args.warmup:
                trials.append(dict(round=i - args.warmup + 1, method=method, **metrics))
    return dict(
        schema="micro-dac-pinned-store-v1", dac_revision=revision,
        store_source_sha256=sha256(source_path), weight_sha256=sha256(path), layer=args.layer,
        expert=args.expert, dtype="float16", tokens=args.tokens, payload_bytes=store.total_bytes,
        seed=args.seed, bitwise_same_output=True, trials=trials,
        warm_buffered=args.warm_buffered,
        scope="single-expert API replay; no resident cache or end-to-end model",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mecc-root", type=Path, required=True)
    parser.add_argument("--store-root", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--expert", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=14336)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=8)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--warm-buffered", action="store_true",
                          help="Use an unconstrained, prewarmed OS file cache in the buffered control")
    controls.add_argument("--isolate-staging", action="store_true",
                          help="Also measure a buffered cold read into the same aligned pinned tensor")
    args = parser.parse_args()
    if min(args.hidden, args.intermediate, args.tokens, args.rounds) < 1 or args.warmup < 0:
        parser.error("Positive tensor and benchmark dimensions are required")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
