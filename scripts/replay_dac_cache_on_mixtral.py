"""Replay the native DAC cache on captured Mixtral top-k expert invocations."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from dac_pinned_store import pinned_store_type
from probe_expert_delivery import kernel_read_bytes, sha256


def run_method(store_type, weights_type, cache_type, method, args, ranked, hidden, routes):
    if method == "pinned_direct":
        store_type = pinned_store_type(store_type, weights_type)
    store = store_type(str(args.store_root), hidden.size(-1), args.intermediate, dtype=torch.float16)
    if not all(store.has(uid) for uid in ranked):
        raise ValueError("Some experts are missing from the existing store")
    device = hidden.device
    cache = cache_type(args.layer, store, ranked, args.hbm_slots, args.host_slots, device,
                       policy="ours", cold_ssd=True)
    records = []
    outputs = []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for index, (x, ids) in enumerate(zip(hidden.split(1), routes)):
        accum = torch.zeros_like(x, dtype=torch.float32)
        keys = [(args.layer, expert) for expert in ids]
        torch.cuda.synchronize(device)
        before = kernel_read_bytes()
        start = time.perf_counter()
        for _, expert in cache.load_experts(*keys, unordered=False):
            accum.add_(expert(x).float())
        torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000
        records.append(dict(index=index, expert_ids=ids, ms=elapsed,
                            kernel_read_bytes=kernel_read_bytes() - before))
        outputs.append(accum)
    result = dict(method=method, hit_summary=cache.hit_summary(), tokens=records,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    return result, torch.cat(outputs)


@torch.inference_mode()
def replay(args):
    root = args.mecc_root.resolve()
    e2e = root / "mecc_package" / "e2e"
    if not (e2e / "tiered_engine.py").is_file() or not args.store_root.is_dir():
        raise ValueError("Expected a DAC checkout and an existing FP16 store")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    sys.path.insert(0, str(e2e))
    from tiered_engine import ExpertWeights, LayerExpertCache, SSDExpertStore

    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    if capture["schema"] != "micro-mixtral-prefix-v1" or args.layer not in capture["activations"]:
        raise ValueError("Expected a capture containing the requested activation layer")
    if not 0 < args.fit_requests < len(capture["prompt_lengths"]):
        raise ValueError("Fit and replay need at least one complete prompt each")
    split = sum(capture["prompt_lengths"][:args.fit_requests])
    routes = capture["routes"][args.layer]
    if args.limit and args.limit > len(routes) - split:
        raise ValueError("Limit exceeds the held-out activation count")
    stop = len(routes) if args.limit == 0 else split + args.limit
    hidden = capture["activations"][args.layer][split:stop].to(device="cuda", dtype=torch.float16)
    counts = Counter(routes[:split].flatten().tolist())
    residents = sorted(range(capture["num_experts"]), key=lambda expert: (-counts[expert], expert))
    ranked = [(args.layer, expert) for expert in residents]
    observed = routes[split:stop].tolist()
    records = []
    reference = None
    for method in args.methods:
        measurement, scores = run_method(SSDExpertStore, ExpertWeights, LayerExpertCache, method,
                                         args, ranked, hidden, observed)
        if reference is None:
            reference = scores
        else:
            torch.testing.assert_close(scores, reference, rtol=0, atol=0)
        records.append(measurement)
        torch.cuda.empty_cache()
    return dict(
        schema="micro-dac-cache-replay-v1",
        scope="one native cache and one captured layer; equal sum of selected expert outputs",
        dac_revision=revision, native_engine_sha256=sha256(e2e / "tiered_engine.py"),
        capture_sha256=sha256(args.capture), layer=args.layer, fit_requests=args.fit_requests,
        hbm_slots=args.hbm_slots, host_slots=args.host_slots, n_eval_tokens=len(observed),
        rank=residents, bitwise_same_output=True, runs=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mecc-root", required=True, type=Path)
    parser.add_argument("--store-root", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--fit-requests", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="0 replays all held-out tokens")
    parser.add_argument("--hbm-slots", type=int, default=1)
    parser.add_argument("--host-slots", type=int, default=2)
    parser.add_argument("--intermediate", type=int, default=14336)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(args.hbm_slots, args.host_slots, args.intermediate) < 1 or args.limit < 0:
        parser.error("Expected positive cache slots and valid expert dimensions")
    args.methods = ["dac_native", "pinned_direct"]
    if args.reverse:
        args.methods.reverse()
    with redirect_stdout(sys.stderr):
        result = replay(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
