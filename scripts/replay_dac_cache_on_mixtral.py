"""Replay the native DAC cache on captured Mixtral top-k expert invocations."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from dac_cache_order import CACHE_ORDERS, batch_indices, load_ordered, metered_cache_type
from dac_pinned_store import pinned_store_type
from probe_expert_delivery import kernel_read_bytes, sha256


def inputs_for(hidden, routes, batches, layer, dispatch):
    prepared = []
    for indices in batches:
        ids = [routes[i] for i in indices]
        keys = list(dict.fromkeys((layer, expert) for row in ids for expert in row))
        if dispatch == "id":
            keys.sort()
        rows = {key: torch.tensor([row for row, experts in enumerate(ids) if key[1] in experts],
                                  device=hidden.device) for key in keys}
        x = hidden[indices]
        prepared.append((x, ids, keys, rows, indices))
    return prepared


def run_method(store_type, weights_type, cache_type, method, order, args, ranked, inputs):
    if method == "pinned_direct":
        store_type = pinned_store_type(store_type, weights_type)
    first = inputs[0][0]
    store = store_type(str(args.store_root), first.size(-1), args.intermediate, dtype=torch.float16)
    if not all(store.has(uid) for uid in ranked):
        raise ValueError("Some experts are missing from the existing store")
    device = first.device
    cache = cache_type(args.layer, store, ranked, args.hbm_slots, args.host_slots, device,
                       policy="ours", cold_ssd=True)
    records = []
    outputs = []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for index, (x, ids, keys, rows, indices) in enumerate(inputs):
        accum = torch.zeros_like(x, dtype=torch.float32)
        torch.cuda.synchronize(device)
        before = kernel_read_bytes()
        before_copies = cache.h2d_experts
        start = time.perf_counter()
        for key, expert in load_ordered(cache, keys, order):
            if x.size(0) == 1:
                accum.add_(expert(x).float())
            else:
                row = rows[key]
                accum.index_add_(0, row, expert(x.index_select(0, row)).float())
        torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000
        records.append(dict(index=index, expert_ids=ids[0] if len(ids) == 1 else ids,
                            heldout_token_indices=indices, ms=elapsed,
                            h2d_experts=cache.h2d_experts-before_copies,
                            kernel_read_bytes=kernel_read_bytes() - before))
        outputs.append(accum)
    result = dict(method=method, cache_order=order, hit_summary=cache.hit_summary(), tokens=records,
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
    lengths = capture["prompt_lengths"][args.fit_requests:]
    if args.limit and args.batch_size != 1:
        raise ValueError("Use --max-batches to limit a batched replay")
    if args.limit:
        lengths = [args.limit]
    batches = batch_indices(lengths, args.batch_size, "interleaved")[::args.batch_stride]
    if args.max_batches:
        batches = batches[:args.max_batches]
    hidden = capture["activations"][args.layer][split:stop].to(device="cuda", dtype=torch.float16)
    counts = Counter(routes[:split].flatten().tolist())
    residents = sorted(range(capture["num_experts"]), key=lambda expert: (-counts[expert], expert))
    ranked = [(args.layer, expert) for expert in residents]
    observed = routes[split:stop].tolist()
    inputs = inputs_for(hidden, observed, batches, args.layer, args.dispatch)
    metered_cache = metered_cache_type(LayerExpertCache)
    records = []
    reference = None
    comparisons = list(product(args.methods, args.cache_orders))
    if args.reverse:
        comparisons.reverse()
    for method, order in comparisons:
        measurement, scores = run_method(SSDExpertStore, ExpertWeights, metered_cache, method, order,
                                         args, ranked, inputs)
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
        hbm_slots=args.hbm_slots, host_slots=args.host_slots, n_eval_tokens=sum(map(len, batches)),
        batch_size=args.batch_size, dispatch=args.dispatch, replay_batches=len(batches),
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
    parser.add_argument("--methods", nargs="+", choices=("dac_native", "pinned_direct"),
                        default=("dac_native", "pinned_direct"))
    parser.add_argument("--cache-orders", nargs="+", choices=CACHE_ORDERS, default=("native",))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batch-stride", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--dispatch", choices=("id", "route"), default="route")
    args = parser.parse_args()
    if (min(args.hbm_slots, args.host_slots, args.intermediate, args.batch_size, args.batch_stride) < 1
            or min(args.limit, args.max_batches) < 0):
        parser.error("Expected positive cache slots and valid expert dimensions")
    with redirect_stdout(sys.stderr):
        result = replay(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
