"""Measure a static Mixtral residency plan with one shared tiled delivery path."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

import torch

from probe_expert_delivery import Delivery, Shape, kernel_read_bytes, sha256


def placement(plan, budget, mode, layers):
    if mode.startswith("global_"):
        selected = plan["global_budget_fit"][str(budget)][mode]
        if {int(layer) for layer in selected} != set(layers):
            raise ValueError("A cross-layer plan must be replayed across all fitted layers")
        if sum(map(sum, selected.values())) != len(layers) * budget:
            raise ValueError("Unequal global residence budget")
        return {layer: selected[str(layer)] for layer in layers}
    result = {}
    for layer in layers:
        key = str(layer)
        if mode == "joint_tiled_tail":
            values = plan["joint_fit"][str(budget)][mode]["resident_tiles_by_layer"][key]
        else:
            values = plan["results"][str(budget)][key][mode]["resident_tiles"]
        if sum(values) != budget:
            raise ValueError("Unequal residence budget")
        result[layer] = values
    return result


def open_layouts(stack, root, layers, experts, shape):
    handles, paths = {}, {}
    for layer in layers:
        for expert in range(experts):
            key = (layer, expert)
            layout = root / f"L{layer}_E{expert}-t{shape.tiles}"
            meta = json.loads((layout / "layout.json").read_text(encoding="utf-8"))
            path = layout / "packed.bin"
            if (
                tuple(meta[name] for name in ("hidden", "intermediate", "tiles"))
                != (shape.hidden, shape.intermediate, shape.tiles)
                or path.stat().st_size != shape.expert_bytes
            ):
                raise ValueError(f"Incompatible packed file: {path}")
            handle = os.open(path, os.O_RDONLY | os.O_DIRECT)
            stack.callback(os.close, handle)
            handles[key], paths[key] = handle, path
    return handles, paths


def run_plan(args, capture, shape, plan, handles, paths):
    keep = {key: plan[key[0]][key[1]] for key in handles}
    if any(not 0 <= count <= shape.tiles for count in keep.values()):
        raise ValueError("Invalid resident tile count")
    resident = {
        key: torch.from_file(str(paths[key]), size=count * shape.tile_values,
                             dtype=torch.float16).to("cuda")
        for key, count in keep.items() if count
    }
    device_bytes = sum(value.nbytes for value in resident.values())
    delivery = Delivery(shape, "pipeline", "pinned-direct", None)
    staging_bytes = sum(slot.nbytes for slot in delivery.device)
    start = sum(capture["prompt_lengths"][:args.fit_requests])
    stop = start + args.token_stride * args.tokens
    hidden = {layer: capture["activations"][layer][start:stop:args.token_stride].to("cuda")
              for layer in args.layers}
    selected = {layer: capture["routes"][layer][start:stop:args.token_stride].tolist()
                for layer in args.layers}
    output, trials = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for token in range(args.tokens):
        torch.cuda.synchronize()
        before = kernel_read_bytes()
        began = time.perf_counter()
        missing = 0
        for layer in args.layers:
            x = hidden[layer][token:token+1]
            for expert in selected[layer][token]:
                key = (layer, expert)
                count = keep[key]
                missing += shape.tiles - count
                if count == shape.tiles:
                    y = torch.zeros_like(x, dtype=torch.float32)
                    delivery.compute_tiles(x, resident[key], y)
                else:
                    y, _ = delivery.once(handles[key], None, x, resident_prefix=resident.get(key))
                output.append(y)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - began) * 1000
        reads = kernel_read_bytes() - before
        if reads != missing * shape.expert_bytes // shape.tiles:
            raise RuntimeError(f"Kernel reads {reads} disagree with missing tiles {missing}")
        trials.append(dict(token=token, capture_index=start + args.token_stride * token,
                           ms=elapsed_ms, missing_tiles=missing, kernel_read_bytes=reads))
    return dict(resident_bytes=device_bytes, gpu_staging_bytes=staging_bytes,
                host_staging_bytes=delivery.host_bytes,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                trials=trials), torch.cat(output)


@torch.inference_mode()
def replay(args):
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    plans = json.loads(args.plans.read_text(encoding="utf-8"))
    if "sequential" in plans:
        plans = plans["sequential"]
    if capture["schema"] != "micro-mixtral-prefix-v1":
        raise ValueError("Unexpected activation capture")
    if plans["prompts_sha256"] != capture["prompts_sha256"]:
        raise ValueError("Plans were fitted from a different capture")
    if plans["split_seed"] is not None or plans["fit_requests"] != args.fit_requests:
        raise ValueError("Physical replay requires the original order and matching fit boundary")
    if (args.tokens - 1) * args.token_stride >= sum(capture["prompt_lengths"][args.fit_requests:]):
        raise ValueError("Too few held-out tokens")
    hidden = capture["activations"][args.layers[0]].size(-1)
    shape = Shape(hidden, args.intermediate, plans["tiles_per_expert"])
    records, reference = {}, None
    order = list(reversed(args.policies)) if args.reverse else args.policies
    with ExitStack() as handles:
        files, paths = open_layouts(handles, args.layouts, args.layers, capture["num_experts"], shape)
        for policy in order:
            keep = placement(plans, args.budget_tiles, policy, args.layers)
            records[policy], results = run_plan(args, capture, shape, keep, files, paths)
            if reference is None:
                reference = results
            else:
                torch.testing.assert_close(results, reference, rtol=0, atol=0)
            torch.cuda.empty_cache()
    print(json.dumps(dict(
        schema="micro-mixtral-tile-residency-v1", device=torch.cuda.get_device_name(),
        scope="selected layers and captured expert inputs; identical GPU tile order",
        layers=args.layers, tokens=args.tokens, token_stride=args.token_stride,
        resident_tiles_per_layer=None if any(p.startswith("global_") for p in order) else args.budget_tiles,
        budget_tiles_per_layer_equivalent=args.budget_tiles,
        tile_bytes=shape.expert_bytes // shape.tiles, bitwise_same_output=True,
        capture_sha256=sha256(args.capture), plan_sha256=sha256(args.plans), trials=records,
    ), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--layouts", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 15])
    parser.add_argument("--budget-tiles", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--token-stride", type=int, default=1)
    parser.add_argument("--fit-requests", type=int, default=10)
    parser.add_argument("--intermediate", type=int, default=14336)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--policies", nargs="+", choices=("uniform", "whole_mean", "whole_tail",
                        "joint_tiled_tail", "global_whole_mean", "global_whole_tail", "global_tiled_tail"),
                        default=("whole_mean", "joint_tiled_tail", "uniform"))
    args = parser.parse_args()
    if (min(args.tokens, args.fit_requests, args.intermediate, args.token_stride) < 1
            or len(set(args.layers)) != len(args.layers) or len(set(args.policies)) != len(args.policies)):
        parser.error("Use positive trial sizes and distinct layers and policies")
    replay(args)


if __name__ == "__main__":
    main()
