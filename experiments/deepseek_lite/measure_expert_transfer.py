"""Measure A100 H2D cost for a full expert and a prepacked neuron subset.

The subset timing is an addressable-payload microbenchmark. It does not include
computing gate scores, returning selected indices, or training a sparse model.
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch


def bytes_of(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def subset_tensors(gate, up, down, indices):
    return gate, up.index_select(0, indices).contiguous(), down.index_select(1, indices).contiguous()


def self_test():
    gate = torch.arange(80, dtype=torch.float32).reshape(10, 8)
    up = gate.clone()
    down = torch.arange(80, dtype=torch.float32).reshape(8, 10)
    indices = torch.tensor([1, 3, 5, 7])
    g, u, d = subset_tensors(gate, up, down, indices)
    assert g.shape == (10, 8) and u.shape == (4, 8) and d.shape == (8, 4)
    assert torch.equal(u, up[indices])
    assert torch.equal(d, down[:, indices])
    assert bytes_of((g, u, d)) == (80 + 32 + 32) * 4
    print("self-test passed")


def load_weights(model_path, layer, expert):
    from safetensors import safe_open
    prefix = f"model.layers.{layer}.mlp.experts.{expert}."
    keys = {name: prefix + name + "_proj.weight" for name in ("gate", "up", "down")}
    result = {}
    for shard in sorted(Path(model_path).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name, key in keys.items():
                if key in source.keys():
                    result[name] = source.get_tensor(key)
    if result.keys() != keys.keys():
        raise RuntimeError(f"Missing expert weights: {set(keys)-set(result)}")
    if result["gate"].shape != result["up"].shape:
        raise ValueError("Unexpected gate/up shapes")
    if result["down"].shape[1] != result["gate"].shape[0]:
        raise ValueError("Unexpected down shape")
    return result["gate"], result["up"], result["down"]


def benchmark_copy(sources, warmups, repeats):
    pinned = tuple(source.contiguous().pin_memory() for source in sources)
    destinations = tuple(torch.empty_like(source, device="cuda") for source in pinned)
    stream = torch.cuda.Stream()
    event_ms = []
    wall_ms = []
    for iteration in range(warmups + repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        with torch.cuda.stream(stream):
            start.record(stream)
            for destination, source in zip(destinations, pinned):
                destination.copy_(source, non_blocking=True)
            end.record(stream)
        end.synchronize()
        if iteration >= warmups:
            event_ms.append(start.elapsed_time(end))
            wall_ms.append((time.perf_counter() - wall_start) * 1000)
    return {"bytes": bytes_of(pinned),
            "event_p50_ms": statistics.median(event_ms),
            "event_p95_ms": sorted(event_ms)[math.ceil(.95*len(event_ms))-1],
            "wall_p50_ms": statistics.median(wall_ms)}


def benchmark_pack(up, down, indices, warmups, repeats):
    values = []
    for iteration in range(warmups + repeats):
        start = time.perf_counter()
        _, u, d = subset_tensors(up, up, down, indices)
        u = u.pin_memory()
        d = d.pin_memory()
        if iteration >= warmups:
            values.append((time.perf_counter()-start)*1000)
    return {"cpu_pack_and_pin_p50_ms": statistics.median(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--ratios", type=float, nargs="*", default=[.3, .5, .7])
    parser.add_argument("--warmups", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.output:
        parser.error("--output is required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    gate, up, down = load_weights(args.model, args.layer, args.expert)
    torch.manual_seed(20261206)
    full = benchmark_copy((gate, up, down), args.warmups, args.repeats)
    print("full", json.dumps(full), flush=True)
    subsets = []
    for ratio in args.ratios:
        if not 0 < ratio <= 1:
            raise ValueError(f"Invalid ratio {ratio}")
        count = math.ceil(gate.shape[0] * ratio)
        indices = torch.randperm(gate.shape[0])[:count].sort().values
        selected = subset_tensors(gate, up, down, indices)
        copy = benchmark_copy(selected, args.warmups, args.repeats)
        pack = benchmark_pack(up, down, indices, 5, 30)
        subsets.append({"ratio": ratio, "selected_neurons": count,
                        **copy, **pack})
        print("subset", json.dumps(subsets[-1]), flush=True)
    result = {"model": args.model, "layer": args.layer, "expert": args.expert,
              "shape_gate": list(gate.shape), "shape_up": list(up.shape),
              "shape_down": list(down.shape), "dtype": str(gate.dtype),
              "warmups": args.warmups, "repeats": args.repeats,
              "gpu": torch.cuda.get_device_name(0), "full": full, "subsets": subsets,
              "meaning": "prepacked payload H2D; dynamic selection is not included"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
