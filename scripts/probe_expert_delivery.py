"""Replay one Mixtral expert using direct I/O and bounded GPU staging."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn.functional as F


ALIGNMENT = 4096
MODES = ("native-whole", "packed-whole", "serial", "pipeline", "resident")


@dataclass(frozen=True)
class Shape:
    hidden: int
    intermediate: int
    tiles: int

    @property
    def width(self):
        return self.intermediate // self.tiles

    @property
    def tile_values(self):
        return 3 * self.hidden * self.width

    @property
    def expert_bytes(self):
        return 2 * self.tile_values * self.tiles


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def pack(args):
    shape = Shape(args.hidden, args.intermediate, args.tiles)
    if min(shape.hidden, shape.intermediate, shape.tiles) < 1 or shape.intermediate % shape.tiles:
        raise ValueError("Tile count must divide the intermediate width")
    if 2 * shape.tile_values % ALIGNMENT or args.source.stat().st_size != shape.expert_bytes:
        raise ValueError("Tile bytes must be aligned and source size must match Mixtral FP16 weights")
    args.out.mkdir(parents=True)
    source = np.memmap(args.source, mode="r", dtype="<f2")
    gate, up, down = np.split(source, 3)
    gate = gate.reshape(shape.intermediate, shape.hidden)
    up = up.reshape(shape.intermediate, shape.hidden)
    down = down.reshape(shape.hidden, shape.intermediate)
    target = args.out / "packed.bin"
    packed_digest = hashlib.sha256()
    with target.open("xb") as stream:
        for start in range(0, shape.intermediate, shape.width):
            end = start + shape.width
            for part in (gate[start:end], up[start:end], down[:, start:end]):
                data = part.tobytes(order="C")
                stream.write(data)
                packed_digest.update(data)
        stream.flush()
        os.fsync(stream.fileno())
    manifest = dict(schema="micro-mixtral-tiles-v1", hidden=shape.hidden,
                    intermediate=shape.intermediate, tiles=shape.tiles,
                    native_source=str(args.source.resolve()), native_sha256=sha256(args.source),
                    packed_sha256=packed_digest.hexdigest(), alignment_bytes=ALIGNMENT)
    (args.out / "layout.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_exact(fd, mapping, length, offset):
    with memoryview(mapping)[:length] as buffer:
        count = os.preadv(fd, [buffer], offset)
    if count != length:
        raise OSError(f"Short aligned read at {offset}: got {count}, expected {length}")


def aligned_pinned(size):
    raw = torch.empty(size + ALIGNMENT - 1, dtype=torch.uint8, pin_memory=True)
    offset = (-raw.data_ptr()) % ALIGNMENT
    return raw[offset:offset + size]


def swiglu(x, flat, hidden, width):
    gate, up, down = flat.chunk(3)
    return F.linear(
        F.silu(F.linear(x, gate.view(width, hidden))) * F.linear(x, up.view(width, hidden)),
        down.view(hidden, width),
    )


class Delivery:
    def __init__(self, shape, mode, staging, prefix):
        self.shape = shape
        self.mode = mode
        self.compute = torch.cuda.current_stream()
        self.copy = torch.cuda.Stream()
        self.staging = staging
        self.prefix = prefix
        self.prefix_tiles = 0 if prefix is None else prefix.numel() // shape.tile_values
        split = mode in ("serial", "pipeline")
        self.blocks = shape.tiles - self.prefix_tiles if split else 1
        self.slots = 2 if mode == "pipeline" and self.blocks > 1 else 1
        self.size = 2 * shape.tile_values if split else shape.expert_bytes
        self.host = []
        if mode != "resident":
            for _ in range(self.slots):
                if staging == "pinned-direct":
                    self.host.append(aligned_pinned(self.size).view(torch.float16))
                else:
                    self.host.append(torch.empty(self.size // 2, dtype=torch.float16, pin_memory=True))
        self.device = [torch.empty(self.size // 2, dtype=torch.float16, device="cuda")
                       for _ in range(self.slots)]

    @property
    def host_bytes(self):
        scratch = self.size if self.staging == "mmap-copy" and self.host else 0
        return scratch + sum(slot.untyped_storage().nbytes() for slot in self.host)

    def compute_chunk(self, x, slot, accumulation):
        weights = self.device[slot]
        shape = self.shape
        if self.mode in ("native-whole", "resident"):
            return swiglu(x, weights, shape.hidden, shape.intermediate)
        return self.compute_tiles(x, weights, accumulation)

    def compute_tiles(self, x, weights, accumulation):
        shape = self.shape
        for tile in weights.split(shape.tile_values):
            accumulation.add_(swiglu(x, tile, shape.hidden, shape.width).float())
        return accumulation

    def once(self, fd, mapping, x, *, resident_prefix=None):
        prefix = self.prefix if resident_prefix is None else resident_prefix
        prefix_tiles = 0 if prefix is None else prefix.numel() // self.shape.tile_values
        blocks = self.shape.tiles - prefix_tiles if self.mode in ("serial", "pipeline") else 1
        if blocks < 1 or (resident_prefix is not None and self.mode not in ("serial", "pipeline")):
            raise ValueError("Variable prefixes require split delivery with at least one missing tile")
        events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
                  for _ in range(blocks)]
        epoch = torch.cuda.Event(enable_timing=True)
        prefix_start, prefix_done = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        accumulate = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        read_ms, stage_ms, slot_wait_ms = [], [], []
        torch.cuda.synchronize()
        start = time.perf_counter()
        epoch.record(self.compute)
        result = accumulate
        if prefix is not None:
            prefix_start.record(self.compute)
            self.compute_tiles(x, prefix, accumulate)
            prefix_done.record(self.compute)
        for block, (copy_start, ready, compute_start, done) in enumerate(events):
            slot = block % self.slots
            if self.host:
                previous_copy = events[block - self.slots][1] if block >= self.slots else None
                if self.staging == "pinned-direct" and previous_copy is not None:
                    began = time.perf_counter()
                    previous_copy.synchronize()
                    slot_wait_ms.append((time.perf_counter() - began) * 1000)
                began = time.perf_counter()
                offset = (prefix_tiles + block) * self.size
                if self.staging == "pinned-direct":
                    read_exact(fd, self.host[slot].view(torch.uint8).numpy(), self.size, offset)
                else:
                    read_exact(fd, mapping, self.size, offset)
                read_ms.append((time.perf_counter() - began) * 1000)
                if self.staging == "mmap-copy":
                    if previous_copy is not None:
                        began = time.perf_counter()
                        previous_copy.synchronize()
                        slot_wait_ms.append((time.perf_counter() - began) * 1000)
                    began = time.perf_counter()
                    src = torch.frombuffer(mapping, dtype=torch.float16, count=self.size // 2)
                    self.host[slot].copy_(src)
                    del src
                    stage_ms.append((time.perf_counter() - began) * 1000)
                with torch.cuda.stream(self.copy):
                    if block >= self.slots:
                        self.copy.wait_event(events[block - self.slots][3])
                    copy_start.record(self.copy)
                    self.device[slot].copy_(self.host[slot], non_blocking=True)
                    ready.record(self.copy)
                self.compute.wait_event(ready)
            compute_start.record(self.compute)
            result = self.compute_chunk(x, slot, accumulate)
            done.record(self.compute)
            if self.mode == "serial":
                done.synchronize()
        events[-1][3].synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        metrics = dict(
            wall_ms=wall_ms, read_ms=read_ms, staging_ms=stage_ms, slot_wait_ms=slot_wait_ms,
            first_compute_ms=epoch.elapsed_time(prefix_start if prefix is not None else events[0][2]),
            first_disk_backed_compute_ms=epoch.elapsed_time(events[0][2]) if self.host else None,
            resident_prefix_compute_ms=prefix_start.elapsed_time(prefix_done) if prefix is not None else 0,
            copy_ms=[row[0].elapsed_time(row[1]) for row in events] if self.host else [],
            compute_ms=[row[2].elapsed_time(row[3]) for row in events],
            between_compute_ms=[
                previous[3].elapsed_time(current[2])
                for previous, current in zip(events, events[1:])
            ],
        )
        return result.float(), metrics


def kernel_read_bytes():
    with open("/proc/self/io", encoding="utf-8") as stream:
        return next(int(line.split(": ")[1]) for line in stream if line.startswith("read_bytes:"))


def select_inputs(args, source, shape):
    if args.input_capture is None:
        torch.manual_seed(args.seed)
        x = torch.randn(args.tokens, shape.hidden, dtype=torch.float16, device="cuda")
        return x, dict(input_source="fixed-random")
    capture = torch.load(args.input_capture, map_location="cpu", weights_only=True)
    key = re.fullmatch(r"L(\d+)_E(\d+)\.bin", source.name)
    if capture["schema"] != "micro-mixtral-prefix-v1" or key is None:
        raise ValueError("Expected a prefix capture and a native L<layer>_E<expert>.bin source")
    layer, expert = map(int, key.groups())
    if layer not in capture["activations"]:
        raise ValueError(f"Capture does not include activation layer {layer}")
    if not 0 <= args.fit_requests < len(capture["prompt_lengths"]):
        raise ValueError("Need at least one held-out captured request")
    start = sum(capture["prompt_lengths"][:args.fit_requests])
    routes = capture["routes"][layer][start:]
    chosen = (routes == expert).any(dim=1)
    available = capture["activations"][layer][start:][chosen]
    if available.ndim != 2 or available.shape[0] < args.tokens or available.shape[1] != shape.hidden:
        raise ValueError("The capture does not contain enough matching expert activations")
    x = available[:args.tokens].to(device="cuda", dtype=torch.float16)
    return x, dict(input_source="captured-mixtral", input_capture_sha256=sha256(args.input_capture),
                   fit_requests=args.fit_requests, matched_tokens=len(available))


@torch.inference_mode()
def probe(args):
    manifest = json.loads((args.layout / "layout.json").read_text(encoding="utf-8"))
    if manifest["schema"] != "micro-mixtral-tiles-v1" or manifest["alignment_bytes"] != ALIGNMENT:
        raise ValueError("Expected an aligned micro Mixtral tile layout")
    shape = Shape(*(manifest[key] for key in ("hidden", "intermediate", "tiles")))
    source = Path(manifest["native_source"])
    packed = args.layout / "packed.bin"
    path = source if args.mode in ("native-whole", "resident") else packed
    if path.stat().st_size != shape.expert_bytes or source.stat().st_size != shape.expert_bytes:
        raise ValueError("Unexpected layout size")
    if not hasattr(os, "O_DIRECT"):
        raise RuntimeError("The benchmark requires Linux O_DIRECT")
    if not 0 <= args.resident_tiles < shape.tiles or (
        args.resident_tiles and args.mode not in ("serial", "pipeline")
    ):
        raise ValueError("Resident tiles require a split delivery mode and at least one remaining tile")
    x, input_details = select_inputs(args, source, shape)
    reference_weights = torch.from_file(str(source), size=shape.expert_bytes // 2,
                                        dtype=torch.float16).to("cuda")
    reference = swiglu(x, reference_weights, shape.hidden, shape.intermediate).float()
    torch.cuda.synchronize()
    if args.mode != "resident":
        del reference_weights
        torch.cuda.empty_cache()
    prefix = None
    if args.resident_tiles:
        prefix = torch.from_file(str(packed), size=args.resident_tiles * shape.tile_values,
                                 dtype=torch.float16).to("cuda")
    delivery = Delivery(shape, args.mode, args.staging, prefix)
    if args.mode == "resident":
        delivery.device[0].copy_(reference_weights)
        del reference_weights
        torch.cuda.empty_cache()
    host_bytes = delivery.host_bytes
    gpu_bytes = delivery.size * delivery.slots + (0 if prefix is None else prefix.nbytes)
    if host_bytes > args.host_budget or gpu_bytes > args.gpu_budget:
        raise ValueError(f"Staging exceeds budget: host={host_bytes}, gpu={gpu_bytes}")

    with ExitStack() as handles:
        fd, mapping = None, None
        if delivery.host:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            handles.callback(os.close, fd)
            if args.staging == "mmap-copy":
                mapping = handles.enter_context(mmap.mmap(-1, delivery.size))
        error = 0.0
        trials = []
        for trial in range(args.warmup + args.trials):
            torch.cuda.reset_peak_memory_stats()
            bytes_before = kernel_read_bytes()
            result, metrics = delivery.once(fd, mapping, x)
            metrics["kernel_read_bytes"] = kernel_read_bytes() - bytes_before
            torch.testing.assert_close(result, reference, atol=args.atol, rtol=args.rtol)
            error = max(error, (result - reference).abs().max().item())
            if trial >= args.warmup:
                metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                trials.append(metrics)
    print(json.dumps(dict(
        schema="micro-expert-delivery-v1", mode=args.mode, dtype="float16",
        staging=args.staging,
        gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        tokens=args.tokens, seed=args.seed, source_sha256=manifest["native_sha256"],
        packed_sha256=manifest["packed_sha256"], tiles=shape.tiles, warmup=args.warmup,
        resident_tiles=args.resident_tiles,
        payload_bytes=shape.expert_bytes, explicit_host_buffers_bytes=host_bytes,
        explicit_device_weight_buffers_bytes=gpu_bytes, host_budget_bytes=args.host_budget,
        gpu_budget_bytes=args.gpu_budget, direct_io_requested=bool(delivery.host),
        effective_read_requests=delivery.blocks if delivery.host else 0,
        disk_read_bytes=delivery.size * delivery.blocks if delivery.host else 0,
        h2d_bytes=delivery.size * delivery.blocks if delivery.host else 0,
        atol=args.atol, rtol=args.rtol, max_abs_error=error, trials=trials,
        **input_details,
    )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("pack")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--hidden", type=int, default=4096)
    prepare.add_argument("--intermediate", type=int, default=14336)
    prepare.add_argument("--tiles", type=int, default=4)
    run = sub.add_parser("probe")
    run.add_argument("--layout", type=Path, required=True)
    run.add_argument("--mode", choices=MODES, required=True)
    run.add_argument("--staging", choices=("mmap-copy", "pinned-direct"), default="mmap-copy")
    run.add_argument("--resident-tiles", type=int, default=0)
    run.add_argument("--input-capture", type=Path)
    run.add_argument("--fit-requests", type=int, default=0)
    run.add_argument("--tokens", type=int, default=1)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--trials", type=int, default=8)
    run.add_argument("--seed", type=int, default=71)
    run.add_argument("--host-budget", type=int, default=768 * 1024 ** 2)
    run.add_argument("--gpu-budget", type=int, default=384 * 1024 ** 2)
    run.add_argument("--atol", type=float, default=0.002)
    run.add_argument("--rtol", type=float, default=0.02)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args)
    else:
        if min(args.tokens, args.trials, args.host_budget, args.gpu_budget) < 1 or args.warmup < 0:
            parser.error("Positive token count, trials and budgets are required")
        probe(args)


if __name__ == "__main__":
    main()
