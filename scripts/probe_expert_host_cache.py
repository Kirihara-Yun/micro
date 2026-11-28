"""Compare kernel and user-space expert residency inside a private memory scope."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack
import hashlib
import os
import json
import mmap
from pathlib import Path
import shutil
import time


ALIGNMENT = 4096


def process_reads():
    with open("/proc/self/io", encoding="utf-8") as stream:
        return next(int(line.split(": ")[1]) for line in stream if line.startswith("read_bytes:"))


def scope():
    group = Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    root = Path("/sys/fs/cgroup") / group
    limit = (root / "memory.max").read_text().strip()
    if limit == "max":
        raise ValueError("Start the replay in an isolated cgroup with a finite memory.max")
    return root, int(limit)


def memory(root):
    raw = (root / "memory.stat").read_text().splitlines()
    stats = dict((key, int(value)) for key, value in (line.split() for line in raw))
    return dict(anon_bytes=stats["anon"], file_bytes=stats["file"],
                working_bytes=int((root / "memory.current").read_text()),
                peak_bytes=int((root / "memory.peak").read_text()))


def prepare(args):
    args.out.mkdir(parents=True)
    for expert in range(args.experts):
        name = f"L{args.layer}_E{expert}.bin"
        source, target = args.store / name, args.out / name
        shutil.copyfile(source, target)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
            # Only the newly created private inode is advised.
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def read_data(handle, buffer):
    with memoryview(buffer) as view:
        read = os.preadv(handle, [view], 0)
    if read != len(buffer):
        raise OSError(f"Short expert read: {read}")


def sample_pages(buffer):
    # Demand-touch each page without making another full-weight copy.
    return buffer[::mmap.PAGESIZE]


def run(args):
    root, limit = scope()
    routes = json.loads(args.routes.read_text(encoding="utf-8"))
    if len(routes) < args.tokens + args.warm_tokens:
        raise ValueError("Capture is shorter than the requested trace")
    routes = routes[:args.tokens + args.warm_tokens]
    expert_files = {expert: args.store / f"L{args.layer}_E{expert}.bin"
                    for expert in range(args.experts)}
    sizes = {file.stat().st_size for file in expert_files.values()}
    if len(sizes) != 1 or any(not 0 <= expert < args.experts for token in routes for expert in token):
        raise ValueError("Invalid expert catalogue or route")
    size = sizes.pop()
    if size < 1 or size % ALIGNMENT:
        raise ValueError("Expert files must have a common aligned size")
    slots = (limit - args.reserve_bytes) // size
    if slots < 1:
        raise ValueError("The cgroup is too small to hold one delivery buffer")
    initial_memory = memory(root)
    records = []
    contents = hashlib.sha256() if args.verify_pages or args.method == "kernel_mmap" else None
    with ExitStack() as handles:
        files = {}
        flags = os.O_RDONLY | (os.O_DIRECT if args.method == "explicit_lru" else 0)
        for key, path in expert_files.items():
            fd = os.open(path, flags)
            handles.callback(os.close, fd)
            files[key] = fd
        cache = OrderedDict()
        scratch = handles.enter_context(mmap.mmap(-1, size)) if args.method == "kernel" else None
        mapped = {
            key: handles.enter_context(mmap.mmap(fd, size, access=mmap.ACCESS_READ))
            for key, fd in files.items()
        } if args.method == "kernel_mmap" else {}
        for token_index, token in enumerate(routes):
            before = process_reads()
            began = time.perf_counter()
            for key in token:
                if scratch is not None:
                    buffer = scratch
                    read_data(files[key], buffer)
                elif mapped:
                    buffer = mapped[key]
                elif key in cache:
                    cache.move_to_end(key)
                    buffer = cache[key]
                else:
                    if len(cache) >= slots:
                        _, buffer = cache.popitem(last=False)
                    else:
                        buffer = handles.enter_context(mmap.mmap(-1, size))
                    read_data(files[key], buffer)
                    cache[key] = buffer
                if contents is not None:
                    contents.update(sample_pages(buffer))
            elapsed_ms = (time.perf_counter() - began) * 1000
            if token_index >= args.warm_tokens:
                records.append(dict(token=token_index, ms=elapsed_ms,
                                    kernel_read_bytes=process_reads() - before,
                                    expert_ids=token))
        final_memory = memory(root)
    return dict(schema="micro-expert-host-cache-v1", layer=args.layer, method=args.method,
                scope="CPU-only expert payload replay in a private cgroup; no GPU forward",
                limit_bytes=limit, reserve_bytes=args.reserve_bytes,
                payload_bytes=size, explicit_slots=slots if args.method == "explicit_lru" else None,
                sampled_content_sha256=contents.hexdigest() if contents is not None else None,
                sampled_bytes_per_expert=size // mmap.PAGESIZE if contents is not None else None,
                warm_tokens=args.warm_tokens, initial_memory=initial_memory,
                final_memory=final_memory, trials=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    staging = sub.add_parser("prepare")
    replay = sub.add_parser("run")
    for command in (staging, replay):
        command.add_argument("--store", type=Path, required=True)
        command.add_argument("--layer", type=int, default=15)
        command.add_argument("--experts", type=int, default=8)
    staging.add_argument("--out", type=Path, required=True)
    replay.add_argument("--routes", type=Path, required=True)
    replay.add_argument("--method", choices=("kernel", "kernel_mmap", "explicit_lru"), required=True)
    replay.add_argument("--tokens", type=int, default=64)
    replay.add_argument("--warm-tokens", type=int, default=8)
    replay.add_argument("--reserve-bytes", type=int, default=64 * 2**20)
    replay.add_argument("--verify-pages", action="store_true",
                        help="Record a digest of one byte from each page of every expert access")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        if args.tokens < 1 or min(args.warm_tokens, args.reserve_bytes) < 0:
            parser.error("Positive replay length and nonnegative warmup and reserve are required")
        print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
