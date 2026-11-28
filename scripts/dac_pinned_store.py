"""Opt-in FP16 direct reads for the DAC whole-expert store."""

import os
from pathlib import Path

import torch

from probe_expert_delivery import ALIGNMENT, aligned_pinned, read_exact


def _expert_file(path, shape):
    sizes = [height * width for height, width in shape]
    length = 2 * sum(sizes)
    if length % ALIGNMENT or path.stat().st_size != length:
        raise ValueError("The FP16 store file does not match the aligned expert geometry")
    return sizes, length


def _weights(storage, sizes, shape, factory):
    pieces = storage.view(torch.float16).split(sizes)
    return factory(*(piece.view(*matrix) for piece, matrix in zip(pieces, shape)))


def load_pinned(path, shape, weights_factory, *, direct, drop_cache=True):
    sizes, length = _expert_file(path, shape)
    storage = aligned_pinned(length)
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    try:
        if not direct and drop_cache:
            os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)
        read_exact(fd, storage.numpy(), length, 0)
        if not direct and drop_cache:
            os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return _weights(storage, sizes, shape, weights_factory)


def resident_pages(fd, length):
    # PROT_NONE inspects the kernel's cache metadata without faulting in payload.
    from ctypes import CDLL, c_int, c_int64, c_size_t, c_ubyte, c_void_p, get_errno
    from mmap import MAP_SHARED, PAGESIZE

    libc = CDLL(None, use_errno=True)
    libc.mmap.argtypes = [c_void_p, c_size_t, c_int, c_int, c_int, c_int64]
    libc.mmap.restype = c_void_p
    libc.mincore.argtypes = [c_void_p, c_size_t, c_void_p]
    libc.munmap.argtypes = [c_void_p, c_size_t]
    start = libc.mmap(None, length, 0, MAP_SHARED, fd, 0)
    if start == c_void_p(-1).value:
        raise OSError(get_errno(), "Cannot inspect expert page residency")
    try:
        vector = (c_ubyte * ((length + PAGESIZE - 1) // PAGESIZE))()
        if libc.mincore(start, length, vector) != 0:
            raise OSError(get_errno(), "mincore failed for expert weight file")
        return bytes(value & 1 for value in vector)
    finally:
        libc.munmap(start, length)


def delivery_ranges(pages, page_size, chunk_bytes, warm_threshold):
    """Coalesce adjacent equally classified cache windows into one read."""
    if (page_size <= 0 or page_size % ALIGNMENT or chunk_bytes <= 0 or chunk_bytes % page_size
            or not 0 < warm_threshold <= 1):
        raise ValueError("Expected aligned nonempty windows and a threshold in (0,1]")
    chunk_pages = chunk_bytes // page_size
    begin, direction = 0, None
    for position in range(0, len(pages), chunk_pages):
        window = pages[position:position + chunk_pages]
        direct = window.count(1) / len(window) < warm_threshold
        if direction is not None and direct != direction:
            yield begin * page_size, position * page_size, direction
            begin = position
        direction = direct
    if direction is not None:
        yield begin * page_size, len(pages) * page_size, direction


def load_cache_aware(path, shape, weights_factory, *, chunk_bytes, warm_threshold):
    from contextlib import ExitStack
    from mmap import PAGESIZE

    sizes, length = _expert_file(path, shape)
    if length % PAGESIZE:
        raise ValueError("The adaptive reader requires a page-aligned FP16 expert file")
    storage = aligned_pinned(length)
    with ExitStack() as cleanup:
        buffered = os.open(path, os.O_RDONLY)
        cleanup.callback(os.close, buffered)
        pages = resident_pages(buffered, length)
        direct = None
        segments = 0
        direct_bytes = 0
        array = storage.numpy()
        for start, end, bypass in delivery_ranges(pages, PAGESIZE, chunk_bytes, warm_threshold):
            if bypass and direct is None:
                direct = os.open(path, os.O_RDONLY | os.O_DIRECT)
                cleanup.callback(os.close, direct)
            read_exact(direct if bypass else buffered, array[start:end], end - start, start)
            direct_bytes += end - start if bypass else 0
            segments += 1
    return _weights(storage, sizes, shape, weights_factory), dict(direct_bytes=direct_bytes, segments=segments)


def direct_load(path, shape, weights_factory):
    return load_pinned(path, shape, weights_factory, direct=True)


def pinned_store_type(store_type, weights_factory, *, delivery="pinned_direct",
                      window_bytes=8 * 2**20, warm_threshold=0.65):
    if delivery not in ("pinned_direct", "pinned_buffered", "pinned_adaptive"):
        raise ValueError("Unknown pinned expert delivery mode")

    class PinnedStore(store_type):
        def _load_one(self, uid, cold=True):
            if not cold:
                return super()._load_one(uid, cold=False)
            if self.dtype != torch.float16:
                raise ValueError("Pinned delivery is limited to the native FP16 store")
            path = Path(self.path(uid))
            if delivery == "pinned_adaptive":
                weights, _ = load_cache_aware(path, self.shapes, weights_factory,
                                              chunk_bytes=window_bytes, warm_threshold=warm_threshold)
                return weights
            return load_pinned(path, self.shapes, weights_factory, direct=delivery == "pinned_direct",
                               drop_cache=False)

    return PinnedStore
