"""Opt-in FP16 direct reads for the DAC whole-expert store."""

import os
from pathlib import Path

import torch

from probe_expert_delivery import ALIGNMENT, aligned_pinned, read_exact


def load_pinned(path, shape, weights_factory, *, direct, drop_cache=True):
    sizes = [height * width for height, width in shape]
    length = 2 * sum(sizes)
    if length % ALIGNMENT or path.stat().st_size != length:
        raise ValueError("The FP16 store file does not match the aligned expert geometry")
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
    pieces = storage.view(torch.float16).split(sizes)
    return weights_factory(*(piece.view(*matrix) for piece, matrix in zip(pieces, shape)))


def direct_load(path, shape, weights_factory):
    return load_pinned(path, shape, weights_factory, direct=True)


def pinned_store_type(store_type, weights_factory):
    class DirectPinnedStore(store_type):
        def _load_one(self, uid, cold=True):
            if not cold:
                return super()._load_one(uid, cold=False)
            if self.dtype != torch.float16:
                raise ValueError("Pinned direct delivery is limited to the native FP16 store")
            return direct_load(Path(self.path(uid)), self.shapes, weights_factory)

    return DirectPinnedStore
