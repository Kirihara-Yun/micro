"""Select routed matrices from a GPU hot set or mapped pinned host bank."""

from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _extension():
    return load(
        name="micro_mapped_hot_v8",
        sources=[str(Path(__file__).with_name("mapped_hot_extension.cu"))],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=["-lcublas"],
        verbose=False,
    )


def select_mapped_hot(bank, ids, stage, hot, slots, *, dedup=False, compact=False,
                      small_batch=False, staging=None, cold_only=False):
    return _extension().select_mapped_hot(
        bank, ids.contiguous(), stage, hot, slots, dedup, compact, small_batch, staging, cold_only,
    )


def select_indirect(bank, ids, stage, hot, slots, staging):
    return _extension().select_indirect(bank, ids.contiguous(), stage, hot, slots, staging)


def project_indirect(hidden, weights):
    return _extension().project_indirect(hidden.contiguous(), weights)
