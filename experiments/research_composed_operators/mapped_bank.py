"""GPU-selected pull from a mapped pinned CPU candidate bank."""

from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _extension():
    return load(
        name="micro_mapped_bank_v2",
        sources=[str(Path(__file__).with_name("mapped_bank_extension.cu"))],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def select_mapped(bank, ids, stage):
    return _extension().select_mapped(bank, ids.contiguous(), stage)


def select_mapped_dedup(bank, ids, stage):
    return _extension().select_mapped_dedup(bank, ids.contiguous(), stage)
