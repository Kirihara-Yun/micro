"""Select routed matrices from a GPU hot set or mapped pinned host bank."""

from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _extension():
    return load(
        name="micro_mapped_hot_v1",
        sources=[str(Path(__file__).with_name("mapped_hot_extension.cu"))],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def select_mapped_hot(bank, ids, stage, hot, slots):
    return _extension().select_mapped_hot(bank, ids.contiguous(), stage, hot, slots)
