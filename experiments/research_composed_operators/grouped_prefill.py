"""Run A/B prefill over compact candidate weights with one GEMM per route."""

import torch
import triton
import triton.language as tl


@triton.jit
def _routed_gemm(h, bank, hot, slots, order, counts, starts, output, width: tl.constexpr,
                 block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
                 waves: tl.constexpr, direct_hot: tl.constexpr, all_hot: tl.constexpr):
    expert = tl.program_id(0)
    cols = tl.program_id(1) * block_n + tl.arange(0, block_n)
    first = tl.load(starts + expert)
    size = tl.load(counts + expert)
    offsets = tl.arange(0, block_m)
    k = tl.arange(0, block_k)
    matrix = bank + expert * width * width
    if direct_hot:
        slot = tl.load(slots + expert)
        if all_hot:
            matrix = hot + slot * width * width
        else:
            matrix = tl.where(slot >= 0, hot + slot * width * width, matrix)
    for tile in range(tl.program_id(2) * block_m, size, waves * block_m):
        row_offsets = tile + offsets
        valid_rows = row_offsets < size
        rows = tl.load(order + first + row_offsets, valid_rows, other=0).to(tl.int32)
        accum = tl.full((block_m, block_n), 0, dtype=tl.float32)
        for stripe in range(tl.cdiv(width, block_k)):
            depth = stripe * block_k + k
            lhs = tl.load(h + rows[:, None] * width + depth[None, :],
                          valid_rows[:, None] & (depth[None, :] < width), other=0)
            rhs = tl.load(matrix + depth[:, None] * width + cols[None, :],
                          (depth[:, None] < width) & (cols[None, :] < width), other=0)
            accum = tl.dot(lhs, rhs, accum)
        tl.store(output + rows[:, None] * width + cols[None, :], accum,
                 valid_rows[:, None] & (cols[None, :] < width))


def project_grouped(hidden, bank, routes, *, hot=None, slots=None):
    groups, width = hidden.shape[-2:]
    direct_hot = hot is not None
    all_hot = bank is None
    if (direct_hot and slots is None) or (all_hot and not direct_hot):
        raise ValueError("Provide a resident bank and slot map or a compact candidate bank")
    candidates = slots.size(1) if direct_hot else bank.size(1)
    if (not hidden.is_cuda or hidden.dtype != torch.bfloat16 or routes.shape != hidden.shape[:-1]
            or (bank is not None and (bank.dtype != hidden.dtype
                                      or bank.shape != (groups, candidates, width, width)))):
        raise ValueError("Expected matching CUDA BF16 hidden states and grouped matrices")
    if direct_hot and (hot.dtype != hidden.dtype or hot.shape[1:] != (width, width)
                       or hot.device != hidden.device or slots.shape != (groups, candidates)
                       or slots.dtype != torch.int32 or slots.device != hidden.device):
        raise ValueError("Expected BF16 resident matrices and a matching CUDA slot map")
    active = hidden.contiguous()
    keys = (routes + torch.arange(groups, device=routes.device) * candidates).flatten()
    counts = torch.zeros(groups * candidates, dtype=torch.int32, device=keys.device)
    counts.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    order = keys.argsort()
    out = torch.empty_like(active)
    block_m, block_n, block_k = 16, 64, 32
    waves = min(4, triton.cdiv(active.shape[0] * active.shape[1], block_m))
    _routed_gemm[(groups * candidates, triton.cdiv(width, block_n), waves)](
        active, hot if all_hot else bank, hot if direct_hot else bank,
        slots if direct_hot else counts, order, counts, starts, out, width,
        block_m, block_n, block_k, waves, direct_hot, all_hot, num_warps=4,
    )
    return out
