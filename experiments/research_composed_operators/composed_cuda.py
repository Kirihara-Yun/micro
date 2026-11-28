"""Inference kernel that consumes the channel exchange in the second block."""

import torch
import triton
import triton.language as tl


@triton.jit
def _exchange_then_project(h, bank, route, score, swap, out,
                           groups: tl.constexpr, width: tl.constexpr,
                           candidates: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    group = tl.program_id(1)
    channel = tl.arange(0, block)
    valid = channel < width
    dtype: tl.constexpr = h.dtype.element_ty

    # Each row is one input channel of stage two, in post-exchange order.
    source = tl.load(swap + group * width + channel, valid, other=0).to(tl.int32)
    source_group = source // width
    source_channel = source % width
    first_route = token * 2 * groups + source_group
    first_expert = source_group * candidates + tl.load(route + first_route, valid, other=0).to(tl.int32)
    first_value = tl.load(h + (token * groups + source_group[:, None]) * width + channel[None, :],
                          valid[:, None] & valid[None, :], other=0).to(tl.float32)
    first_weight_offset = ((first_expert[:, None] * width + channel[None, :]) * width
                           + source_channel[:, None])
    first_weight = tl.load(bank + first_weight_offset, valid[:, None] & valid[None, :], other=0).to(tl.float32)
    first = tl.sum(first_value * first_weight, axis=1).to(dtype).to(tl.float32)
    first_score = tl.load(score + first_route, valid, other=0).to(tl.float32)
    mixed = (first * first_score).to(dtype).to(tl.float32)

    second_route = token * 2 * groups + groups + group
    second_expert = (groups + group) * candidates + tl.load(route + second_route).to(tl.int32)
    second_weight_offset = (second_expert * width + channel[:, None]) * width + channel[None, :]
    second_weight = tl.load(bank + second_weight_offset, valid[:, None] & valid[None, :], other=0).to(tl.float32)
    second = tl.sum(mixed[:, None] * second_weight, axis=0).to(dtype).to(tl.float32)
    second_score = tl.load(score + second_route).to(tl.float32)
    tl.store(out + (token * groups + group) * width + channel, second * second_score, valid)


def project_exchange(h, bank, indices, scores, permutation):
    groups, width = h.shape[-2:]
    if not h.is_cuda or width > 128 or h.shape[0] * h.shape[1] == 0:
        raise ValueError("The fused exchange kernel requires CUDA, width <= 128 and positive token count")
    tensors = (h, bank, indices, scores, permutation)
    if any(not tensor.is_contiguous() or tensor.device != h.device for tensor in tensors):
        raise ValueError("The fused exchange kernel requires contiguous operands on one device")
    out = torch.empty_like(h)
    with torch.cuda.device(h.device):
        _exchange_then_project[(h.shape[0] * h.shape[1], groups)](
            h, bank, indices, scores, permutation, out, groups, width, bank.shape[2],
            triton.next_power_of_2(width), num_warps=4,
        )
    return out
