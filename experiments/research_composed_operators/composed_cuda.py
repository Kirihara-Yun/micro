"""Inference kernel that consumes the channel exchange in the second block."""

import torch
import triton
import triton.language as tl


@triton.jit
def _top1_score(logits, ids, scores, length: tl.constexpr, per_token: tl.constexpr,
                batch_stride: tl.constexpr, length_stride: tl.constexpr,
                candidates: tl.constexpr, inverse_temperature: tl.constexpr,
                block: tl.constexpr):
    row = tl.program_id(0)
    token = row // per_token
    base = ((token // length)*batch_stride + (token % length)*length_stride
            + (row % per_token)*candidates)
    columns = tl.arange(0, block)
    values = tl.load(logits + base + columns, columns < candidates, other=-float("inf"))
    if inverse_temperature != 1.0:
        values = (values.to(tl.float32) * inverse_temperature).to(logits.dtype.element_ty)
    scaled = values.to(tl.float32)
    choice = tl.argmax(scaled, axis=0, tie_break_left=True)
    peak = tl.max(scaled, axis=0)
    normalizer = tl.sum(tl.exp(scaled - peak), axis=0)
    tl.store(ids + row, choice)
    tl.store(scores + row, 1.0 / normalizer)


def top1_score(logits, temperature):
    """Read packed router logits and emit top-1 IDs and BF16 probabilities."""
    batch, length, stages, groups, candidates = logits.shape
    if (not logits.is_cuda or logits.dtype != torch.bfloat16 or not 0 < temperature
            or logits.stride()[-3:] != (groups*candidates, candidates, 1)):
        raise ValueError("Expected packed CUDA BF16 router logits and positive temperature")
    shape = (batch, length, stages, groups)
    ids = torch.empty(shape, dtype=torch.int64, device=logits.device)
    scores = torch.empty((*shape, 1), dtype=logits.dtype, device=logits.device)
    _top1_score[(ids.numel(),)](logits, ids, scores, length, stages*groups,
                              logits.stride(0), logits.stride(1), candidates,
                              1.0 / temperature, triton.next_power_of_2(candidates), num_warps=1)
    return ids, scores


@triton.jit
def _scale_exchange(hidden, score, swap, output, length: tl.constexpr,
                    width: tl.constexpr, channels: tl.constexpr, block: tl.constexpr,
                    h_batch: tl.constexpr, h_length: tl.constexpr, h_group: tl.constexpr,
                    h_channel: tl.constexpr, s_batch: tl.constexpr, s_length: tl.constexpr,
                    s_group: tl.constexpr):
    token = tl.program_id(0)
    batch = token // length
    position = token % length
    out = tl.program_id(1) * block + tl.arange(0, block)
    valid = out < channels
    source = tl.load(swap + out, valid, other=0)
    group = source // width
    channel = source % width
    value = tl.load(hidden + batch*h_batch + position*h_length + group*h_group + channel*h_channel,
                    valid, other=0).to(tl.float32)
    factor = tl.load(score + batch*s_batch + position*s_length + group*s_group,
                     valid, other=0).to(tl.float32)
    tl.store(output + token*channels + out, value * factor, valid)


def scale_exchange(hidden, score, swap):
    """Apply stage A's BF16 route score and materialize the channel permutation once."""
    batch, length, groups, width = hidden.shape
    channels = groups*width
    if (hidden.dtype != torch.bfloat16 or not hidden.is_cuda or score.dtype != hidden.dtype
            or score.shape != (batch, length, groups, 1) or score.device != hidden.device
            or swap.shape != (channels,) or swap.device != hidden.device or not swap.is_contiguous()):
        raise ValueError("Expected CUDA BF16 hidden states, route scores, and a channel permutation")
    output = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    block = 256
    _scale_exchange[(batch*length, triton.cdiv(channels, block))](
        hidden, score, swap, output, length, width, channels, block,
        *hidden.stride(), *score.stride()[:3], num_warps=4,
    )
    return output


@triton.jit
def _project_compact(hidden, weights, routes, output,
                     width: tl.constexpr, groups: tl.constexpr, candidates: tl.constexpr,
                     in_tile: tl.constexpr, out_tile: tl.constexpr):
    row = tl.program_id(0)
    group = row % groups
    candidate = tl.load(routes + row).to(tl.int32)
    i = tl.arange(0, in_tile)
    j = tl.program_id(1) * out_tile + tl.arange(0, out_tile)
    inputs = tl.load(hidden + row * width + i, i < width, other=0).to(tl.float32)
    matrix = (group * candidates + candidate) * width * width
    values = tl.load(weights + matrix + i[:, None] * width + j[None, :],
                     (i[:, None] < width) & (j[None, :] < width),
                     other=0).to(tl.float32)
    sums = tl.sum(inputs[:, None] * values, axis=0)
    tl.store(output + row * width + j, sums, j < width)


def project_compact(hidden, weights, routes):
    hidden = hidden.contiguous()
    groups, width = hidden.shape[-2:]
    output = torch.empty_like(hidden)
    tile = 32
    _project_compact[(hidden.numel() // width, triton.cdiv(width, tile))](
        hidden, weights, routes.contiguous(), output, width, groups, weights.shape[1],
        triton.next_power_of_2(width), tile, num_warps=4,
    )
    return output


@triton.jit
def _project_selected(hidden, weights, output, width: tl.constexpr,
                      in_tile: tl.constexpr, out_tile: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * out_tile + tl.arange(0, out_tile)
    depth = tl.arange(0, in_tile)
    lhs = tl.load(hidden + row * width + depth, depth < width, other=0).to(tl.float32)
    rhs = tl.load(weights + row * width * width + depth[:, None] * width + cols[None, :],
                  (depth[:, None] < width) & (cols[None, :] < width), other=0).to(tl.float32)
    values = tl.sum(lhs[:, None] * rhs, axis=0)
    tl.store(output + row * width + cols, values, cols < width)


def project_selected(hidden, weights):
    """Direct selected-matrix decode for one to four tokens in BF16."""
    if (hidden.ndim != 4 or weights.ndim != 5 or not hidden.is_cuda or
            hidden.dtype != torch.bfloat16 or weights.dtype != hidden.dtype or
            weights.device != hidden.device or weights.shape != (*hidden.shape, hidden.shape[-1]) or
            not hidden.is_contiguous() or not weights.is_contiguous()):
        raise ValueError("Expected contiguous CUDA BF16 hidden vectors and selected square matrices")
    width = hidden.shape[-1]
    if width != 256:
        raise ValueError("The selected-matrix decode kernel currently supports width 256")
    output = torch.empty_like(hidden)
    out_tile = 16 if hidden.shape[0] == 1 else 32
    _project_selected[(hidden.numel() // width, triton.cdiv(width, out_tile))](
        hidden, weights, output, width, 256, out_tile, num_warps=1)
    return output


@triton.jit
def _swiglu_projected(projected, output, width: tl.constexpr,
                      input_stride: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    channel = tl.program_id(1) * block + tl.arange(0, block)
    gate = tl.load(projected + token * input_stride + channel,
                   channel < width, other=0).to(tl.float32)
    up = tl.load(projected + token * input_stride + width + channel,
                 channel < width, other=0).to(tl.float32)
    # Match PyTorch BF16 silu followed by a separate BF16 multiplication.
    silu = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(output + token * width + channel, silu * up, channel < width)


def swiglu_projected(projected, width):
    if (projected.ndim != 3 or not projected.is_cuda or projected.dtype != torch.bfloat16 or
            projected.shape[-1] < 2*width or not projected.is_contiguous()):
        raise ValueError("Expected contiguous BF16 fused input projection")
    output = torch.empty((*projected.shape[:2], width), dtype=projected.dtype, device=projected.device)
    block = 256
    _swiglu_projected[(projected.shape[0]*projected.shape[1], triton.cdiv(width, block))](
        projected, output, width, projected.stride(1), block, num_warps=4)
    return output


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
