"""Losslessly encode fixed-width BF16 rows and decode fetched rows on the GPU."""

from functools import lru_cache
import numpy as np
import torch
from torch.utils.cpp_extension import load_inline


WIDTH = 256
MANTISSA_BYTES = 256
CODE_BYTES = 96
PREFIX_BYTES = 8
HEADER_BYTES = MANTISSA_BYTES + CODE_BYTES + PREFIX_BYTES + 1


def encode_rows(matrix):
    if matrix.dtype != torch.bfloat16 or matrix.ndim != 2 or matrix.size(1) != WIDTH:
        raise ValueError("Expected a BF16 matrix with 256 values per row")
    raw = matrix.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
    exp = ((raw >> 7) & 255).astype(np.uint8)
    sign_mantissa = ((raw & 127) | ((raw >> 8) & 128)).astype(np.uint8)
    ordered = np.sort(exp, axis=1)
    bases = np.empty(len(exp), np.uint8)
    columns = np.arange(WIDTH)
    for index, row in enumerate(ordered):
        span_end = np.searchsorted(row, row.astype(np.int32) + 7)
        bases[index] = row[np.argmax(span_end - columns)]
    delta = exp.astype(np.int16) - bases[:, None]
    outside = (delta < 0) | (delta >= 7)
    codes = np.where(outside, 7, delta).astype(np.uint32).reshape(-1, WIDTH // 8, 8)
    packed_codes = np.sum(codes << (np.arange(8, dtype=np.uint32)*3), axis=-1, dtype=np.uint32)
    packed = (packed_codes[..., None] >> np.array([0, 8, 16], dtype=np.uint32)).astype(np.uint8)
    prefixes = np.cumsum(outside.reshape(-1, 8, 32).sum(axis=-1), axis=-1)
    lengths = ((HEADER_BYTES + prefixes[:, -1] + 15) // 16) * 16
    offsets = np.zeros(len(exp) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    data = np.zeros(offsets[-1], dtype=np.uint8)
    for row, start in enumerate(offsets[:-1]):
        data[start:start+256] = sign_mantissa[row]
        data[start+256:start+352] = packed[row].flatten()
        data[start+353:start+360] = prefixes[row, :-1]
        data[start+360] = bases[row]
        exceptions = exp[row, outside[row]]
        data[start+361:start+361+len(exceptions)] = exceptions
    return torch.from_numpy(data), torch.from_numpy(offsets)


CPP = """
#include <optional>
torch::Tensor decode_rows(torch::Tensor packed, torch::Tensor offsets, torch::Tensor rows);
torch::Tensor raw_rows(torch::Tensor raw, torch::Tensor rows);
torch::Tensor select_rows(torch::Tensor packed, torch::Tensor offsets, torch::Tensor routes,
                          int64_t stage, torch::Tensor hot, torch::Tensor slots,
                          std::optional<torch::Tensor> staging, int64_t mode);
"""

CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <optional>
#include <vector>

__device__ __forceinline__ uint16_t decode_value(const uint8_t* encoded, int column) {
  const uint8_t* triplet = encoded + 256 + (column / 8)*3;
  const unsigned codes = triplet[0] | (unsigned(triplet[1]) << 8) |
                         (unsigned(triplet[2]) << 16);
  const int code = (codes >> ((column % 8)*3)) & 7;
  const unsigned mask = __ballot_sync(0xffffffffu, code == 7);
  int exponent = encoded[360] + code;
  if (code == 7) {
    const int lane = column & 31;
    const int rank = __popc(mask & ((1u << lane) - 1));
    exponent = encoded[361 + encoded[352 + column/32] + rank];
  }
  const uint16_t sm = encoded[column];
  return ((sm & 128) << 8) | (exponent << 7) | (sm & 127);
}

__global__ void decode_kernel(const uint8_t* data, const int64_t* offsets,
                              const int32_t* rows, uint16_t* output) {
  const int column = threadIdx.x;
  const int row = rows[blockIdx.x];
  output[blockIdx.x*256 + column] = decode_value(data + offsets[row], column);
}

template <bool Coalesced>
__global__ void select_kernel(const uint8_t* data, const int32_t* offsets,
                              const int64_t* routes, const uint16_t* hot,
                              const int32_t* slots, uint16_t* output,
                              int stage, int groups, int candidates, int tokens,
                              int total_rows, int total_bytes) {
  const int row = blockIdx.x;
  const int token = blockIdx.y / groups;
  const int group = blockIdx.y % groups;
  const int column = threadIdx.x;
  __shared__ unsigned recipients;
  __shared__ int key;
  __shared__ int slot;
  if (column == 0) {
    const int choice = routes[token*groups + group];
    unsigned mask = 0;
    for (int user = 0; user < tokens; ++user) {
      if (routes[user*groups + group] == choice) mask |= 1u << user;
    }
    recipients = (mask & ((1u << token) - 1)) ? 0 : mask;
    key = (stage*groups + group)*candidates + choice;
    slot = slots[key];
  }
  __syncthreads();
  if (!recipients) return;
  uint16_t value;
  if (slot >= 0) {
    value = hot[(slot*256 + row)*256 + column];
  } else if constexpr (Coalesced) {
    // The host representation pads each encoded row to a 16-byte boundary.
    // Read it once in vector order, then decode from shared memory.
    __shared__ uint4 payload[40];
    const int index = key*256 + row;
    const int begin = offsets[index];
    const int end = index + 1 < total_rows ? offsets[index + 1] : total_bytes;
    if (column < (end - begin)/16) {
      payload[column] = reinterpret_cast<const uint4*>(data + begin)[column];
    }
    __syncthreads();
    value = decode_value(reinterpret_cast<const uint8_t*>(payload), column);
  } else {
    value = decode_value(data + offsets[key*256 + row], column);
  }
  for (unsigned mask = recipients; mask; mask &= mask - 1) {
    const int user = __ffs(mask) - 1;
    output[((user*groups + group)*256 + row)*256 + column] = value;
  }
}

template <int Rows>
__global__ void select_warp_rows(const uint8_t* data, const int32_t* offsets,
                                 const int64_t* routes, const uint16_t* hot,
                                 const int32_t* slots, uint16_t* output,
                                 int stage, int groups, int candidates, int tokens,
                                 int total_rows, int total_bytes) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x*Rows + warp;
  const int token = blockIdx.y / groups;
  const int group = blockIdx.y % groups;
  __shared__ unsigned recipients;
  __shared__ int key;
  __shared__ int slot;
  __shared__ uint4 payload[Rows][40];
  if (threadIdx.x == 0) {
    const int choice = routes[token*groups + group];
    unsigned mask = 0;
    for (int user = 0; user < tokens; ++user) {
      if (routes[user*groups + group] == choice) mask |= 1u << user;
    }
    recipients = (mask & ((1u << token) - 1)) ? 0 : mask;
    key = (stage*groups + group)*candidates + choice;
    slot = slots[key];
  }
  __syncthreads();
  if (!recipients) return;

  if (slot < 0) {
    const int index = key*256 + row;
    const int begin = lane == 0 ? offsets[index] : 0;
    const int end = lane == 0 ? (index + 1 < total_rows ? offsets[index + 1] : total_bytes) : 0;
    const int start = __shfl_sync(0xffffffff, begin, 0);
    const int vectors = (__shfl_sync(0xffffffff, end, 0) - start)/16;
    const auto* source = reinterpret_cast<const uint4*>(data + start);
    for (int i = lane; i < vectors; i += 32) payload[warp][i] = source[i];
    __syncwarp();
  }

  for (int column = lane; column < 256; column += 32) {
    const auto* encoded = reinterpret_cast<const uint8_t*>(payload[warp]);
    const uint16_t value = slot >= 0 ? hot[(slot*256 + row)*256 + column]
                                      : decode_value(encoded, column);
    for (unsigned mask = recipients; mask; mask &= mask - 1) {
      const int user = __ffs(mask) - 1;
      output[((user*groups + group)*256 + row)*256 + column] = value;
    }
  }
}

torch::Tensor decode_rows(torch::Tensor packed, torch::Tensor offsets, torch::Tensor rows) {
  TORCH_CHECK(packed.device().is_cpu() && packed.is_pinned() && packed.is_contiguous() &&
              packed.scalar_type() == torch::kUInt8, "packed rows must be pinned host bytes");
  TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == torch::kInt32 && rows.is_contiguous() &&
              offsets.device() == rows.device() && offsets.scalar_type() == torch::kInt64 &&
              offsets.is_contiguous(), "expected CUDA row indices and CUDA offsets");
  const c10::cuda::CUDAGuard guard(rows.device());
  auto out = torch::empty({rows.numel(), 256}, rows.options().dtype(torch::kBFloat16));
  if (!rows.numel()) return out;
  void* data = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&data, packed.data_ptr(), 0));
  decode_kernel<<<rows.numel(), 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      static_cast<const uint8_t*>(data), offsets.data_ptr<int64_t>(), rows.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

__global__ void raw_kernel(const uint16_t* raw, const int32_t* rows, uint16_t* output) {
  const int row = rows[blockIdx.x];
  const int column = threadIdx.x;
  output[blockIdx.x*256 + column] = raw[row*256 + column];
}

torch::Tensor raw_rows(torch::Tensor raw, torch::Tensor rows) {
  TORCH_CHECK(raw.device().is_cpu() && raw.is_pinned() && raw.is_contiguous() &&
              raw.scalar_type() == torch::kBFloat16 && raw.dim() == 2 && raw.size(1) == 256,
              "expected pinned BF16 rows");
  TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == torch::kInt32 && rows.is_contiguous(),
              "expected CUDA row indices");
  const c10::cuda::CUDAGuard guard(rows.device());
  auto out = torch::empty({rows.numel(), 256}, rows.options().dtype(torch::kBFloat16));
  if (!rows.numel()) return out;
  void* data = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&data, raw.data_ptr(), 0));
  raw_kernel<<<rows.numel(), 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      static_cast<const uint16_t*>(data), rows.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor select_rows(torch::Tensor packed, torch::Tensor offsets, torch::Tensor routes,
                          int64_t stage, torch::Tensor hot, torch::Tensor slots,
                          std::optional<torch::Tensor> staging, int64_t mode) {
  TORCH_CHECK(packed.is_pinned() && packed.device().is_cpu() && packed.is_contiguous() &&
              packed.scalar_type() == torch::kUInt8, "expected pinned encoded bytes");
  TORCH_CHECK(routes.is_cuda() && routes.dim() == 3 && routes.is_contiguous() &&
              routes.scalar_type() == torch::kInt64 && slots.dim() == 3 && slots.is_contiguous() &&
              slots.device() == routes.device() && slots.scalar_type() == torch::kInt32,
              "invalid routed matrix layout");
  TORCH_CHECK(offsets.device() == routes.device() && offsets.is_contiguous() &&
              offsets.scalar_type() == torch::kInt32 && offsets.numel() == slots.numel()*256,
              "expected one CUDA offset per encoded row");
  TORCH_CHECK(hot.device() == routes.device() && hot.is_contiguous() &&
              hot.scalar_type() == torch::kBFloat16 && hot.dim() == 3 &&
              hot.size(1) == 256 && hot.size(2) == 256, "invalid hot weight layout");
  const int tokens = routes.size(0)*routes.size(1);
  const int groups = routes.size(2);
  TORCH_CHECK(tokens > 0 && tokens <= 16 && groups == slots.size(1) &&
              stage >= 0 && stage < slots.size(0), "expected a small routed decode batch");
  TORCH_CHECK(mode >= 0 && mode <= 2, "unknown packed delivery mode");
  const c10::cuda::CUDAGuard guard(routes.device());
  const std::vector<int64_t> shape{routes.size(0), routes.size(1), groups, 256, 256};
  auto result = staging ? *staging : torch::empty(shape, routes.options().dtype(torch::kBFloat16));
  TORCH_CHECK(result.sizes().vec() == shape && result.device() == routes.device() &&
              result.scalar_type() == torch::kBFloat16 && result.is_contiguous(),
              "invalid output staging buffer");
  void* data = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&data, packed.data_ptr(), 0));
  const auto host = static_cast<const uint8_t*>(data);
  const auto h = reinterpret_cast<const uint16_t*>(hot.data_ptr<at::BFloat16>());
  auto out = reinterpret_cast<uint16_t*>(result.data_ptr<at::BFloat16>());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid(256, tokens*groups);
  if (mode == 2) {
    constexpr int rows = 4;
    select_warp_rows<rows><<<dim3(256/rows, tokens*groups), 32*rows, 0, stream>>>(
        host, offsets.data_ptr<int32_t>(), routes.data_ptr<int64_t>(), h, slots.data_ptr<int32_t>(),
        out, stage, groups, slots.size(2), tokens, offsets.numel(), packed.numel());
  } else if (mode == 1) {
    select_kernel<true><<<grid, 256, 0, stream>>>(
        host, offsets.data_ptr<int32_t>(), routes.data_ptr<int64_t>(), h, slots.data_ptr<int32_t>(),
        out, stage, groups, slots.size(2), tokens, offsets.numel(), packed.numel());
  } else {
    select_kernel<false><<<grid, 256, 0, stream>>>(
        host, offsets.data_ptr<int32_t>(), routes.data_ptr<int64_t>(), h, slots.data_ptr<int32_t>(),
        out, stage, groups, slots.size(2), tokens, offsets.numel(), packed.numel());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}
"""


@lru_cache(maxsize=1)
def extension():
    return load_inline("micro_bf16_row_codec_v4", cpp_sources=CPP, cuda_sources=CUDA,
                       functions=["decode_rows", "raw_rows", "select_rows"], extra_cuda_cflags=["-O3"])
