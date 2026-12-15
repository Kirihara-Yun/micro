#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <vector>

__global__ void pull_cold_indirect(const uint4* bank, const int64_t* ids, const uint4* hot,
                                   const int32_t* slots, uint4* staging, int64_t* weights,
                                   int groups, int candidates, int vectors) {
  const int entry = blockIdx.y;
  const int group = entry % groups;
  const int token = entry / groups;
  __shared__ const uint4* source;
  __shared__ bool copy;
  if (threadIdx.x == 0) {
    const int candidate = ids[entry];
    const int key = group*candidates + candidate;
    const int slot = slots[key];
    int leader = token;
    for (int earlier = 0; earlier < token; ++earlier) {
      if (ids[earlier*groups + group] == candidate) {
        leader = earlier;
        break;
      }
    }
    const uint4* target = slot >= 0 ? hot + slot*vectors : staging + (leader*groups + group)*vectors;
    if (blockIdx.x == 0) weights[entry] = reinterpret_cast<int64_t>(target);
    copy = slot < 0 && leader == token;
    source = bank + key*vectors;
  }
  __syncthreads();
  if (!copy) return;
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < vectors; i += gridDim.x*blockDim.x) {
    staging[entry*vectors + i] = source[i];
  }
}

__global__ void vector_pointers(const at::BFloat16* input, at::BFloat16* output,
                                int64_t* lhs, int64_t* rhs, int entries, int width) {
  const int entry = blockIdx.x*blockDim.x + threadIdx.x;
  if (entry < entries) {
    lhs[entry] = reinterpret_cast<int64_t>(input + entry*width);
    rhs[entry] = reinterpret_cast<int64_t>(output + entry*width);
  }
}

__global__ void pull_hot_small(const uint4* bank, const int64_t* ids,
                               const uint4* hot, const int32_t* slots, uint4* out,
                               int tokens, int groups, int candidates, int vectors) {
  const int entry = blockIdx.y;
  const int group = entry % groups;
  const int token = entry / groups;
  __shared__ unsigned selected;
  __shared__ const uint4* source;
  if (threadIdx.x == 0) {
    const int choice = ids[entry];
    unsigned users = 0;
    for (int row = 0; row < tokens; ++row) {
      if (ids[row * groups + group] == choice) users |= 1u << row;
    }
    selected = (users & ((1u << token) - 1)) ? 0 : users;
    const int key = group * candidates + choice;
    const int slot = slots[key];
    source = slot >= 0 ? hot + slot * vectors : bank + key * vectors;
  }
  __syncthreads();
  if (selected == 0) return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
       i += gridDim.x * blockDim.x) {
    const uint4 value = source[i];
    for (unsigned users = selected; users; users &= users - 1) {
      const int row = __ffs(users) - 1;
      out[(row * groups + group) * vectors + i] = value;
    }
  }
}

__global__ void mark_first(const int64_t* ids, int32_t* first, int entries,
                           int groups, int candidates) {
  int entry = blockIdx.x * blockDim.x + threadIdx.x;
  if (entry < entries) {
    int key = (entry % groups) * candidates + ids[entry];
    atomicMin(first + key, entry);
  }
}

template<bool CopyUnique>
__global__ void pull_dedup_hot(const uint4* bank, const int64_t* ids,
                               const uint4* hot, const int32_t* slots,
                               const int32_t* first, uint4* out,
                               int groups, int candidates, int vectors) {
  int entry = blockIdx.y;
  int key = (entry % groups) * candidates + ids[entry];
  int leader = first[key];
  if ((leader == entry) != CopyUnique) return;
  int slot = slots[key];
  const uint4* source = CopyUnique
      ? (slot < 0 ? bank + key * vectors : hot + slot * vectors)
      : out + leader * vectors;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
       i += gridDim.x * blockDim.x) {
    out[entry * vectors + i] = source[i];
  }
}

template <bool ColdOnly>
__global__ void pull_compact(const uint4* bank, const uint4* hot,
                             const int32_t* slots, const int32_t* first,
                             uint4* out, int entries, int vectors) {
  int key = blockIdx.y;
  if (first[key] == entries) return;
  int slot = slots[key];
  if constexpr (ColdOnly) {
    if (slot >= 0) return;
  }
  const uint4* source = slot < 0 ? bank + key * vectors : hot + slot * vectors;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
       i += gridDim.x * blockDim.x) {
    out[key * vectors + i] = source[i];
  }
}

__global__ void pull_hot_bf16(const uint4* bank, const int64_t* ids,
                              const uint4* hot, const int32_t* slots, uint4* out,
                              int tokens, int groups, int candidates, int vectors, int stage) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = tokens * groups * vectors;
  if (index >= total) return;
  int block = index / vectors;
  int group = block % groups;
  int choice = (int)ids[block];
  int physical_stage = stage >= 0 ? stage : block / groups;
  int key = (physical_stage * groups + group) * candidates + choice;
  int slot = slots[key];
  const uint4* source = slot >= 0 ? hot + slot * vectors : bank + key * vectors;
  out[index] = source[index % vectors];
}

torch::Tensor select_mapped_hot(torch::Tensor bank, torch::Tensor ids, int64_t stage,
                                torch::Tensor hot, torch::Tensor slots, bool dedup, bool compact,
                                bool small_batch, std::optional<torch::Tensor> staging, bool cold_only) {
  TORCH_CHECK(bank.device().is_cpu() && bank.is_pinned(), "bank must be pinned CPU memory");
  TORCH_CHECK(bank.scalar_type() == torch::kBFloat16 && bank.is_contiguous(), "BF16 contiguous bank required");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt64 && ids.is_contiguous(), "CUDA int64 indices required");
  TORCH_CHECK(hot.is_cuda() && hot.scalar_type() == torch::kBFloat16 && hot.is_contiguous(), "CUDA BF16 hot bank required");
  TORCH_CHECK(slots.is_cuda() && slots.scalar_type() == torch::kInt32 && slots.is_contiguous(), "CUDA int32 slot map required");
  TORCH_CHECK(bank.dim() == 5 && ids.dim() == 3 && hot.dim() == 3 && slots.dim() == 3,
              "expected bank [stage,group,candidate,w,w], ids [batch,seq,group], hot [slot,w,w], slots [stage,group,candidate]");
  int groups = (int)bank.size(1), candidates = (int)bank.size(2), width = (int)bank.size(3);
  const bool paired = stage == -1 && bank.size(0) == 2 &&
                      ids.size(0) == 2 && ids.size(1) == 1 && !dedup && !compact && !small_batch;
  TORCH_CHECK((paired || (stage >= 0 && stage < bank.size(0))) && bank.size(4) == width &&
              ids.size(2) == groups && width % 8 == 0 &&
              hot.size(1) == width && hot.size(2) == width &&
              slots.size(0) == bank.size(0) && slots.size(1) == groups && slots.size(2) == candidates,
              "invalid layout");
  TORCH_CHECK(hot.device() == ids.device() && slots.device() == ids.device(),
              "ids, hot bank and slots must share a CUDA device");
  TORCH_CHECK(!cold_only || compact, "cold-only selection requires compact staging");
  const c10::cuda::CUDAGuard guard(ids.device());
  void* mapped = nullptr;
  auto error = cudaHostGetDevicePointer(&mapped, bank.data_ptr(), 0);
  TORCH_CHECK(error == cudaSuccess, "cudaHostGetDevicePointer: ", cudaGetErrorString(error));
  auto options = ids.options().dtype(torch::kBFloat16);
  std::vector<int64_t> shape = compact ? std::vector<int64_t>{groups, candidates, width, width}
      : std::vector<int64_t>{ids.size(0), ids.size(1), groups, width, width};
  auto out = staging ? *staging : torch::empty(shape, options);
  TORCH_CHECK(out.sizes().vec() == shape && out.device() == ids.device() &&
              out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
              "invalid output staging buffer");
  int vectors = width * width / 8;
  int tokens = (int)(ids.size(0) * ids.size(1));
  int total = tokens * groups * vectors;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int entries = tokens * groups;
  if (entries == 0) return out;
  if (small_batch && dedup && !compact && tokens > 1 && tokens <= 16 && entries <= 65535) {
    const auto host = static_cast<const uint4*>(mapped) + stage * groups * candidates * vectors;
    const auto stage_slots = slots.data_ptr<int32_t>() + stage * groups * candidates;
    const dim3 grid((vectors + 1023) / 1024, entries);
    pull_hot_small<<<grid, 256, 0, stream>>>(
        host, ids.data_ptr<int64_t>(), reinterpret_cast<const uint4*>(hot.data_ptr()),
        stage_slots, reinterpret_cast<uint4*>(out.data_ptr()), tokens, groups, candidates, vectors);
  } else if (compact || (dedup && tokens > 1 && entries <= 65535)) {
    auto first = torch::full({groups * candidates}, entries, ids.options().dtype(torch::kInt32));
    mark_first<<<(entries + 255) / 256, 256, 0, stream>>>(
        ids.data_ptr<int64_t>(), first.data_ptr<int32_t>(), entries, groups, candidates);
    auto host = static_cast<const uint4*>(mapped) + stage * groups * candidates * vectors;
    auto stage_slots = slots.data_ptr<int32_t>() + stage * groups * candidates;
    auto device_bank = reinterpret_cast<const uint4*>(hot.data_ptr());
    auto dest = reinterpret_cast<uint4*>(out.data_ptr());
    if (compact) {
      TORCH_CHECK(groups * candidates <= 65535, "Too many candidate matrices");
      dim3 grid((vectors + 1023) / 1024, groups * candidates);
      if (cold_only) {
        pull_compact<true><<<grid, 256, 0, stream>>>(
            host, device_bank, stage_slots, first.data_ptr<int32_t>(), dest, entries, vectors);
      } else {
        pull_compact<false><<<grid, 256, 0, stream>>>(
            host, device_bank, stage_slots, first.data_ptr<int32_t>(), dest, entries, vectors);
      }
    } else {
      dim3 grid((vectors + 1023) / 1024, entries);
      pull_dedup_hot<true><<<grid, 256, 0, stream>>>(
          host, ids.data_ptr<int64_t>(), device_bank, stage_slots,
          first.data_ptr<int32_t>(), dest, groups, candidates, vectors);
      pull_dedup_hot<false><<<grid, 256, 0, stream>>>(
          host, ids.data_ptr<int64_t>(), device_bank, stage_slots,
          first.data_ptr<int32_t>(), dest, groups, candidates, vectors);
    }
  } else {
    pull_hot_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint4*>(mapped), ids.data_ptr<int64_t>(),
        reinterpret_cast<const uint4*>(hot.data_ptr()), slots.data_ptr<int32_t>(),
        reinterpret_cast<uint4*>(out.data_ptr()), tokens, groups, candidates, vectors, (int)stage);
  }
  error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "pull_hot_bf16: ", cudaGetErrorString(error));
  return out;
}

std::vector<torch::Tensor> select_indirect(torch::Tensor bank, torch::Tensor ids, int64_t stage,
                                          torch::Tensor hot, torch::Tensor slots,
                                          std::optional<torch::Tensor> staging) {
  TORCH_CHECK(bank.device().is_cpu() && bank.is_pinned() && bank.is_contiguous() &&
              bank.scalar_type() == torch::kBFloat16 && bank.dim() == 5,
              "expected pinned BF16 candidate bank");
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 3 && ids.is_contiguous() && ids.scalar_type() == torch::kInt64,
              "expected a contiguous CUDA route tensor");
  const int groups = bank.size(1), candidates = bank.size(2), width = bank.size(3);
  const int entries = ids.numel();
  TORCH_CHECK(ids.size(2) == groups && entries > 0 && entries <= 16*groups && entries <= 65535 &&
              bank.size(4) == width && width % 8 == 0 && stage >= 0 && stage < bank.size(0),
              "invalid small-batch route layout");
  TORCH_CHECK(hot.device() == ids.device() && hot.is_contiguous() &&
              hot.scalar_type() == torch::kBFloat16 && hot.dim() == 3 &&
              hot.size(1) == width && hot.size(2) == width &&
              slots.device() == ids.device() && slots.is_contiguous() &&
              slots.scalar_type() == torch::kInt32 && slots.sizes() == bank.sizes().slice(0, 3),
              "invalid hot bank or slot map");
  const c10::cuda::CUDAGuard guard(ids.device());
  const std::vector<int64_t> shape{ids.size(0), ids.size(1), groups, width, width};
  auto data = staging ? *staging : torch::empty(shape, hot.options());
  TORCH_CHECK(data.device() == ids.device() && data.is_contiguous() &&
              data.scalar_type() == hot.scalar_type() && data.sizes().vec() == shape,
              "invalid cold staging buffer");
  auto ptrs = torch::empty({entries}, ids.options());
  void* host = nullptr;
  AT_CUDA_CHECK(cudaHostGetDevicePointer(&host, bank.data_ptr(), 0));
  const int vectors = width*width / 8;
  const int stage_offset = stage*groups*candidates;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  pull_cold_indirect<<<dim3((vectors + 1023)/1024, entries), 256, 0, stream>>>(
      static_cast<const uint4*>(host) + stage_offset*vectors, ids.data_ptr<int64_t>(),
      reinterpret_cast<const uint4*>(hot.data_ptr()), slots.data_ptr<int32_t>() + stage_offset,
      reinterpret_cast<uint4*>(data.data_ptr()), ptrs.data_ptr<int64_t>(), groups, candidates, vectors);
  AT_CUDA_CHECK(cudaGetLastError());
  return {ptrs, data};
}

torch::Tensor project_indirect(torch::Tensor input, torch::Tensor weights) {
  TORCH_CHECK(input.is_cuda() && input.dim() == 4 && input.is_contiguous() &&
              input.scalar_type() == torch::kBFloat16 && weights.device() == input.device() &&
              weights.scalar_type() == torch::kInt64 && weights.is_contiguous(),
              "expected CUDA BF16 vectors and a device table of matrix addresses");
  const int width = input.size(-1), entries = weights.numel();
  TORCH_CHECK(width > 0 && entries > 0 && input.numel() == int64_t(width)*entries,
              "expected one matrix per input vector");
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = torch::empty_like(input);
  auto ptrs = torch::empty({2, entries}, weights.options());
  auto input_ptrs = ptrs.data_ptr<int64_t>();
  auto output_ptrs = input_ptrs + entries;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  vector_pointers<<<(entries + 127)/128, 128, 0, stream>>>(
      input.data_ptr<at::BFloat16>(), output.data_ptr<at::BFloat16>(),
      input_ptrs, output_ptrs, entries, width);
  AT_CUDA_CHECK(cudaGetLastError());
  const float alpha = 1.0f, beta = 0.0f;
  TORCH_CUDABLAS_CHECK(cublasGemmBatchedEx(
      at::cuda::getCurrentCUDABlasHandle(), CUBLAS_OP_N, CUBLAS_OP_N, width, 1, width, &alpha,
      reinterpret_cast<const void* const*>(weights.data_ptr()), CUDA_R_16BF, width,
      reinterpret_cast<const void* const*>(input_ptrs), CUDA_R_16BF, width, &beta,
      reinterpret_cast<void* const*>(output_ptrs), CUDA_R_16BF, width, entries,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select_mapped_hot", &select_mapped_hot);
  m.def("select_indirect", &select_indirect);
  m.def("project_indirect", &project_indirect);
}
