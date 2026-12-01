#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>

__global__ void pull_bf16(const uint4* bank, const int64_t* ids, uint4* out,
                          int tokens, int groups, int candidates, int vectors, int stage) {
  int total = tokens * groups * vectors;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
       index += gridDim.x * blockDim.x) {
    int block = index / vectors;
    int group = block % groups;
    int choice = (int)ids[block];
    out[index] = bank[((stage * groups + group) * candidates + choice) * vectors
                      + index % vectors];
  }
}

// For one-token decode, the first request selecting a candidate reads it from
// mapped host memory. Later requests copy its already delivered GPU output.
__device__ __forceinline__ int first_request(const int64_t* ids, int token,
                                               int group, int groups) {
  int64_t choice = ids[token * groups + group];
  for (int previous = 0; previous < token; ++previous)
    if (ids[previous * groups + group] == choice) return previous;
  return token;
}

__global__ void pull_bf16_first(const uint4* bank, const int64_t* ids, uint4* out,
                                int tokens, int groups, int candidates, int vectors, int stage) {
  int total = tokens * groups * vectors;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
       index += gridDim.x * blockDim.x) {
    int block = index / vectors;
    int token = block / groups;
    int group = block % groups;
    if (first_request(ids, token, group, groups) != token) continue;
    int choice = (int)ids[block];
    out[index] = bank[((stage * groups + group) * candidates + choice) * vectors
                      + index % vectors];
  }
}

__global__ void fill_bf16_duplicates(const int64_t* ids, uint4* out,
                                     int tokens, int groups, int vectors) {
  int total = tokens * groups * vectors;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
       index += gridDim.x * blockDim.x) {
    int block = index / vectors;
    int token = block / groups;
    int group = block % groups;
    int first = first_request(ids, token, group, groups);
    if (first != token) out[index] = out[(first * groups + group) * vectors + index % vectors];
  }
}

torch::Tensor select_mapped_impl(torch::Tensor bank, torch::Tensor ids, int64_t stage,
                                 bool deduplicate) {
  TORCH_CHECK(bank.device().is_cpu() && bank.is_pinned(), "bank must be pinned CPU memory");
  TORCH_CHECK(bank.scalar_type() == torch::kBFloat16 && bank.is_contiguous(), "BF16 contiguous bank required");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt64 && ids.is_contiguous(), "CUDA int64 indices required");
  TORCH_CHECK(bank.dim() == 5 && ids.dim() == 3, "expected bank [stage,group,candidate,w,w] and ids [batch,seq,group]");
  int groups = (int)bank.size(1), candidates = (int)bank.size(2), width = (int)bank.size(3);
  TORCH_CHECK(stage >= 0 && stage < bank.size(0) && bank.size(4) == width &&
              ids.size(2) == groups && width % 8 == 0, "invalid layout");
  void* mapped = nullptr;
  auto error = cudaHostGetDevicePointer(&mapped, bank.data_ptr(), 0);
  TORCH_CHECK(error == cudaSuccess, "cudaHostGetDevicePointer: ", cudaGetErrorString(error));
  auto out = torch::empty({ids.size(0), ids.size(1), groups, width, width}, ids.options().dtype(torch::kBFloat16));
  int vectors = width * width / 8;
  int tokens = (int)(ids.size(0) * ids.size(1));
  int total = tokens * groups * vectors;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int blocks = (total + 255) / 256;
  if (const char* cap = std::getenv("MICRO_MAPPED_CTA_CAP")) {
    int limit = std::atoi(cap);
    if (limit > 0) blocks = std::min(blocks, limit);
  }
  if (deduplicate && ids.size(1) == 1 && tokens > 1) {
    pull_bf16_first<<<blocks, 256, 0, stream>>>(
        static_cast<const uint4*>(mapped), ids.data_ptr<int64_t>(),
        reinterpret_cast<uint4*>(out.data_ptr()), tokens, groups, candidates, vectors, (int)stage);
    error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "pull_bf16_first: ", cudaGetErrorString(error));
    fill_bf16_duplicates<<<blocks, 256, 0, stream>>>(
        ids.data_ptr<int64_t>(), reinterpret_cast<uint4*>(out.data_ptr()),
        tokens, groups, vectors);
  } else {
    pull_bf16<<<blocks, 256, 0, stream>>>(
        static_cast<const uint4*>(mapped), ids.data_ptr<int64_t>(),
        reinterpret_cast<uint4*>(out.data_ptr()), tokens, groups, candidates, vectors, (int)stage);
  }
  error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "mapped pull: ", cudaGetErrorString(error));
  return out;
}

torch::Tensor select_mapped(torch::Tensor bank, torch::Tensor ids, int64_t stage) {
  return select_mapped_impl(bank, ids, stage, false);
}

torch::Tensor select_mapped_dedup(torch::Tensor bank, torch::Tensor ids, int64_t stage) {
  return select_mapped_impl(bank, ids, stage, true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select_mapped", &select_mapped);
  m.def("select_mapped_dedup", &select_mapped_dedup);
}
