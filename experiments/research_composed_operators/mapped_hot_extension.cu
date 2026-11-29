#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__global__ void pull_hot_bf16(const uint4* bank, const int64_t* ids,
                              const uint4* hot, const int32_t* slots, uint4* out,
                              int tokens, int groups, int candidates, int vectors, int stage) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = tokens * groups * vectors;
  if (index >= total) return;
  int block = index / vectors;
  int group = block % groups;
  int choice = (int)ids[block];
  int key = (stage * groups + group) * candidates + choice;
  int slot = slots[key];
  const uint4* source = slot >= 0 ? hot + slot * vectors : bank + key * vectors;
  out[index] = source[index % vectors];
}

torch::Tensor select_mapped_hot(torch::Tensor bank, torch::Tensor ids, int64_t stage,
                                torch::Tensor hot, torch::Tensor slots) {
  TORCH_CHECK(bank.device().is_cpu() && bank.is_pinned(), "bank must be pinned CPU memory");
  TORCH_CHECK(bank.scalar_type() == torch::kBFloat16 && bank.is_contiguous(), "BF16 contiguous bank required");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt64 && ids.is_contiguous(), "CUDA int64 indices required");
  TORCH_CHECK(hot.is_cuda() && hot.scalar_type() == torch::kBFloat16 && hot.is_contiguous(), "CUDA BF16 hot bank required");
  TORCH_CHECK(slots.is_cuda() && slots.scalar_type() == torch::kInt32 && slots.is_contiguous(), "CUDA int32 slot map required");
  TORCH_CHECK(bank.dim() == 5 && ids.dim() == 3 && hot.dim() == 3 && slots.dim() == 3,
              "expected bank [stage,group,candidate,w,w], ids [batch,seq,group], hot [slot,w,w], slots [stage,group,candidate]");
  int groups = (int)bank.size(1), candidates = (int)bank.size(2), width = (int)bank.size(3);
  TORCH_CHECK(stage >= 0 && stage < bank.size(0) && bank.size(4) == width &&
              ids.size(2) == groups && width % 8 == 0 &&
              hot.size(1) == width && hot.size(2) == width &&
              slots.size(0) == bank.size(0) && slots.size(1) == groups && slots.size(2) == candidates,
              "invalid layout");
  void* mapped = nullptr;
  auto error = cudaHostGetDevicePointer(&mapped, bank.data_ptr(), 0);
  TORCH_CHECK(error == cudaSuccess, "cudaHostGetDevicePointer: ", cudaGetErrorString(error));
  auto out = torch::empty({ids.size(0), ids.size(1), groups, width, width}, ids.options().dtype(torch::kBFloat16));
  int vectors = width * width / 8;
  int tokens = (int)(ids.size(0) * ids.size(1));
  int total = tokens * groups * vectors;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  pull_hot_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const uint4*>(mapped), ids.data_ptr<int64_t>(),
      reinterpret_cast<const uint4*>(hot.data_ptr()), slots.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out.data_ptr()), tokens, groups, candidates, vectors, (int)stage);
  error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "pull_hot_bf16: ", cudaGetErrorString(error));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select_mapped_hot", &select_mapped_hot);
}
