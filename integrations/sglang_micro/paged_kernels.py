"""Build the upstream Paged Experts decide and gather kernels with Torch/CUDA 12."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import torch
from torch.utils.cpp_extension import load_inline


REVISION = "cbf69f1b018d7f824db7fd2ddc3560e3f453df4a"
HEADER = "python/sglang/kernels/jit/csrc/moe/paged_experts.cuh"
RESIDENCY = "python/sglang/srt/layers/moe/paged_experts/residency.py"

CPP = """
void page(torch::Tensor routes, torch::Tensor scores, torch::Tensor step,
          torch::Tensor slot_expert, torch::Tensor expert_slot, torch::Tensor lastuse,
          torch::Tensor src, torch::Tensor dst, torch::Tensor count,
          torch::Tensor run_ids, torch::Tensor run_scores, torch::Tensor hosts,
          torch::Tensor devices, torch::Tensor row_bytes, int64_t blocks);
int64_t host_pointer(torch::Tensor host);
void precopy(torch::Tensor logits, torch::Tensor step, torch::Tensor slot_expert,
             torch::Tensor expert_slot, torch::Tensor lastuse, torch::Tensor src,
             torch::Tensor dst, torch::Tensor count, torch::Tensor last,
             torch::Tensor last_stamp, torch::Tensor stats, torch::Tensor hosts,
             torch::Tensor devices, torch::Tensor row_bytes, double margin, int64_t blocks);
"""

WRAPPERS = """
void page(torch::Tensor routes, torch::Tensor scores, torch::Tensor step,
          torch::Tensor slot_expert, torch::Tensor expert_slot, torch::Tensor lastuse,
          torch::Tensor src, torch::Tensor dst, torch::Tensor count,
          torch::Tensor run_ids, torch::Tensor run_scores, torch::Tensor hosts,
          torch::Tensor devices, torch::Tensor row_bytes, int64_t blocks) {
  const int T = routes.numel(), E = expert_slot.numel(), K = slot_expert.numel();
  TORCH_CHECK(T > 0 && T <= K && E > 0, "expected 0 < routed entries <= slots");
  const c10::cuda::CUDAGuard guard(routes.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = (E + 2*K + 2*T + 2) * sizeof(int32_t);
  paged_experts_decide_kernel<<<1, kDecideThreads, smem, stream>>>(
      routes.data_ptr<int32_t>(), scores.data_ptr<float>(), T, E, K,
      step.data_ptr<int32_t>(), slot_expert.data_ptr<int32_t>(),
      expert_slot.data_ptr<int32_t>(), lastuse.data_ptr<int32_t>(),
      src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), count.data_ptr<int32_t>(),
      run_ids.data_ptr<int32_t>(), run_scores.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  paged_experts_gather_kernel<<<blocks, 256, 0, stream>>>(
      hosts.data_ptr<int64_t>(), devices.data_ptr<int64_t>(), row_bytes.data_ptr<int64_t>(),
      hosts.numel(), src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), count.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t host_pointer(torch::Tensor host) {
  TORCH_CHECK(host.device().is_cpu() && host.is_pinned() && host.is_contiguous(),
              "expected contiguous pinned host weight rows");
  void* ptr = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&ptr, host.data_ptr(), 0));
  return reinterpret_cast<int64_t>(ptr);
}

void precopy(torch::Tensor logits, torch::Tensor step, torch::Tensor slot_expert,
             torch::Tensor expert_slot, torch::Tensor lastuse, torch::Tensor src,
             torch::Tensor dst, torch::Tensor count, torch::Tensor last,
             torch::Tensor last_stamp, torch::Tensor stats, torch::Tensor hosts,
             torch::Tensor devices, torch::Tensor row_bytes, double margin, int64_t blocks) {
  const int E = expert_slot.numel(), K = slot_expert.numel();
  TORCH_CHECK(E > 1 && E <= 1024 && K <= 1024 && logits.numel() == E,
              "upstream pre-copy expects one row of expert logits");
  const c10::cuda::CUDAGuard guard(logits.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  paged_experts_precopy_plan_kernel<<<1, ((E+31)/32)*32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
      1, margin, K < 3 ? K : 3, E, K, step.data_ptr<int32_t>(), slot_expert.data_ptr<int32_t>(),
      expert_slot.data_ptr<int32_t>(), lastuse.data_ptr<int32_t>(),
      src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), count.data_ptr<int32_t>(),
      last.data_ptr<int32_t>(), last_stamp.data_ptr<int32_t>(), stats.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  paged_experts_gather_kernel<<<blocks, 256, 0, stream>>>(
      hosts.data_ptr<int64_t>(), devices.data_ptr<int64_t>(), row_bytes.data_ptr<int64_t>(),
      hosts.numel(), src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), count.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def upstream_source(header):
    """Keep the kernel bodies verbatim and replace their TVM FFI launchers."""
    decide = header[header.index("constexpr int kDecideThreads"):header.index("// Pre-copy:")]
    precopy = header[header.index("__global__ void paged_experts_precopy_plan_kernel"):
                     header.index("// Calls ``op(")]
    gather = header[header.index("template <typename Op>"):
                    header.index("// Copies host row")]
    return decide + precopy + gather


@lru_cache(maxsize=1)
def upstream_residency():
    """Load the pinned host planner without importing the newer serving stack."""
    checkout = os.environ["MICRO_PAGED_SGLANG_ROOT"]
    source = subprocess.check_output(["git", "-C", checkout, "show", f"{REVISION}:{RESIDENCY}"])
    name = f"_micro_paged_residency_{REVISION[:10]}"
    module = ModuleType(name)
    sys.modules[name] = module
    try:
        exec(compile(source, f"{REVISION}:{RESIDENCY}", "exec"), module.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=1)
def extension():
    checkout = Path(os.environ["MICRO_PAGED_SGLANG_ROOT"])
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected upstream Paged Experts commit {REVISION}, got {revision}")
    source = (checkout / HEADER).read_text(encoding="utf-8")
    kernels = upstream_source(source)
    includes = """#include <ATen/cuda/CUDAContext.h>
    #include <c10/cuda/CUDAGuard.h>
    #include <c10/cuda/CUDAException.h>
    #include <climits>
    #include <cmath>
    #include <cuda_bf16.h>
    #include <cuda_runtime.h>
    // CUDA specialization of upstream warp.cuh reduce_sum(float), width 32.
    namespace sglang::device::warp {
    __device__ __forceinline__ float reduce_sum(float value) {
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
      }
      return value;
    }
    }
    """
    digest = hashlib.sha256((includes + kernels + CPP + WRAPPERS).encode()).hexdigest()[:10]
    return load_inline(name=f"micro_paged_upstream_{digest}", cpp_sources=CPP,
                       cuda_sources=includes + kernels + WRAPPERS,
                       functions=["page", "host_pointer", "precopy"], extra_cuda_cflags=["-O3"])


class DevicePages:
    """Hold host owners and device tables for the upstream single-wave kernels."""

    def __init__(self, host_tables, device_tables, blocks=256, *, upstream_host=False):
        if not host_tables or len(host_tables) != len(device_tables) or blocks < 1:
            raise ValueError("Expected paired host and device expert tables")
        self.host = tuple(host_tables)
        self.device = tuple(device_tables)
        self.blocks = blocks
        experts, slots = host_tables[0].size(0), device_tables[0].size(0)
        dev = device_tables[0].device
        sizes = []
        for host, gpu in zip(self.host, self.device):
            if (host.size(0) != experts or gpu.size(0) != slots or
                    host.shape[1:] != gpu.shape[1:] or host.dtype != gpu.dtype or
                    gpu.device != dev or not gpu.is_contiguous()):
                raise ValueError("Inconsistent expert table layout")
            row_bytes = host[0].numel() * host.element_size()
            if row_bytes % 2:
                raise ValueError("Upstream gather assumes even row sizes")
            sizes.append(row_bytes)
        self.ext = extension()
        self.host_ptrs = torch.tensor([self.ext.host_pointer(t) for t in self.host],
                                      dtype=torch.int64, device=dev)
        self.device_ptrs = torch.tensor([t.data_ptr() for t in self.device],
                                        dtype=torch.int64, device=dev)
        self.row_bytes = torch.tensor(sizes, dtype=torch.int64, device=dev)
        opts = dict(dtype=torch.int32, device=dev)
        self.step = torch.zeros(1, **opts)
        self.slot_expert = torch.full((slots,), -1, **opts)
        self.expert_slot = torch.full((experts,), -1, **opts)
        self.lastuse = torch.zeros(slots, **opts)
        self.src = torch.empty(slots, **opts)
        self.dst = torch.empty(slots, **opts)
        self.count = torch.zeros(1, **opts)
        self.last = torch.full((slots,), -1, **opts)
        self.last_stamp = torch.zeros(1, **opts)
        self.stats = torch.zeros(4, **opts)
        self.host_residency = None
        if upstream_host:
            module = upstream_residency()
            residency = module.DeviceResidency(experts, slots, dev)
            self.host_residency = residency
            self.host_policy = module.LRUPolicy(slots)
            self.step = residency.step
            self.slot_expert = residency.slot_expert
            self.expert_slot = residency.expert_slot
            self.lastuse = residency.slot_lastuse
            self.src, self.dst, self.count = residency.src, residency.dst, residency.count
            for host, gpu in zip(self.host, self.device):
                gpu.data.copy_(host[:slots], non_blocking=True)

    def host_plan(self, ids):
        counts = torch.zeros(self.expert_slot.numel() + 1, dtype=torch.int32, device=ids.device)
        indices = ids.flatten().long()
        counts.scatter_add_(0, indices, torch.ones_like(indices, dtype=counts.dtype))
        routed = self.host_residency.load_into(self.host_policy, counts)
        distinct = [expert for expert, count in enumerate(routed[:-1]) if count]
        return routed, upstream_residency().plan_waves(policy=self.host_policy, distinct=distinct)

    def host_page_in(self, loads):
        for host, gpu in zip(self.host, self.device):
            for expert, slot in loads:
                gpu.data[slot].copy_(host[expert], non_blocking=True)

    def precopy(self, logits, margin, blocks):
        self.ext.precopy(logits.contiguous(), self.step, self.slot_expert, self.expert_slot,
                         self.lastuse, self.src, self.dst, self.count, self.last,
                         self.last_stamp, self.stats, self.host_ptrs, self.device_ptrs,
                         self.row_bytes, margin, blocks)

    def prepare(self, routes, scores):
        routes = routes.to(dtype=torch.int32).contiguous()
        scores = scores.to(dtype=torch.float32).contiguous()
        if routes.shape != scores.shape or routes.device != self.step.device or scores.device != routes.device:
            raise ValueError("Routes and scores must agree in shape and device")
        run_ids = torch.empty_like(routes)
        run_scores = torch.empty_like(scores)
        self.ext.page(routes, scores, self.step, self.slot_expert, self.expert_slot,
                      self.lastuse, self.src, self.dst, self.count, run_ids, run_scores,
                      self.host_ptrs, self.device_ptrs, self.row_bytes, self.blocks)
        return run_ids, run_scores
