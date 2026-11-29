// Compare CPU gather + H2D with GPU-indexed reads from mapped pinned memory.
// This is a standalone delivery probe; routing and FFN compute are excluded.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(2); \
} } while (0)

__global__ void gather_mapped(const uint4* bank, const int* ids, uint4* output,
                              int stages, int batch, int groups, int candidates,
                              int vectors_per_block) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = stages * batch * groups * vectors_per_block;
  if (idx >= total) return;
  int vec = idx % vectors_per_block;
  int selected_block = idx / vectors_per_block;
  int group = selected_block % groups;
  int stage = selected_block / (batch * groups);
  int candidate = ids[selected_block];
  int bank_block = (stage * groups + group) * candidates + candidate;
  output[idx] = bank[bank_block * vectors_per_block + vec];
}

int main(int argc, char** argv) {
  int width = argc > 1 ? atoi(argv[1]) : 192;
  int batch = argc > 2 ? atoi(argv[2]) : 8;
  int candidates = argc > 3 ? atoi(argv[3]) : 256;
  int trials = argc > 4 ? atoi(argv[4]) : 60;
  const int stages = 2, groups = 8;
  if (width <= 0 || width % 8 || batch <= 0 || candidates <= 0 || trials < 2) return 1;
  size_t block_bytes = size_t(width) * width * 2;
  size_t bank_bytes = size_t(stages) * groups * candidates * block_bytes;
  size_t selected_blocks = size_t(stages) * batch * groups;
  size_t selected_bytes = selected_blocks * block_bytes;
  int vectors_per_block = int(block_bytes / sizeof(uint4));

  void *bank_host, *bank_device_alias, *staging;
  CHECK(cudaHostAlloc(&bank_host, bank_bytes, cudaHostAllocMapped));
  CHECK(cudaHostGetDevicePointer(&bank_device_alias, bank_host, 0));
  CHECK(cudaHostAlloc(&staging, selected_bytes, cudaHostAllocDefault));
  auto* bank_values = reinterpret_cast<unsigned short*>(bank_host);
  for (size_t i = 0; i < bank_bytes / 2; ++i) bank_values[i] = (unsigned short)((i * 17) & 65535);
  void *out_cpu, *out_gpu;
  int* ids_device;
  CHECK(cudaMalloc(&out_cpu, selected_bytes));
  CHECK(cudaMalloc(&out_gpu, selected_bytes));
  CHECK(cudaMalloc(&ids_device, trials * selected_blocks * sizeof(int)));
  std::mt19937 rng(20261129);
  std::uniform_int_distribution<int> dist(0, candidates - 1);
  std::vector<int> ids(trials * selected_blocks);
  for (int& id : ids) id = dist(rng);
  CHECK(cudaMemcpy(ids_device, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t begin, end;
  CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end));
  std::vector<float> cpu_ms, gpu_ms;
  for (int t = 0; t < trials; ++t) {
    const int* route = ids.data() + t * selected_blocks;
    auto cpu_start = std::chrono::steady_clock::now();
    for (size_t b = 0; b < selected_blocks; ++b) {
      int group = int(b % groups), stage = int(b / (batch * groups));
      size_t source_block = (size_t(stage) * groups + group) * candidates + route[b];
      memcpy(static_cast<char*>(staging) + b * block_bytes,
             static_cast<char*>(bank_host) + source_block * block_bytes, block_bytes);
    }
    CHECK(cudaMemcpyAsync(out_cpu, staging, selected_bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaStreamSynchronize(stream));
    auto cpu_end = std::chrono::steady_clock::now();
    if (t >= 5) cpu_ms.push_back(std::chrono::duration<float, std::milli>(cpu_end - cpu_start).count());

    auto gpu_start = std::chrono::steady_clock::now();
    CHECK(cudaEventRecord(begin, stream));
    int total_vectors = int(selected_bytes / sizeof(uint4));
    gather_mapped<<<(total_vectors + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(bank_device_alias), ids_device + t * selected_blocks,
        reinterpret_cast<uint4*>(out_gpu), stages, batch, groups, candidates,
        vectors_per_block);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(end, stream));
    CHECK(cudaEventSynchronize(end));
    auto gpu_end = std::chrono::steady_clock::now();
    if (t >= 5) gpu_ms.push_back(std::chrono::duration<float, std::milli>(gpu_end - gpu_start).count());

    if (t == trials - 1) {
      std::vector<unsigned char> cpu_out(selected_bytes), gpu_out(selected_bytes);
      CHECK(cudaMemcpy(cpu_out.data(), out_cpu, selected_bytes, cudaMemcpyDeviceToHost));
      CHECK(cudaMemcpy(gpu_out.data(), out_gpu, selected_bytes, cudaMemcpyDeviceToHost));
      if (cpu_out != gpu_out) { fprintf(stderr, "output mismatch\n"); return 3; }
    }
  }
  auto med = [](std::vector<float>& values) {
    std::sort(values.begin(), values.end()); return values[values.size() / 2];
  };
  printf("{\"width\":%d,\"batch\":%d,\"candidates\":%d,\"bank_bytes\":%zu,"
         "\"selected_bytes\":%zu,\"trials\":%d,\"cpu_gather_h2d_wall_ms\":%.6f,"
         "\"gpu_mapped_wall_ms\":%.6f,\"speedup\":%.6f,\"equal\":true}\n",
         width, batch, candidates, bank_bytes, selected_bytes, trials,
         med(cpu_ms), med(gpu_ms), med(cpu_ms) / med(gpu_ms));
  CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end));
  fprintf(stderr, "cleanup: events\n");
  CHECK(cudaStreamDestroy(stream));
  fprintf(stderr, "cleanup: stream\n");
  CHECK(cudaFree(out_cpu)); CHECK(cudaFree(out_gpu)); CHECK(cudaFree(ids_device));
  fprintf(stderr, "cleanup: device\n");
  CHECK(cudaFreeHost(staging)); CHECK(cudaFreeHost(bank_host));
  fprintf(stderr, "cleanup: host\n");
  return 0;
}
