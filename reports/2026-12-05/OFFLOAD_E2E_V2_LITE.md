# DeepSeek-V2-Lite real-offload end-to-end check (2026-12-05)

## Setup

- One A100 80 GB; DeepSeek-V2-Lite BF16 checkpoint at `/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite`.
- Routed expert bank: 26 layers × 64 experts × 17,301,504 bytes per expert. Prototype and SGLang cache each cap routed GPU experts at 24 GiB. The KTransformers control places 55 routed experts per layer on GPU (about 23.0 GiB) and executes the rest on CPU.
- SGLang HTTP streaming: eight concurrent short prompts, 16 new tokens, three rounds per workload; `--disable-radix-cache --disable-cuda-graph --max-total-tokens 4096 --max-running-requests 32`. All four SGLang variants used the same prompt generator and request seeds. TTFT and TPOT are client-observed medians; throughput is total generated tokens divided by wall time.
- Native Hugging Face prototype: one eight-prompt batch, 16 new tokens, one warm round and one measured round; internal synchronization-based timing. Its numbers should be compared within the native table, not directly with HTTP timing.
- The other tenant's stopped Python process held 418 MiB of HBM during the second run. No other active GPU process was present when each trial began.

## Native offload prototype

Both policies execute the selected original BF16 experts on the GPU after actual pinned-CPU-to-GPU weight transfer. They produced the same output-token hash in both rounds.

| Policy | Warm-round TTFT (ms) | Measured TTFT (ms) | Measured TPOT (ms) | Measured throughput (tok/s) | Measured H2D (GB decimal) | Cache misses |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 2134.4 | 608.0 | 140.6 | 47.1 | 25.99 | 1502 |
| Frequency/LFU | 2113.7 | 345.2 | 122.1 | 58.8 | 9.65 | 558 |

The warm-cache LFU run transferred **62.8% fewer expert bytes**, reduced TPOT **13.2%**, and increased throughput **24.8%** relative to LRU. TTFT fell **43.2%**. This establishes that the H2D saving can survive complete model generation in the native prototype. It is one workload and one warm-cache repeat, not a throughput distribution.

## SGLang end-to-end engine and KTransformers control

| Workload | Engine | TTFT p50 (ms) | TPOT p50 (ms) | Throughput (tok/s) |
|---|---|---:|---:|---:|
| Diverse | SGLang full resident | 127.2 | 37.4 | 185.1 |
| Diverse | SGLang + 24 GiB LRU offload | 1320.8 | 212.1 | 27.7 |
| Diverse | SGLang + 24 GiB LFU offload | 1432.5 | 300.5 | 20.8 |
| Diverse | KTransformers CPU/GPU experts | 654.7 | 50.7 | 90.1 |
| Correlated | SGLang full resident | 119.4 | 37.4 | 186.4 |
| Correlated | SGLang + 24 GiB LRU offload | 633.2 | 94.0 | 57.9 |
| Correlated | SGLang + 24 GiB LFU offload | 751.8 | 93.8 | 57.6 |
| Correlated | KTransformers CPU/GPU experts | 161.6 | 50.6 | 138.1 |

The SGLang offload hook preserves scheduling, attention, KV cache, and HTTP request handling but replaces its fused routed-expert kernel with a Python loop over selected experts and individual PyTorch matrix multiplications. That implementation is **well behind KTransformers**. In the diverse workload, LFU reduced sampled H2D traffic from 99.34 to 68.30 GiB (31.2% over the first 3000 expert-layer calls), yet end-to-end TPOT increased. The current engine bottleneck is no longer explained by H2D bytes alone: small-matrix launch/dispatch and Python policy overhead dominate enough to erase the transfer saving. These bytes are periodic cache snapshots, not exact complete-run totals.

## Correctness and interpretation

- The native LRU and LFU greedy outputs matched exactly in both rounds.
- An opt-in SGLang layer probe compared the original fused MoE operator with the offload operator on the same BF16 weights and routes. Mean absolute output difference was `1.28e-6`; maximum absolute difference was `3.05e-5`. This validates the sampled expert calculation numerically.
- Concurrent greedy output hashes were not always identical across SGLang variants; the correlated LFU and KTransformers hashes did match full-resident SGLang. Since request scheduling and BF16 kernel shapes can change as latency changes, the differing hashes require a single-request/full-logit parity audit before claiming generation equivalence across all workloads.
- Native timing and HTTP timing are distinct measurement paths. KTransformers computes nonresident experts on CPU, while the new SGLang path moves them to GPU. The table compares the deployed systems under a matched expert-memory scale, not identical kernels.

## What this changes for the research

The model-level cache opportunity is real: in native generation, fewer H2D bytes produced lower TPOT and higher throughput with identical tokens. The current SGLang integration demonstrates true offload through a real inference engine, but its routed-expert execution must be replaced by a fused, cache-addressable grouped GEMM before the method can challenge KTransformers. The next measurement should preserve exact request routes, report whole-run per-workload H2D/compute/policy time, and compare the fused version against the same KTransformers configuration.

Raw JSON metrics and status history are in [offload_e2e_raw](offload_e2e_raw/). Full server logs are retained in the local copy of that directory. The initial engine attempt failed during oversized auto KV pool allocation after expert weights moved to CPU; the corrected run set `--max-total-tokens 4096`. The initial KTransformers attempt lacked `--kt-cpuinfer`; the corrected run used 32 CPU inference threads and two thread pools.
