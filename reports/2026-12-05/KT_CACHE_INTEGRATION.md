# Reusing KTransformers for a routed expert cache (2026-12-05)

## Implementation

The first SGLang offload prototype replaced the fused expert operator with a Python loop and was not a credible performance implementation. The new [KT cache hook](../../experiments/deepseek_lite/kt_cached_experts.py) leaves the `KTEPWrapperMethod.apply` CPU/GPU execution path, KT CPU kernel, and SGLang fused GPU MoE kernel in place. It changes only the logical expert IDs occupying KT's fixed GPU slots after the router has produced top-k IDs. The hook copies BF16 expert weights from pinned CPU masters to evicted GPU slots, then updates KT's CPU mask, CUDA mask, logical-to-slot mapping, and the pinned mask pointer held by the CPU kernel.

The A100 run used the same DeepSeek-V2-Lite BF16 checkpoint and SGLang HTTP workload as [the earlier end-to-end measurement](OFFLOAD_E2E_V2_LITE.md): eight concurrent short prompts, 16 new tokens, three rounds, 55 GPU expert slots per routed layer (about 23.0 GiB), no CUDA graph or prefix cache, 4096 total KV tokens, and 32 CPU inference threads. LRU and frequency eviction share the same KT expert kernels. When a prefill batch touches more experts than there are GPU slots, the original KT CPU/GPU path handles that batch without promotion.

## End-to-end results

All timing values are client-observed SGLang HTTP medians. Throughput includes prefill and decode for the eight requests.

| Workload | KT placement | TTFT p50 (ms) | TPOT p50 (ms) | Throughput (tok/s) |
|---|---|---:|---:|---:|
| Diverse | Uniform static KT baseline | 654.7 | 50.7 | 90.1 |
| Diverse | Dynamic LRU | 284.4 | 92.5 | 76.0 |
| Diverse | Dynamic frequency/LFU | 255.0 | 85.2 | 83.2 |
| Correlated | Uniform static KT baseline | 161.6 | 50.6 | 138.1 |
| Correlated | Dynamic LRU | 230.0 | 58.2 | 115.5 |
| Correlated | Dynamic frequency/LFU | 225.6 | 59.3 | 113.2 |

At the 2600-call periodic cache snapshot, dynamic LRU had copied **57.48 GiB** of expert weights and dynamic LFU **47.74 GiB**, a **16.9%** reduction. LFU improved diverse-request throughput **9.5%** and TPOT **7.9%** over dynamic LRU. The static KT baseline still wins throughput and TPOT in both workloads. Both dynamic policies incur on-demand H2D and a route-to-CPU synchronization before KT submits CPU expert work; a one-off miss can cost more than letting KT compute that expert on CPU.

The input generation and BF16 expert weights are unchanged. Concurrent greedy output hashes differ across some placements, so a fixed-output token comparison is queued separately. The output-capture run waits for the A100 to become idle after another user's ComfyUI session. Performance claims here concern the executions completed above; output equivalence across the whole generated sequence remains to be checked.

The next mechanism is **deferred promotion**: serve the current miss on KT's CPU path, copy a repeatedly used expert to a GPU slot asynchronously for a future token, and publish the new mask only after the copy completes. The hook now includes a per-layer CUDA copy stream and completion event, and waits for the current compute stream before overwriting a slot. This variant is queued behind the output-parity run while another process occupies the A100; it has no measured result yet. Its purpose is to test whether KT's CPU computation and later-layer work can hide the transfer.

Metrics and status logs are in [kt_cache_raw](kt_cache_raw/). Full server logs are retained in the local copy and on the A100 at `/home/qinzy/micro_kt_cache_{lru,frequency}_20261205/`.
