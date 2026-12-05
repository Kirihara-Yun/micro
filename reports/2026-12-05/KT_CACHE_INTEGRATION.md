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

The input generation and BF16 expert weights are unchanged. A later fixed-output audit captured eight 16-token greedy continuations per workload. Relative to the static KT run, LRU matched 7/8 requests for each workload; frequency matched 6/8 diverse and 7/8 correlated. The first differing token appears as early as position 1 for one diverse request. This is a real output difference at the sequence level, although this audit does not distinguish CPU/GPU numerical differences from run-to-run scheduling effects. It should not be described as exact output equivalence.

The next mechanism, **deferred promotion**, has now been measured separately in [KT_DEFERRED_PROMOTION.md](KT_DEFERRED_PROMOTION.md). It serves the current miss on KT's CPU path, copies a repeatedly used expert on a separate CUDA stream for a future token, and publishes the new mask only after the copy event. The dynamic cache's on-demand synchronization cost was largely removed, but a same-session static KT comparison is queued before drawing a final performance conclusion.

Metrics and status logs are in [kt_cache_raw](kt_cache_raw/). Full server logs are retained in the local copy and on the A100 at `/home/qinzy/micro_kt_cache_{lru,frequency}_20261205/`.
