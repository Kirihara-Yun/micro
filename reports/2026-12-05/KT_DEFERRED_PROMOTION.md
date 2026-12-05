# Deferred expert promotion on the KTransformers execution path (2026-12-05)

## Question and implementation

The first dynamic KT cache promoted every routed expert miss before executing the current token. It reused KT's fused GPU expert and CPU expert kernels, but synchronous weight copies and GPU/CPU coordination erased much of the expected throughput benefit. This experiment asks whether a miss can execute immediately on KT's CPU path while its expert is copied for later tokens.

The `kt_deferred` policy in [kt_cached_experts.py](../../experiments/deepseek_lite/kt_cached_experts.py) retains KT's existing CPU/GPU expert execution. After KT executes a layer, the hook considers one missed expert for promotion if its accumulated route count is at least two and exceeds the least used evictable resident expert. It schedules the BF16 weight copy on a per-layer CUDA stream. On the next layer invocation it waits for the copy event on the compute stream, then updates the logical expert to GPU slot mapping and CPU/GPU masks in place. This avoids a host-side `torch.cuda.synchronize()` on every miss. It does not change router weights or model architecture.

## End-to-end A100 measurement

DeepSeek-V2-Lite BF16, SGLang HTTP, one A100, 55 GPU expert slots per routed layer, KT BF16 GPU/CPU kernels, CPUinfer 32, eight concurrent short prompts, 16 generated tokens, three timing rounds, no CUDA graph or prefix cache. Values are client-observed medians; throughput includes prefill and decode. A matched static KT and deferred run completed in the same session; the earlier static and dynamic results are shown only to explain why the matched control was necessary.

| Workload | Placement | TTFT p50 (ms) | TPOT p50 (ms) | Throughput (tok/s) |
|---|---|---:|---:|---:|
| Diverse | KT static, matched run | 169.7 | 51.9 | 134.3 |
| Diverse | KT deferred, matched run | 200.9 | 55.1 | 123.8 |
| Correlated | KT static, matched run | 162.7 | 51.8 | 135.3 |
| Correlated | KT deferred, matched run | 195.7 | 53.6 | 127.4 |
| Diverse | KT dynamic LFU, earlier run | 255.0 | 85.2 | 83.2 |
| Diverse | KT deferred, earlier run | 202.1 | 55.2 | 118.5 |

The matched run shows deferred promotion **slower than static KT**: diverse TPOT increased **6.2%**, throughput fell **7.8%**, and TTFT increased **18.4%**; correlated TPOT increased **3.4%**, throughput fell **5.9%**, and TTFT increased **20.3%**. The earlier static KT diverse TTFT of 654.7 ms was not representative of the matched run's 169.7 ms. The earlier dynamic LFU versus deferred comparison suggested a large recovery of synchronous-copy overhead, but cannot establish a speedup over the KT baseline.

The final cache snapshot covered output capture and both three-round workload kinds: 3,978 layer calls, 5,217 nonresident expert uses, 602 completed promotions, and **10.42 GB** copied. Thus the admission rule promoted only a fraction of misses. The original on-demand dynamic policy copied on far more misses and synchronously stalled the host. The deferred design trades current-miss GPU execution for future reuse; CPU work remains on the critical path for current misses.

## Output audit and next control

The captured greedy sequences are not all identical to static KT. Among eight requests per kind, deferred matched 5/8 diverse and 6/8 correlated sequences exactly; 95/128 and 100/128 individual token positions matched, respectively. Differences can begin at the first generated token. The static KT sequences were **8/8 exactly identical** between two independent runs. The same pattern also occurs with the on-demand KT dynamic policies, although less often.

The matched run is at `/home/qinzy/micro_kt_matched_20261205/`. A further control ran with the deferred hook active but its promotion threshold set to one million. It recorded **zero H2D bytes and zero evictions**, so KT's original placement was never changed. Even so, its outputs matched static KT on only **6/8 diverse** requests (99/128 token positions), while correlated requests matched 8/8. This rules out promotion as the sole source of the observed sequence differences. The hook copies route IDs from GPU to CPU and counts them after each KT layer; that host synchronization may perturb execution or batching. Its own accounting measured **1,012 ms over 3,978 layer calls** (0.255 ms/call) even with admission disabled. It also adds end-to-end overhead: no-admission diverse TTFT 238.8 ms, TPOT 54.6 ms, throughput 120.3 tok/s; correlated TTFT 232.6 ms, TPOT 53.2 ms, throughput 123.5 tok/s. The next implementation step is to move route observation off the critical path, then compare a fixed single-request forward pass and expert operator outputs at identical weights.

Raw timing, cache counters, and output IDs: [matched KT/deferred](kt_cache_raw/micro_kt_matched_20261205/), [no-admission control](kt_cache_raw/micro_kt_no_admit_20261205/), [first deferred run](kt_cache_raw/micro_kt_deferred_20261205/), and [fixed-output on-demand comparisons](kt_cache_raw/micro_kt_output_parity_20261205/).
