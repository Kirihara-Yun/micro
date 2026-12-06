# KTransformers performance crossover search (2026-12-05)

## Target

Beat KTransformers' existing DeepSeek-V2-Lite BF16 hybrid GPU/CPU execution under the same per-layer GPU expert budget, SGLang HTTP workload, and A100. The first candidate keeps KT's native CPU and GPU expert kernels and replaces expert placement with online promotion. A fair target includes KT's built-in frequency placement, not just its uniform default.

The benchmark uses eight concurrent prompts, 16 generated tokens, three timing rounds, CPUinfer 32, no CUDA graph or radix cache. Expert weights are 17.3 MB each. At 16 and 55 GPU slots per layer, routed weights occupy about 7.2 and 24.7 GB respectively. The frequency profile was built from 416 earlier decode route records, with 19,968 expert assignments, using [make_kt_activation_profile.py](../../experiments/deepseek_lite/make_kt_activation_profile.py). It is a screening profile from the same prompt families, so later evaluation should use a held-out trace.

| GPU slots/layer | Workload | KT uniform TPOT / throughput | KT frequency TPOT / throughput | Online candidate TPOT / throughput |
|---:|---|---:|---:|---:|
| 16 | Diverse | 80.3 ms / 78.2 tok/s | 67.2 ms / 90.1 tok/s | deferred: 98.3 ms / 63.0 tok/s |
| 16 | Correlated | 50.2 ms / 106.4 tok/s | 50.7 ms / 108.6 tok/s | deferred: 62.7 ms / 87.3 tok/s |
| 55 | Diverse | 51.9 ms / 134.3 tok/s | 51.2 ms / 135.2 tok/s | async deferred: 56.5 ms / 123.2 tok/s |
| 55 | Correlated | 51.8 ms / 135.3 tok/s | 51.0 ms / 137.0 tok/s | async deferred: 56.4 ms / 122.9 tok/s |

The 55-slot online and frequency figures in this table come from separate nearby runs; the matched run in `micro_kt_async_active_20261205` measured frequency KT at 50.4 ms / 138.3 tok/s for diverse and 50.5 ms / 137.7 tok/s for correlated. The online candidate was slower in that same run. No crossover has been observed.

The asynchronous observation candidate copies router IDs to pinned CPU memory on a separate CUDA stream and processes them one layer invocation later. This removes the explicit route-read synchronization from the hook. With admission disabled, it recorded zero H2D bytes and no expert evictions, but still reached only 124.7 tok/s diverse versus 134.8 tok/s for the same-session frequency KT control. With admission enabled, it copied 9.29 GB and completed 537 expert promotions, yet diverse throughput was 123.2 tok/s versus 138.3 tok/s for frequency KT. The remaining per-layer Python observation and policy path, together with current-miss CPU execution and copy scheduling, still costs more than the saved CPU expert work on this workload.

The online placement candidate did not beat KT frequency placement. We next tested BF16 resident-expert rerouting at the same 55-expert GPU budget. Its lower TPOT came from substituting cold experts with different resident experts, so it is an approximate-model diagnostic and **not** a same-model crossover. See [KT_BF16_REROUTE.md](KT_BF16_REROUTE.md). The research line now tests trained model structures whose conditional computation is cheaper to execute, while inference honors each trained model's own routing decisions. Mixed precision was explored separately but is no longer the core direction because quantization and offloading overlap in the user's research setting.

Raw results: [16-slot uniform/deferred](kt_cache_raw/micro_kt_budget16_20261205/), [16-slot frequency](kt_cache_raw/micro_kt_profile16_20261205/), [55-slot frequency](kt_cache_raw/micro_kt_profile55_20261205/), [async zero-admission control](kt_cache_raw/micro_kt_async_noadmit_20261205/), [async active promotion](kt_cache_raw/micro_kt_async_active_20261205/).
