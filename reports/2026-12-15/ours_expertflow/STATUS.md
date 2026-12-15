# ours / ExpertFlow integration status (2026-12-15)

## Matched serving harness, paired passes

Single A100 80 GB, BF16, the same SGLang fork and token ID prompts, 12-layer execution fixtures, 32 generated tokens, five measured rounds after warmup per pass. All variants used the same serving harness without CUDA graphs or radix cache. Each variant ran twice in a reversed order. `ours` is the trained A/B checkpoint with 142 hot candidate matrices per layer; `paged` and `KT` use the same native-MoE execution fixture, with KT's padded expert representation. The A/B and native-MoE weights differ, so this is an execution-path comparison, not a same-output model comparison. The GPU-resident FFN budget is matched approximately (537.9 MB ours, 566.6 MB KT). Per-pass raw files are in `threeway_v2/`; the paired summary is `threeway_summary.json`. Reported values are the median of the two per-pass medians.

| Prompt / batch | Method | TTFT P50 (ms) | TPOT P50 (ms) | Throughput (tok/s) |
| --- | --- | ---: | ---: | ---: |
| 128 / 1 | ours | 32.00 | 10.60 | 88.68 |
| 128 / 1 | paged | 37.34 | 11.15 | 83.55 |
| 128 / 1 | KT | 41.44 | 16.63 | 57.48 |
| 128 / 4 | ours | 49.91 | 11.43 | 315.95 |
| 128 / 4 | paged | 62.39 | 11.41 | 306.97 |
| 128 / 4 | KT | 63.20 | 17.29 | 213.71 |
| 256 / 1 | ours | 31.40 | 10.55 | 89.30 |
| 256 / 1 | paged | 39.56 | 11.09 | 83.32 |
| 256 / 1 | KT | 41.37 | 16.61 | 57.50 |
| 256 / 4 | ours | 50.81 | 11.41 | 315.38 |
| 256 / 4 | paged | 66.30 | 11.42 | 304.36 |
| 256 / 4 | KT | 68.91 | 17.32 | 210.48 |

All 24 variant/workload/pass files are complete and each variant's generated output hash is stable across its 10 measured rounds. Ours reduces TPOT against KT by 33.9–36.5%. Against paged it reduces TPOT by 4.9% at batch 1 and is effectively tied at batch 4 (-0.1% to +0.1%), while TTFT and throughput are better in all four workloads.

## ExpertFlow relationship

The pinned ExpertFlow implementation has model paths for Switch, Mixtral, Qwen-MoE, and DeepSeek-MoE; its scheduled-offload sweep is Switch-only. It has no direct loader for this trained A/B architecture. Its ECE cache is reusable by registering each selected A/B candidate matrix as a cache unit. The reference adapter is `integrations/ours_cache/expertflow_ab.py`, with a CUDA output-parity smoke test in `smoke_expertflow_ab.py`. The adapter stages A matrices and uses the already known B route to prefetch B during A execution. On A100, the synthetic 1-layer A/B fixture matched the original FFN exactly in both BF16 and FP32, with and without prefetch. D2H was zero in all runs. In this deliberately overfull 8-slot test, BF16 H2D increased from 12,288 to 14,848 bytes with prefetch despite fewer demand misses (24 to 21); prefetch's speed benefit is not established. Full-model and serving-path measurements remain to be done.

The separate, completed original-Mixtral ExpertFlow experiment is in `reports/2026-12-14/EXPERTFLOW_DAC26_READINESS.md`. For 16 distinct WMT16 prompts at batch 4, 4 expert slots per layer and 16 generated tokens, ECE without RPP achieved TTFT 1872.6 ms, TPOT 1107.1 ms, and 3.568 tok/s; online RPP achieved 1869.1 ms, 1423.3 ms, and 2.867 tok/s. These are Mixtral results and must not be numerically ranked against the 12-layer A/B fixture. The useful mechanism to carry over is ECE's CPU shadow with no eviction writeback; exact B prefetch needs separate validation.
