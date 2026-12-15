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

## Trained checkpoint: ExpertFlow candidate cache

The actual 12-layer checkpoint at `/data/qinzy/micro_ab_12l_200m/latest.pt` was adapted to ExpertFlow ECE, with the same 142-hot-candidates-per-layer layout. For an 8-token prompt, the original and ECE-adapted BF16 logits were identical (`max_abs_error=0`, top-1 agreement 1.0) in both on-demand and exact-B-prefetch modes. On-demand had 24 misses, prefetch had 15; both transferred 3,145,728 B H2D and zero D2H. Logs: `trained_adapter/trained_{no_prefetch,prefetch}.log`.

For a 16-token prompt and 16 greedy output tokens, batch 1/4, both ECE modes ran one warmup and two measured rounds on the same trained weights. Times below are in-process wall-clock with CUDA synchronization per output step; they include the deliberately simple Python per-candidate staging, so they measure this reference adapter rather than the optimized SGLang path. Values are medians of the two rounds.

| Batch | ECE mode | TTFT (ms) | TPOT P50 (ms) | Throughput (tok/s) | H2D in measured round | D2H |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | On-demand | 67.22 | 17.97 | 46.39 | 4.85 MB | 0 |
| 1 | Exact B prefetch | 71.26 | 19.46 | 43.86 | 1.05–3.01 MB | 0 |
| 4 | On-demand | 198.08 | 33.95 | 90.24 | 44.70 MB | 0 |
| 4 | Exact B prefetch | 190.85 | 35.53 | 88.24 | 41.81–42.73 MB | 0 |

All output hashes match between the two modes. Exact B prefetch reduces demand misses and H2D, yet raises TPOT by 8.3% at batch 1 and 4.7% at batch 4 in this reference implementation. The cache's Python calls, event synchronization, and candidate-by-candidate staging remain on the critical path.

A second experiment reversed both the batch and mode order (batch 4 then 1; prefetch before demand), with one warmup and three measured rounds per condition. Its medians confirm the direction:

| Batch | ECE mode | TTFT (ms) | TPOT P50 (ms) | Throughput (tok/s) | H2D / round | Demand misses / round |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | On-demand | 65.73 | 17.89 | 47.77 | 4.85 MB | 37 |
| 1 | Exact B prefetch | 72.93 | 20.31 | 42.26 | 1.05 MB | 4 |
| 4 | On-demand | 188.31 | 32.95 | 93.43 | 44.70 MB | 341 |
| 4 | Exact B prefetch | 197.14 | 35.29 | 87.88 | 41.81 MB | 196 |

All four reverse-order processes exited successfully; all generated output hashes agree between modes and with the first experiment. Prefetch TPOT is 13.5% higher at batch 1 and 7.1% higher at batch 4 in the reversed experiment. This is a measured regression for the reference adapter, not evidence that ExpertFlow's optimized model-family paths are slow. Its transfer saving is real, but the current per-candidate Python staging and synchronizations consume more time than this workload saves. The production `ours` SGLang path already has CPU shadow/no-eviction-writeback behavior and runs vectorized candidate kernels; the ECE adapter is not yet wired into that path.
