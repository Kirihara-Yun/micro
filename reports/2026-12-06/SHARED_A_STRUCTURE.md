# Shared-A conditional operator study (2026-12-06)

## Research question

Can a model learn a reusable first transform A that stays on the GPU, while retaining routed B transforms, so that a single-GPU decoder reads fewer conditional weight bytes per step? This changes the trained FFN architecture. Serving executes its own learned route and selected B without substituting an unrelated expert.

The original 256-wide operator is `B_rB(x) · P · A_rA(x) · SwiGLU(W_gate x, W_up x)`. The new operator is `B_rB(x) · P · A_shared · SwiGLU(W_gate x, W_up x)`. `P` is the same fixed cross-group channel exchange. B remains separately routed for each group and token.

## Structural costs

With eight groups, 16 candidates per stage, 256 × 256 BF16 matrices, and six FFN layers, the original A/B tables contain 16,777,216 parameters per layer; shared A plus routed B contain 8,912,896. The candidate-table parameter count falls 46.9%. A itself needs 1 MiB per layer in GPU memory. The routed matrix payload before batch deduplication falls from two 1 MiB stage payloads per token/layer to one, so a batch of eight reads 8 MiB rather than 16 MiB per layer-step when every selected matrix is fetched separately. The actual mapped kernel, cache effects, and route reuse determine the measured time.

The earlier trained full A/B route trace for batch 16 and 31 decode steps contained 8,536 distinct A selections and 8,427 distinct B selections after same-step, same-group deduplication. At 131,072 bytes per candidate, these represent 1.119 GB and 1.105 GB of distinct A and B payload respectively. A resident design removes the former delivery category. The new model will have its own routes, so these old counts are a scale reference rather than its measured traffic.

## Implementation and controls

[`model_v2.py`](../../experiments/research_composed_operators/model_v2.py) defines `two_shared_a`; [`train_v2.py`](../../experiments/research_composed_operators/train_v2.py) trains it with the same 50M-token data and schedule as the earlier wide-256 `two` checkpoint. [`execution_runtime.py`](../../experiments/research_composed_operators/execution_runtime.py) provides resident A plus four B delivery controls: serial mapped pull, batch-deduplicated mapped pull, and early B pull on a separate CUDA stream with or without batch deduplication. [`compare_generation.py`](../../experiments/research_composed_operators/compare_generation.py) checks generated token identity between execution policies before reporting timing. The matched benchmark will run both architectures on the same A100, prompt batches, and execution policies.

CPU FP32 checks passed: forward/backward finite, causal incremental decode matches full forward, and `resident` runtime output matches the reference model exactly. A100 BF16 two-step training smoke passed. A100 BF16 8-request inference smoke produced the same generated-token SHA256 across reference, resident, mapped-pull, and mapped-dedup paths. This smoke checkpoint is untrained and is used only for execution correctness.

At 4.088M training tokens, shared A reached validation NLL 6.41375 versus 6.33462 for the earlier full A/B model at the same token count. This is an early quality signal, not the final 50M comparison. The new pilot trained at about 7.3K target tokens/s versus about 4.0K for the earlier full A/B pilot; training speed is ancillary to the inference question.

At 8.176M tokens, the respective validation NLLs were 6.23063 and 6.04033; at 12.264M, 6.11255 and 5.88641. The gap widened over these early checkpoints. A4 and equal-table-parameter A4+B28 are queued to test how much A conditionality is needed.

At 28.616M tokens (step 7000), shared A reached NLL 6.0221 versus 5.5269 for the full A/B architecture at the same step. Because the gap reached 0.495 and widened throughout the pilot, this candidate was stopped after saving step 7000. The checkpoint remains available for the execution-path benchmark; it is an early-stopped architecture screen, not a 50M-quality comparison. The GPU then moved to the matched timing and queued A4 studies.

The original 50M-token training runner is [`run_shared_a_50m.sh`](../../experiments/research_composed_operators/run_shared_a_50m.sh); it was stopped at step 7000 for this candidate. Its isolated remote workspace is `/home/qinzy/micro_shared_a_20261206`, which retains the checkpoint and raw logs. The paired timing follow-up is [`run_shared_a_matched_bench.sh`](../../experiments/research_composed_operators/run_shared_a_matched_bench.sh).

A second structural point, `two_a4`, retains four independently routed A candidates per group, all GPU-resident. B still has 16 routed candidates per group and remains the only table fetched from mapped main memory. This tests whether a small resident A choice set can recover quality without restoring A delivery. The four-choice A plus B tables use 10,485,760 parameters per layer, 37.5% fewer than full A/B. CPU FP32 forward/backward, incremental decode, and resident-runtime parity checks passed. Its sequential A100 runner is [`run_a4_50m.sh`](../../experiments/research_composed_operators/run_a4_50m.sh); it waits until the shared-A paired timing is finished, then trains and measures in `/home/qinzy/micro_a4_20261206`.

A third point reallocates the saved A-table capacity to B: four A choices and 28 B choices per group. Its conditional tables contain exactly the same 16,777,216 parameters per layer as the original 16+16 architecture, while A still fits in 4 MiB per layer and only B is delivered on demand. The two router output widths also sum to 32 candidates per group in both designs, so the **total model parameter count is equal**. This isolates *where* conditional capacity sits under equal parameters. CPU FP32 reference/resident parity passed with 28 B choices. [`run_a4_b28_50m.sh`](../../experiments/research_composed_operators/run_a4_b28_50m.sh) waits for the A4 study, then trains and measures in `/home/qinzy/micro_a4_b28_20261206`.

For memory-matched inference comparisons, the full A/B baseline also receives resident GPU blocks: eight per layer (1 MiB) against shared A, and 32 per layer (4 MiB) against four-choice A. [`fit_hot_from_jsonl.py`](../../experiments/research_composed_operators/fit_hot_from_jsonl.py) fits these blocks from a baseline checkpoint's disjoint calibration requests (validation rows 64–79); timing uses rows 0–15. The baseline's `mapped-hot` kernel reads resident hits from GPU and cold blocks from mapped CPU memory. The paired runner alternates baseline and architectural variants to control time drift. Resident A/B and mapped-pull controls remain in the measurements as anchors, but the equal-resident-block comparison is the fair fixed-budget test.

## Pending measurements

Record validation NLL as a quality check, then report TTFT, TPOT, throughput-equivalent generation rate, table bytes, and output hash for batch 1/8/16. The decisive comparison is between trained models under the same mapped delivery backend; the serial versus early B controls isolate whether sharing A creates a useful overlap window.
