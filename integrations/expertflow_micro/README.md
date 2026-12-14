# ExpertFlow Mixtral reproduction

This integration pins upstream ExpertFlow commit `05fe01591c0abe7b0ac0669ad917b4b2484d98e5`. Apply `patches/0001-mixtral-integration.patch` to a clean checkout.

The patch:

1. Merges `(batch, decode_step, layer, expert)` predictions into the `(layer, expert)` prefetch matrix. Upstream indexes the batch axis by decode step.
2. Records each prefill/decode model step in the existing teacher-forced benchmark. `MICRO_LATENCY_SUMMARY` reports internal step times, not HTTP streaming TTFT/TPOT.
3. Reuses each loaded Mixtral checkpoint shard across the experts in one layer. This changes checkpoint loading only.
4. Starts the aggregate timing event for one-batch smoke runs.
5. Uses a separate predictor KV cache and encoder state, passes the predictor's selected routes to prefetch, and propagates predictor exceptions in `--is_predict` mode.
6. Adds `--disable_prefetch` for a same-cache-engine ablation, counts H2D/D2H traffic, and prints the final top-1 token ID per request to check that cache policies preserve model output.

The published `marsggbo/wmt16_mixtral8x7bInstructv0.1_token_real_and_predicted_patterns_t5-small_dff2048_dmodel32` Parquet dataset is converted with `prepare_dataset.py`. Use the corresponding predictor checkpoint `expertflow-dac/t5-small_dff2048_dmodel32_token-pattern-predictor_mixtral8x7bInstructv0.1_wmt16`.

`run_mixtral_pair.sh` runs upstream on-demand cache and predictive ExpertFlow cache with the same model, data, offload size, batch and output length. The predictive path consumes the published, precomputed route predictions; its results are labeled `predict_offline`. The original upstream `--is_predict` path launches a predictor call but does not use its returned logits to choose cache contents. The integration patch repairs this path for a separate `predict_online` experiment.

Set `EXPERTFLOW_MODES` to any space-separated sequence of `baseline`, `predict_no_prefetch`, `predict_offline`, and `predict_online` to select individual ablations. The `predict_no_prefetch` mode uses the same `ExpertFlowExpertCache` implementation as predictive runs, so it isolates the effect of early prefetch within that implementation.

Use a separate environment with torch 2.9.1, transformers 4.57.3, datasets 3.6.0, huggingface-hub 0.36.0, fairscale 0.4.13, accelerate, and dm-tree. The published Parquet data can be converted with datasets 3.6.0 so its saved feature types match the benchmark environment.

`benchmark_greedy.py` and `run_mixtral_greedy_pair.sh` run actual greedy generation with the original on-demand `ExpertCache` (`baseline`) and `ExpertFlowExpertCache` (`no_prefetch`, `online_predict`). Set `EXPERTFLOW_GREEDY_MODES` to a space-separated subset of these modes. The predictor receives each generated token only after Mixtral produces it. `MICRO_GREEDY_BATCH` records model-side TTFT, intertoken times, and output hashes; `MICRO_GREEDY_SUMMARY` records warmed-batch TPOT, throughput, cache traffic, and GPU memory. These are in-process model measurements rather than HTTP serving latency. Run `smoke_greedy_control.py` before the A100 pair.

Set `EXPERTFLOW_PROMPT_SELECTION=diverse` to choose 16 deterministic, distinct WMT16 prompts of at least 40 characters. The default `first` selection matches the published benchmark slice, whose first 13 prompts are identical. Both modes print the chosen dataset indices for pairing.

`summarize_greedy.py <reference.log> <candidate.log>` checks prompt pairing and generated-output hashes before computing TTFT, TPOT, throughput, H2D, and miss changes.

`analyze_route_quality.py` computes selected-expert recall, batch-union recall and precision, actual working-set size, and adjacent-step reuse for the same dataset slice used by the performance benchmark.
