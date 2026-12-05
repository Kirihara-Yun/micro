# BF16 resident-expert rerouting against KTransformers

## Question and implementation

Can the DeepSeek-V2-Lite single-A100 inference path avoid KT's CPU-expert rendezvous while keeping its **same 55 BF16 GPU expert slots per routed layer**? We kept KT's SGLang server and fused BF16 GPU expert kernel. For each of the nine nonresident logical experts, a startup lookup maps its route to the resident expert whose router-gate vector has the highest cosine similarity. The lookup runs on GPU; decode executes only KT's existing GPU expert path. This is an approximate model because a cold route now uses another expert's weights.

The 26 routed layers each have 64 logical experts. Both policies hold 55 BF16 experts per layer, corresponding to about 24.74 GB of routed GPU weights. The baseline is KT's `frequency` placement with an activation profile; neither policy uses INT8 or another weight format.

## Matched A100 measurement, 2026-12-05

DeepSeek-V2-Lite, SGLang HTTP endpoint, eight concurrent prompts, 16 generated tokens, three timing rounds per policy and prompt family. Both policies ran in one session with the same frequency placement profile and GPU expert budget.

| Prompt family | Policy | TTFT | TPOT | Throughput |
|:--|:--|--:|--:|--:|
| Diverse | KT frequency | 165.60 ms | 51.11 ms | 136.46 tok/s |
| Diverse | BF16 reroute | 132.45 ms | 38.90 ms | 177.28 tok/s |
| Correlated | KT frequency | 162.17 ms | 51.13 ms | 136.92 tok/s |
| Correlated | BF16 reroute | 122.84 ms | 38.79 ms | 180.14 tok/s |

Rerouting lowered TPOT by 23.9% and 24.1%, and raised throughput by 29.9% and 31.6%, for the diverse and correlated prompts respectively. The improvement comes from avoiding cold-expert CPU execution and its synchronization while using KT's existing fused GPU computation. It is **not a quantization result**.

## Quality and interpretation

The run also measured input log probability on a separate seed (20261206), 16 long prompts per family. Diverse covered 2,302 input tokens: KT NLL 0.98858, reroute 0.97875. Correlated covered 2,310 tokens: KT NLL 0.96710, reroute 0.98632. The token-weighted mean was about 0.97782 for KT and 0.98255 for reroute, a reroute increase of about 0.0047. These prompts are a small synthetic set with repeated suffixes, so this is a screening quality check. Generated token sequences also change; the speed result cannot be described as output-equivalent acceleration.

This establishes a useful local crossover against the matched KT BF16 offload baseline. The next research question is how to choose substitutes or train replacement-aware routing so that the fast path preserves task quality more broadly. This experiment alone does not establish that quality property or a publication contribution.

## Reproduction and evidence

The runner policy is `kt_reroute` in [`run_offload_e2e.sh`](../../experiments/deepseek_lite/run_offload_e2e.sh), implemented by [`kt_bf16_reroute.py`](../../experiments/deepseek_lite/kt_bf16_reroute.py). Input NLL is measured by [`measure_input_nll.py`](../../experiments/deepseek_lite/measure_input_nll.py). The remote evidence directory is `/home/qinzy/micro_kt_reroute55_matched_20261205`; raw logs should be copied into this repository when remote SSH access returns.

Key run variables: `MICRO_ENGINE_POLICIES='kt kt_reroute'`, `MICRO_KT_GPU_EXPERTS=55`, `MICRO_KT_PLACEMENT_STRATEGY=frequency`, `MICRO_KT_INIT_EXPERT_LOCATION=/home/qinzy/micro_v2_cohort_code_20261204/kt_profile_mix.pt`, `MICRO_TIMING_ROUNDS=3`, `MICRO_CAPTURE_QUALITY=1`, `MICRO_QUALITY_BATCH=16`, `MICRO_QUALITY_LENGTH=long`, `MICRO_QUALITY_SEED=20261206`.
