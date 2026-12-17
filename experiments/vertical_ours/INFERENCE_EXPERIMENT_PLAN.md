# Vertical A/B inference experiment, 2026-12-17

## Question and mechanisms

`two_vertical_carry` makes layer `l+1`'s A choice equal to layer `l`'s B choice. The model computes the previous B route before executing that B matrix, creating a window in which the next A matrix can be delivered from host memory. Measure whether that window reduces generation latency when the FFN bank does not fit in the chosen GPU candidate budget.

The decisive three-way comparison uses the same 12-layer carried checkpoint and the same GPU layout:

1. **Carry late**: route B is carried to the next A, but A delivery begins when that next FFN executes.
2. **Carry early**: identical weights, routing, output tokens, and layout; launch the next A delivery as soon as the previous B route is known.
3. **Original A/B**: independently route each A and B, trained with the same seed and 200M-token budget.

Carry early versus carry late isolates delivery timing. Carry early versus original A/B measures the full model and serving-path effect. The first comparison must generate identical token IDs. Full-model logits and KV-cache parity are checked against `VerticalTransformer` before timing.

## Model and workload matrix

| Axis | Values |
| --- | --- |
| Primary pair | 12 layers, `d=2048`, 8 groups of width 256, 16 candidates, seed 20261130, 200M training tokens |
| Depth pair | 24 layers with the same per-layer shape and seed, 60M tokens each |
| Serving variants | Original A/B, carry late, carry early; reverse-order repeats |
| GPU candidate budget | 512, 768, 1704 slots for 12 layers; 1024, 1536, 3408 slots for 24 layers |
| Layout | Frequency priority `B/A=1` and B priority `B/A=2`; same total candidate bytes within each pair |
| Requests | Fixed held-out FineWeb-Edu token rows, greedy 32 output tokens, prompt lengths 32/128/256, batches 1/4 |
| Timing | One warm-up, seven recorded rounds per server; server order is control, late, early, early repeat, late repeat, control repeat |
| Main metrics | TTFT, TPOT, output tokens/s, peak GPU memory, and output hash |
| Transfer analysis | Held-out unique A/B candidate misses and `misses × 128 KiB` BF16 matrix payload; record A and B separately |

All timed variants use the same SGLang scheduler, attention, KV cache, mapped hot candidate kernel, BF16, GPU allocation cap, prompt IDs, and server flags. Disable CUDA Graph in this first comparison to test the new early-delivery stream in eager mode. Later enable graph for all variants together and repeat the winning configurations. Layout calibration uses rows 0–31 and held-out analysis/timing starts at row 32. Use a separate third range for final plotted results if any layout weights are selected using held-out results.

The 1704-slot 12-layer budget matches the earlier 142-slot/layer capacity; 512 and 768 slots expose stronger offload pressure. For each model, fit a layout from its own calibration routes. Carry late and carry early always share *exactly* the same carried-model layout. An extra shared-layout run can separate routing changes from layout adaptation.

## Executable preparation

Run after the 96 GPU-hour training controller releases the A100. The queue is training only; this serving run is a separate experiment. The repository files are sufficient to prepare inputs and launch the first matched serving test.

```bash
cd /home/qinzy/micro_vertical_serving_20261217
PY=/home/qinzy/.conda/envs/kt/bin/python
DATA=/home/qinzy/micro/experiments/research_composed_operators/data/val.npy
OUT=/data/qinzy/vertical_serving_20261217
mkdir -p "$OUT"

$PY experiments/vertical_ours/smoke_vertical_cuda.py
$PY integrations/sglang_micro/export.py \
  /data/qinzy/micro_ab_12l_200m/latest.pt "$OUT/control_model"
$PY integrations/sglang_micro/export.py \
  /data/qinzy/micro_vertical_96h_20261215/full12_carry_s30/latest.pt \
  "$OUT/carry_model"

$PY experiments/research_composed_operators/export_routes.py \
  --checkpoint /data/qinzy/micro_ab_12l_200m/latest.pt \
  --prompts "$DATA" --output "$OUT/control_cal.jsonl" \
  --requests 32 --prompt-len 128 --new-tokens 32 --greedy-batch --bf16
$PY experiments/research_composed_operators/export_routes.py \
  --checkpoint /data/qinzy/micro_ab_12l_200m/latest.pt \
  --prompts "$DATA" --output "$OUT/control_hold.jsonl" \
  --row-offset 32 --requests 32 --prompt-len 128 --new-tokens 32 \
  --greedy-batch --bf16
$PY experiments/vertical_ours/export_vertical_routes.py \
  --checkpoint /data/qinzy/micro_vertical_96h_20261215/full12_carry_s30/latest.pt \
  --prompts "$DATA" --output "$OUT/carry_cal.jsonl" \
  --requests 32 --prompt-len 128 --new-tokens 32 --bf16 --device cuda
$PY experiments/vertical_ours/export_vertical_routes.py \
  --checkpoint /data/qinzy/micro_vertical_96h_20261215/full12_carry_s30/latest.pt \
  --prompts "$DATA" --output "$OUT/carry_hold.jsonl" \
  --row-offset 32 --requests 32 --prompt-len 128 --new-tokens 32 \
  --bf16 --device cuda

for slots in 512 768 1704; do
  for model in control carry; do
    $PY experiments/vertical_ours/fit_vertical_layout.py \
      --calibration "$OUT/${model}_cal.jsonl" \
      --heldout "$OUT/${model}_hold.jsonl" \
      --output "$OUT/${model}_${slots}.npz" \
      --slots "$slots" --b-weight 1 --cohort 4 \
      > "$OUT/${model}_${slots}_layout.json"
  done
done
```

For one capacity, the paired measurement is:

```bash
export MICRO_PY=/home/qinzy/.conda/envs/kt/bin/python
export MICRO_CONTROL_MODEL=/data/qinzy/vertical_serving_20261217/control_model
export MICRO_CARRY_MODEL=/data/qinzy/vertical_serving_20261217/carry_model
export MICRO_CONTROL_CHECKPOINT=/data/qinzy/micro_ab_12l_200m/latest.pt
export MICRO_CARRY_CHECKPOINT=/data/qinzy/micro_vertical_96h_20261215/full12_carry_s30/latest.pt
export MICRO_CONTROL_LAYOUT=/data/qinzy/vertical_serving_20261217/control_512.npz
export MICRO_CARRY_LAYOUT=/data/qinzy/vertical_serving_20261217/carry_512.npz
export MICRO_PROMPTS=/home/qinzy/micro/experiments/research_composed_operators/data/val.npy
export MICRO_RESEARCH_SOURCE=/home/qinzy/micro_vertical_serving_20261217/experiments/research_composed_operators
export MICRO_BENCH_OUTPUT=/data/qinzy/vertical_serving_20261217/serve_512
export CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 MICRO_TORCH_CUDA_CAP_MIB=8192
bash integrations/sglang_micro/run_vertical_serving.sh
```

Repeat for 768/1704 slots with their own output folders. `check_vertical_budget.py` verifies identical matrix byte budgets before launching. `summarize_vertical_serving.py` validates generated-token identity for carry late/early and summarizes both execution orders. Do a short initial run (`MICRO_PROMPT_LENGTHS=32`, `MICRO_BATCH_SIZES=1`, `MICRO_ROUNDS=2`) to check the full server path; then run the complete matrix in a new output folder. The scripts refuse to start while another GPU compute process is active and only terminate their own server and sampler processes.

After the short server check, `MICRO_VERTICAL_SERVING_ROOT="$OUT" bash integrations/sglang_micro/run_vertical_matrix.sh` runs all three prepared capacities and retries a capacity if the GPU is temporarily busy. It skips capacity folders already marked `done`.

## Additional serving and baseline experiments

1. **Early-delivery window:** record CUDA event spans for B route, next-A delivery, current B compute, and next-A consumption on 12 and 24 layers. Derive the fraction of next-A delivery hidden behind useful work. Compare with carry late at identical output IDs.
2. **Layout factor:** use `B/A=1` and `B/A=2` layouts under 512 and 768 slots. Report stage-wise held-out misses and end-to-end TPOT/TTFT together. Run with each model's own calibrated layout and then with one shared layout.
3. **Request mix:** extend the fixed token workload to batch 8, and a mixed prompt-length arrival trace with concurrent requests. Keep the original 1/4 batch matrix as the controlled first pass.
4. **Depth scaling:** repeat the core three-way test on the paired 24-layer 60M-token checkpoints after both finish. Keep slots per layer constant when comparing 12 to 24 layers.
5. **Strong system baselines:** reuse the pinned SGLang Paged Experts and KTransformers runners already used in this repository, matching GPU FFN bytes and request IDs. The existing 12-layer native MoE execution fixture is a performance baseline; its weights were replicated from a 6-layer model. Record its model origin in the result table. Compare the A/B original and carried checkpoints directly for model-level attribution.
6. **ExpertFlow mechanisms:** carry over the useful eviction and prefetch scheduling settings from the existing adapter, then repeat the best carried configuration. The official Mixtral path can be reported as a separate system reference on its own model and workload.

The first publishable figure should show TTFT and TPOT for original A/B, carry late, and carry early across candidate budgets, with the same generated outputs in the late/early pair. A second mechanism figure should show the B-route-to-next-A-delivery timeline and the measured A/B cold matrix counts. Keep raw JSONL, server logs, budget JSON, route traces, model SHA256, and GPU memory samples with the summary.
