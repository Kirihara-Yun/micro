# Vertical A/B: 96 GPU-hour experiment family

## Research question

Can a single-GPU offloaded A/B decoder make the next layer's routed weights known one layer earlier **by changing the model dependency graph**? In `two_vertical_carry`, layer `l` computes its B route from its input as before and carries that route to choose layer `l+1`'s A matrix. Layer 0 still routes A locally. B routes remain local to each layer; matrix values, channel exchange, attention, and residual path retain the A/B form. The previous layer's B score also weights the next A result, so its router receives training gradients from both uses.

This combines path composition with a longer exact delivery horizon. [PCoMoE](https://arxiv.org/abs/2609.01024) motivates path-level expert composition; [MoE-CORE](https://arxiv.org/abs/2610.01950) motivates coordinated cache capacity and cross-layer delivery; [Bevy](https://arxiv.org/abs/2611.04794) motivates serving requests according to parameter readiness. The experiment tests those mechanisms in our single-A100 A/B setting.

## GPU budget and queue

`run_96_gpu_hours.sh` caps accumulated trainer-process time at 96 hours (345,600 seconds). Waiting for another user's GPU process does not count. The queue locks its output directory, starts a case only after three idle GPU checks, asks the trainer for an atomic checkpoint if another process appears, and resumes from `latest.pt` after the GPU is free. It logs each process interval to `gpu_seconds.tsv`. A manual `STOP` file in the current case directory asks the trainer to save and stop. Each case has its own optimizer, RNG, metrics, and completion marker.

All runs use the same FineWeb-Edu train/validation arrays, 512-token context, BF16, effective batch 8, learning schedule, and 16 candidates per group. Each paired control and carried variant uses the same seed and identical initial state tensors; the only functional difference is the source of the A route after layer 0.

| Order | Case | Shape | Tokens | Why |
| ---: | --- | --- | ---: | --- |
| 1–4 | `two` / carry, seeds 20261130 and 20261131 | 6 layers, d=1024, group width 128 | 50M each | Two paired screens for training behavior and route effects |
| 5 | carry, seed 20261130 | 12 layers, d=2048, width 256 | 200M | Match the existing trained 12-layer `two` control |
| 6–7 | `two` / carry, seed 20261130 | 24 layers, d=2048, width 256 | 60M each | Test whether the carried route matters more with depth |
| 8 | carry, seed 20261131 | 12 layers, d=2048, width 256 | 100M | Use remaining budget for a larger-model second seed; the budget may stop this case early |

`run_followon_shared_a.sh` waits for the main queue's lock and uses any remaining GPU time for a second, independent vertical idea. `two_vertical_shared_a` ties each adjacent pair of A matrix tables, retaining independent B tables and normal routing; `two_vertical_carry_shared_a` combines this parameter reuse with route carry. Both are screened at 6 layers and 50M tokens with the same two seeds. The shared A parameters can potentially reuse a single resident table across adjacent layers at inference, rather than merely reusing a route. These follow-on cases never exceed the same global 96-hour ledger.

The existing 12-layer control is `/data/qinzy/micro_ab_12l_200m/latest.pt` (200M tokens, seed 20261130). The controller's source is the previously validated resumable training snapshot at `/home/qinzy/micro_training_resumable_20261213`; the new model and queue files are at `/home/qinzy/micro_vertical_20261215`. Both source trees match the corresponding files committed to this repository.

## Readout

After each paired case, read fixed-sample NLL, route occupancy and cross-layer A/B route reuse. For the 12/24-layer models, export both variants to the same SGLang offload path, fit layer-aware hot layouts under the same GPU FFN byte budget, and measure TTFT, TPOT, throughput, H2D traffic, and peak memory on identical token-ID workloads. The carried model needs a serving adapter that propagates route IDs across layers; the queue does not claim serving results until that adapter passes output parity and KV-cache checks. Compare layer-aware layouts and the current global static layout under the same budget.

An initial three-layer CPU smoke passed identical initial tensors for control/carry, causal prefix invariance, segmented KV-cache decode, and finite B-router gradients. The shared A variants additionally check that adjacent layers refer to the same parameter. The resumable runner's crash and foreign-GPU-process simulations passed. The first real A100 case begins only when the GPU is idle.
