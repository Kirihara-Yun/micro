# DeepSeek-V2-Lite within-expert neuron probe

## Question

For the *actual routed inputs* of the local DeepSeek-V2-Lite checkpoint, how much of a selected expert's gate magnitude and output is carried by its highest-magnitude neurons? How does progressively retaining those neurons change whole-model token NLL? This supplies a replacement for the current A/B Motivation slide's B-route heatmap.

## Measurement

`mone_neuron_probe.py` uses the unmodified official BF16 checkpoint. For each selected expert, it computes `G = SiLU(W_gate x)` and ranks neuron rows by `abs(G)`, as in the [MoNE paper](https://arxiv.org/pdf/2510.05781). Profiled layers 1, 13, and 26 record the median fraction of `sum(abs(G))` retained and the expert-output relative L2 error/cosine at 10/20/30/50/70/100% retention. The second pass masks all routed experts at each ratio and reports next-token NLL over the **same** texts. A random 30% neuron mask is the control.

This measures functional sparsity. The mask is applied after the dense gate projection, and the prototype still computes dense matrices, so its timing or resident bytes must not be presented as an offload speedup.

## Run on the A100 host

Wait for an idle GPU; do not interrupt another user's process. Use the existing `llama-onnx` environment, which has previously loaded DeepSeek-V2-Lite through Hugging Face Transformers.

```bash
cd /home/qinzy/micro
/home/qinzy/.conda/envs/llama-onnx/bin/python experiments/deepseek_lite/mone_neuron_probe.py --self-test
OMP_NUM_THREADS=8 /home/qinzy/.conda/envs/llama-onnx/bin/python experiments/deepseek_lite/mone_neuron_probe.py \
  --model /data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite \
  --output experiments/deepseek_lite/results/mone_neuron_probe_v2_lite.json \
  --texts 8 --max-length 128 --rows-per-layer 128
```

The script writes the profile first and checkpoints JSON after each ablation ratio. If the HF loader fails, return the complete error and package versions; do not change the model implementation or substitute another checkpoint silently.

## Return

Commit the JSON and a short report with model/checkpoint identity, text source, software versions, GPU occupancy, 30%/50% gate mass and output error by layer, NLL at each ratio, and the random 30% control. Note any dropout/precision or loading differences. The result slide should use only this measured curve and correctly identify whether the 30% point retains quality on **our** workload.
