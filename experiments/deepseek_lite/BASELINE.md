# DeepSeek-V2-Lite on the A100

The A100 server already contains the official `DeepSeek-V2-Lite` four-shard BF16 weights at `/data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite` (about 30 GiB). This is the **Lite** checkpoint, not the 236B full DeepSeek-V2. The local `modeling_deepseek.py` differs from its `.bak` by one attention-mask indentation repair; the SGLang run below uses its own built-in model implementation.

The KTransformers SGLang fork in `/home/qinzy/.conda/envs/kt` needs two environment settings on this server: `SGLANG_APPLY_CONFIG_BACKUP=none` to prevent replacing the 27-layer V2 config with a V4 backup, and CUDA 12.6 to compile JIT kernels (`CUDA_HOME`, `CUDAHOSTCXX`, `PATH`). The first uncorrected launch allocated roughly 76 GiB and OOMed because of the config replacement. A corrected launch loaded the actual V2 weights in 13.03 s with 29.55 GiB weight memory.

```bash
env SGLANG_APPLY_CONFIG_BACKUP=none \
    CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=/usr/bin/g++-12 \
    PATH=/usr/local/cuda-12.6/bin:/usr/bin:/bin \
    /home/qinzy/.conda/envs/kt/bin/python -m sglang.launch_server \
    --model-path /data/qinzy/models/deepseek-ai/DeepSeek-V2-Lite \
    --trust-remote-code --tp 1 --context-length 2048 \
    --mem-fraction-static 0.45 --cuda-graph-max-bs 8 \
    --host 127.0.0.1 --port 30123
```

The server returned an 8-token generation (`bright, and we can’t wait`). [Streaming probe](bench_stream.py), one warmup then three 16-token requests to the same prompt, measured median client-observed TTFT **47.6 ms**, mean inter-token interval **5.71 ms**, total **133.2 ms**. These are a first single-request, hot-prefix smoke measurement, not a workload throughput result: the repeated prompt gives prefix-cache hits and the model is fully GPU resident. The one-shot 8-token cold call took 2.08 s including initial runtime overhead. The server was stopped after measurement to free the shared A100.

[Header-only weight inventory](inspect_expert_bank.py) finds **1,664 routed experts** (26 layers × 64), each with three BF16 matrices totaling **17,301,504 bytes ≈ 16.5 MiB**. Routed experts together occupy **28.79 GB decimal**; shared experts occupy another **0.90 GB**. The 6 selected routed experts per layer imply approximately 99 MiB of selected expert payload per layer if none are resident. This is a useful scale for studying transfer and caching; the current 80GB GPU can still hold the full 30GB checkpoint, so an offload comparison must impose a documented HBM budget.

Next experiment: log the 26 MoE layers' six routed expert IDs per token under fixed and greedy continuations; verify output IDs against the unchanged server; construct a limited-HBM expert cache using those exact routes. Compare resident, static hot and on-demand delivery under the same prompt set. Existing A/B queue code is a different model architecture and cannot directly consume DeepSeek's original expert matrices without retraining or distillation.
