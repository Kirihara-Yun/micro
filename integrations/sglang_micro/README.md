# SGLang adapter for the micro two-stage model

This external model package uses SGLang's request scheduler, KV cache, attention kernel, and HTTP API. It preserves the trained `CausalTransformer` weights and replaces only its execution path. `MICRO_SGLANG_POLICY` selects `resident` or `mapped-pull` candidate access.

From the repository root on the A100 host:

```bash
python integrations/sglang_micro/export.py \
  /data/qinzy/micro-tiles.K7DSKT/train_100m_two/latest.pt \
  /data/qinzy/micro-tiles.K7DSKT/sglang_export

export PYTHONPATH="$PWD/integrations${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_micro
export MICRO_SGLANG_POLICY=mapped-pull
export CUDA_HOME=/usr/local/cuda-12.6
export CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=4

python -m sglang.launch_server \
  --model-path /data/qinzy/micro-tiles.K7DSKT/sglang_export \
  --host 127.0.0.1 --port 31234 \
  --skip-tokenizer-init --dtype bfloat16 \
  --mem-fraction-static 0.2 --disable-cuda-graph
```

The current checkpoint stores token IDs but no tokenizer assets. Send numeric IDs:

```bash
curl -sS http://127.0.0.1:31234/generate \
  -H 'Content-Type: application/json' \
  -d '{"input_ids":[1,2,3,4],"sampling_params":{"temperature":0,"max_new_tokens":4}}'
```

Set `MICRO_SGLANG_POLICY=resident` to use the same engine with the candidate bank in GPU memory. The first `mapped-pull` request compiles the local CUDA extension; exclude it from timing.
