# micro

> 新工作区（脱离 MECC 仓库）。本仓库记录 MoE 推理 baseline 的复现方法与来源，作为后续工作的起点。

## 目录结构

```
micro/
├── baselines/          # 本地检出，或 A100 上指向 /home/qinzy/baselines/（不入 git）
│   ├── Pregated_MoE    #   ISCA'24 Pre-Gated MoE（第三方）
│   └── ktransformers   #   KTransformers / kt-kernel（第三方）
└── data/ft/            # 软链接 → /data/ft（本机模型权重，不入 git）
```

运行 `python scripts/checkout_baselines.py` 检出原复现使用的两个上游版本，或核对已有的 baseline 目录。A100 上的模型数据路径见各复现记录。双阶段模型的执行层、原生 baseline 入口和同 checkpoint 命令见 [执行框架](experiments/research_composed_operators/EXECUTION.md)。

DAC’27 整专家路径、条件块执行和可复现实验的接入顺序见 [DAC’27 到 micro 工作仓方案](experiments/research_composed_operators/DAC27_TO_MICRO.md)。

## Baseline 复现记录

### 1. Pre-Gated MoE（ISCA'24）

- **来源**：<https://github.com/ranggihwang/Pregated_MoE.git> @ `6b0a666`（2024-05-04）
- **本质**：基于 NVIDIA FasterTransformer 的 T5-MoE（Switch Transformer）pre-gated 推理
- **环境**：Docker `nvcr.io/nvidia/pytorch:22.09-py3`（A100，CUDA 11.8，PyTorch 1.13.0a0）
- **编译**：
  ```bash
  cmake -DSM=80 -DCMAKE_BUILD_TYPE=Release -DBUILD_PYT=ON -DBUILD_MULTI_GPU=ON ..
  make -j
  ```
- **Python 依赖**：`examples/pytorch/t5/requirement.txt`（transformers~=4.31.0、pandas、psutil 等）
- **权重**：HF `google/switch-base-8` 等，经 `scripts/convert.sh` 转换到 `/data/ft/<model>/`
- **验证结果**（冒烟级，batch=1、seq_len=256、iterations=4，非正式 benchmark）：
  - GPU-only：154 tokens/sec
  - Pre-gated：130 tokens/sec（`Max active experts: 1`）

### 2. KTransformers / kt-kernel

- **来源**：<https://github.com/kvcache-ai/ktransformers.git> @ `ca198c5`（2026-11-13）
- **本质**：CPU-GPU 异构 LLM 推理框架，MoE expert 落 CPU 内存 + 量化
- **环境**：conda 环境 `kt`（Python 3.11.18，CPU-only 构建）
- **编译**：
  ```bash
  # 拉子模块
  git submodule update --init --recursive third_party/pybind11 third_party/llama.cpp
  # 依赖（torch==2.9.1 等）+ 构建
  CPUINFER_USE_CUDA=0 CPUINFER_PARALLEL=16 pip install . --no-deps --no-build-isolation
  ```
- **系统依赖**：`libhwloc`（含 libxml2 运行时）、`libnuma`
- **验证结果**：`import kt_kernel` 成功，CPU variant 检测为 `avx512_vbmi`
  （Xeon 8360Y：AVX512F/BW/VNNI/VBMI，无 BF16/AMX）

## 环境注意事项

- 两个 baseline 的编译产物、conda 环境、Docker 镜像均依赖本机绝对路径，迁移需谨慎。
- KTransformers 在 CPU-only 冒烟之后已启用 CUDA 后端并完成 [Mixtral CPU+GPU 端到端复现](experiments/2026-11-22_ktransformers_mixtral_e2e.md)。
