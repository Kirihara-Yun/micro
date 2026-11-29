# 双阶段模型的执行框架

## 原生 baseline

在仓库根目录运行 `python scripts/checkout_baselines.py`，检出并核对原复现使用的两个固定版本。已有目录会保留。KTransformers 原生构建所需的子模块按上游固定提交初始化。

```bash
git -C baselines/ktransformers submodule update --init --depth 1
```

| 系统 | 源码接入点 | 原生运行入口 |
|---|---|---|
| Pre-Gated MoE | `src/fastertransformer/models/t5/T5Decoder.cc` 中的路由和 `src/fastertransformer/utils/fetcher.cc` 中的权重搬运 | [Switch 四方法脚本](../../scripts/run_pregated_methods.sh) |
| KTransformers | `third_party/sglang/python/sglang/srt/layers/moe/kt_ep_wrapper.py` 的 dispatch 和 `kt-kernel/python/utils/llamafile.py` 的 CPU 专家 | [Mixtral 启动命令](../2026-11-22_ktransformers_mixtral_e2e.md#4-复现命令) |

两条原生入口各自使用原有模型、权重布局和环境。Pre-Gated 的 T5 专家和 KT 的 Mixtral SwiGLU 专家都需要适配，才能消费本项目的分组矩阵。

## 同 checkpoint 的执行实验

`execution_runtime.py` 在读入 checkpoint 后替换执行层。模型的权重、门控和交换索引取自 checkpoint。下列四个策略使用 PyTorch；其中顺序搬运和 CPU 计算用于隔离两条原生 baseline 的核心机制。原生系统的性能仍由其各自入口测量。

| 策略 | 权重位置和调度 |
|---|---|
| `resident` | 候选块全驻设备，两阶段依次路由和计算 |
| `stage-copy` | 候选块留在主机，每阶段路由后选块，搬到设备再算 |
| `cpu-blocks` | 候选块留在主机，逐阶段下发激活和索引，CPU 做选块和组内矩阵乘，返回结果 |
| `joint-copy` | 两个路由器都读层输入，先拿齐两阶段索引，再批量取出两阶段权重并一次发往设备，继续按原交换顺序计算 |

联合请求利用了双阶段模型已有的数据依赖。它把每层的两次索引下发和两次权重上传各合成一次，选中权重的有效载荷相同。当前实现同步搬运。两阶段提前拿齐也可能拉长第一阶段开始前的等待，或者增加暂存峰值。`stage-copy` 和 `joint-copy` 的直接对照可以测这项取舍。

```bash
cd experiments/research_composed_operators
python compare_execution.py --checkpoint logs/v2_swap_ablation_two_20261123/latest.pt \
  --prompts data/val.npy --device cuda --bf16
```

入口先用已有模型实现校验所有增量 logits，再用同一段固定 token 流测各策略的 KV-cache 前向 P50/P95。固定 token 让策略之间的输入一致，计时只含增量模型调用及同步。CUDA 输出包括显存分配峰值、主机候选表大小及显式逻辑传输字节。峰值包含 prefill；逻辑传输字节根据张量求出。CUDA 延迟、数值误差和实际传输时间需在 A100 上验证。

CUDA 默认测全驻留、逐阶段和联合同步。用 `--policies cpu-blocks` 单独检查跨设备路径；此路径在 A100 BF16 先导实验中超出了默认容差。显式传入 `--policies stage-pinned joint-pinned async-copy` 可比较 batch=1 decode 的三个额外对照。三组都一次计算路由、读取同一批选中矩阵并 pin。分别逐阶段同步搬运、整批同步搬运、分阶段异步搬运。异步用一个 copy stream 按阶段提交，计算流只等待当前阶段的数据。Prefill 使用同步联合路径。实验结果与 DAC 接入顺序见 [工作仓方案](DAC27_TO_MICRO.md)。

`staged-joint-pinned` 和 `staged-async-copy` 把选中的 CPU 候选直接写入新 pinned 缓冲，省去对临时 pageable 张量的再次 pin。后一策略还在共享投影前提交两阶段传输。`--decode-batch-size` 将相同数量的固定请求按批执行；它不改变逐请求的提示和目标 token。两种 staged 路径与参考增量 logits 在 A100 BF16 上逐次相同。当前 48 维条件块的端到端异步路径仍慢于同步路径，见 [研究记录](../../reports/2026-11-29/COMPOSABLE_EXPERT_RESEARCH.md)。

`mapped-pull` 把候选表固定在主存，使用 GPU 路由编号和 CUDA 映射主存 kernel 直接交付选中权重。首次运行编译 `mapped_bank_extension.cu`；A100 环境设置 `CUDA_HOME=/usr/local/cuda-12.4`、`CUDAHOSTCXX=/usr/bin/g++-12` 和 `TORCH_CUDA_ARCH_LIST=8.0`。入口沿用 `compare_execution.py --policies mapped-pull staged-joint-pinned`。完整对照及复现条件见同一份[本地研究记录](../../reports/2026-11-29/COMPOSABLE_EXPERT_RESEARCH.md)。
