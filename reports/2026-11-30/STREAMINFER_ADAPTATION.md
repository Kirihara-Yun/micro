# StreamInfer 到单卡条件计算原型的适配起点

## 源码与运行边界

SOSP 2026 StreamEP **就是 MoE 工作**，其论文系统 StreamInfer 面向多 GPU 专家并行，打破每层 NCCL 集合通信屏障。作者的 [artifact](https://github.com/MachineLearningSystem/26SOSP-StreamEP-Artifact) 已下载到本机被 Git 忽略的 `baselines/StreamEP-Artifact`，StreamInfer 子模块固定为 `08594f596598b8fb2c838b1d154960ed6a0a442e`。StreamInfer 代码为 Apache-2.0；顶层 artifact 在 Zenodo 标注 CC-BY-4.0。

其 C++ 关键路径在 `csrc/muhelper/layer.cpp` 的 `UnifiedDefraggingLayerScheduler`：每层一个待处理 token 队列，依据当前队列量及相邻流水阶段的历史/待处理量选择下一批。它的通信与部署路径依赖多 GPU、NCCL、ZMQ、UCX、CUDA 和特定 PyTorch/vLLM 版本；作者 artifact 用 dummy 权重执行模型计算并重放真实路由，不是直接可加载本项目 100M-token checkpoint 的单卡引擎。

## 本地第一步适配

[streaminfer_policy.py](../../experiments/research_composed_operators/streaminfer_policy.py)把作者“注意力→专家”的就绪队列打分扩为本项目“注意力→A→B”三节点/层，并保留 lookahead/历史计数与只从非空队列选节点的约束。[streaminfer_single_gpu.py](../../experiments/research_composed_operators/streaminfer_single_gpu.py)已实现单 token 请求状态机：每请求持有独立 KV cache、当前层激活和 A 阶段中间结果；队列按节点取批，A/B 路由与矩阵计算在同节点批处理。CPU 正确性冒烟覆盖三种不同提示长度，输出与原 `CausalTransformer.forward` 在 1e-5 容差内一致，入口见 [smoke_streaminfer_single_gpu.py](../../experiments/research_composed_operators/smoke_streaminfer_single_gpu.py)。

当前实现仍以 Python 驱动队列，注意力逐请求执行，没有冷权重完成事件，因而还不是可用于性能结论的单卡异步引擎。

A100 冒烟：随机小模型 BF16、三个不同上下文长度的请求，与参考前向在既定 BF16 容差内一致。随后用实际 100M-token `two` checkpoint、验证集前 3 行（前缀 32/48/64）、连续 8 步做 [训练权重对照](../../experiments/research_composed_operators/compare_streaminfer_checkpoint.py)。FP32 最大绝对 logits 差 `9.06e-6`，2,304 次 A/B 组路由选择全部一致。BF16 最大绝对 logits 差 `0.125`，2,304 次路由中有 1 次不同：第 8 个解码步、请求 2、第 6 层 B 阶段、第 2 组，参考路径选候选 0，合批队列选候选 8。两种精度下 24 个请求-步的 argmax 均一致。这说明 BF16 合批改变了数值路径，且可能改变专家/候选的需求集合；不能把生成 token 一致写成路由或 logits 逐值一致。

**执行合同**：队列实现目前以 FP32 的路由和输出对齐为正确性基准。BF16 的调度实验需要额外报告路由分歧率，并在比较缓存命中率或冷热访存之前确认两条路径请求的是同一组权重；否则所谓缓存收益会混入数值引起的路由变化。后续可尝试路由 logits 用 FP32 计算、其余矩阵乘保留 BF16，再测这个折中是否消除分歧及其代价。

后续接线重点是异步交付完成事件：只有权重就绪才把条目推入 A/B 计算队列。这样可以沿用 StreamInfer 的“就绪任务推进 + 碎片批次整理”思想，同时把通信边改为本项目 GPU HBM/映射主存/CPU 计算的边。验证顺序为路由与数值对照 → 混合冷热路由下无死锁与进度 → 同负载吞吐和尾延迟。队列策略先作为基线，研究增量应来自单卡异构执行下新的依赖或物理工作单位。
