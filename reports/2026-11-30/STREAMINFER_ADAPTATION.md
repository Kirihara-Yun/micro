# StreamInfer 到单卡条件计算原型的适配起点

## 源码与运行边界

SOSP 2026 StreamEP **就是 MoE 工作**，其论文系统 StreamInfer 面向多 GPU 专家并行，打破每层 NCCL 集合通信屏障。作者的 [artifact](https://github.com/MachineLearningSystem/26SOSP-StreamEP-Artifact) 已下载到本机被 Git 忽略的 `baselines/StreamEP-Artifact`，StreamInfer 子模块固定为 `08594f596598b8fb2c838b1d154960ed6a0a442e`。StreamInfer 代码为 Apache-2.0；顶层 artifact 在 Zenodo 标注 CC-BY-4.0。

其 C++ 关键路径在 `csrc/muhelper/layer.cpp` 的 `UnifiedDefraggingLayerScheduler`：每层一个待处理 token 队列，依据当前队列量及相邻流水阶段的历史/待处理量选择下一批。它的通信与部署路径依赖多 GPU、NCCL、ZMQ、UCX、CUDA 和特定 PyTorch/vLLM 版本；作者 artifact 用 dummy 权重执行模型计算并重放真实路由，不是直接可加载本项目 100M-token checkpoint 的单卡引擎。

## 本地第一步适配

[streaminfer_policy.py](../../experiments/research_composed_operators/streaminfer_policy.py)把作者“注意力→专家”的就绪队列打分扩为本项目“注意力→A→B”三节点/层，并保留 lookahead/历史计数与只从非空队列选节点的约束。Python 适配器能在无 CUDA 的本地跑基本队列决策检查。当前只完成**调度策略接口**，没有把 C++/NCCL 系统声称为单卡可用，也没有测得吞吐改善。

下一步接线需要两层：一是请求状态机，把每个请求的 KV cache、层索引和 A/B 中间激活绑定到队列条目；二是异步交付完成事件，只有权重就绪才把条目推入 A/B 计算队列。这样可以沿用 StreamInfer 的“就绪任务推进 + 碎片批次整理”思想，同时把通信边改为本项目 GPU HBM/映射主存/CPU 计算的边。验证顺序为请求输出逐 token 等价 → 混合冷热路由下无死锁与进度 → 同负载吞吐和尾延迟。队列策略先作为基线，研究增量应来自单卡异构执行下新的依赖或物理工作单位。
