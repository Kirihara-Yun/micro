# 与 A/B 权重交付重叠最相关的顶会工作

## 为什么“路由提前已知”没有自动产生大幅加速

我们的 256 维、batch 8、六层模型，`mapped-serial` TPOT 约 6.20 ms，提前 B 的 `mapped-pull` 约 6.15 ms；[Nsight 实验](OVERLAP_CAUSAL_ANALYSIS.md)发现 B pull 的约 337 μs 与 A 的第一个 GEMM 并发时，该 GEMM 中位时间从 10.3 μs 涨至 46.8 μs。两流在时间上重叠，却互相拖慢。更深一层，A 的计算窗口只有几十微秒，而 B pull 为数百微秒；即便完全独立，单层能隐藏的也只是 A 的那一小段，不是整个 B 交付。旧的独立 `cudaMemcpyAsync` 单层微基准最多观察到 0.089 ms 缩短；六层粗略相加 0.534 ms，相对 6.20 ms 也只约 8.6%，远不是数量级加速。这个相加是宽松的机制参照，不能作为严格端到端上界。**更直接的同实现参照**是全驻留约 5.05 ms：若把交付损失全部消除并达到这个参考点，相对 6.20 ms 约降低 18.5% 的 TPOT（约 1.23× 速度）；只隐藏 B 的一部分通常更少。它不是所有未来实现的数学上界。

## 直接相关的已发表论文

| 工作 | 已解决的问题 | 对我们这次现象的解释 / 借鉴 |
|---|---|---|
| [COMET, MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/file/e27ea0cd50b798ff8942caf9203f0992-Paper-Conference.pdf) | 分布式 MoE 中通信与专家计算的细粒度重叠；论文指出粗粒度、分 stream 的流水线会损伤计算效率，硬件资源分配不确定。以 thread block 专门化和动态任务分配改善，报告单层 1.96×、端到端平均 1.71×。 | 与我们 Nsight 的“B pull 与 GEMM 同时运行但 GEMM 变慢”最相近。其通信是 GPU 间 token all-to-all，非我们的 PCIe 主存权重读取；数字不可直接迁移。仅做 stream 调度不足以保证收益。 |
| [Lancet, MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/file/339caf45a6fa281cae8adc6465343464-Paper-Conference.pdf) | 原有 MoE 通信与专家计算的局部窗口不足，把重叠范围扩大到非 MoE 计算和整个训练图；即便非重叠通信最多减 77%，端到端最高加速 1.3×。 | 说明把重叠窗口限制在 A 这一个小阶段，收益天花板可能本就低；应分析更大依赖图，而不是只增加 stream。训练、多 GPU all-to-all 与我们推理、单 GPU 权重卸载不同。 |
| [Pre-Gated MoE, ISCA 2024](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/05/isca24_pregated_moe_camera_ready.pdf) | 改 gate 语义，使当前 MoE 块提前选下一块专家，将预取窗口扩展至跨层专家和非 MoE 计算；只迁移激活专家。 | 它的窗口比我们“本层 A 算 B 搬”长得多，是更直接的单 GPU 卸载参照。只强调提前得知 B 不是充分创新；必须报告窗口长度、交付字节、驻留预算和实际被隐藏的关键路径时间。 |
| [Overlap Communication with Dependent Computation via Decomposition, ASPLOS 2023](https://sigplan-pages.sigplan.hosting.acm.org/OpenTOC/asplos23-1.html) | 把依赖的通信与计算共同分解为更细粒度操作，在 TPU 大模型并行中报告 1.14–1.38× 吞吐。 | “把依赖计算拆开以制造重叠”已有顶会先例。我们的特殊性若成立，应来自条件专家权重与单机容量约束的系统/模型协同，而非仅声称 A/B 拆分可重叠。 |

作为硬件语义参照，[NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)说明离散 GPU 的 mapped pinned host memory 只在特定访问模式有利，直接访问与预拷贝到显存是不同执行路径。我们过去把 `cudaMemcpyAsync` 微基准直接外推到 mapped kernel，是口径错误；此点已经用同路径实验纠正。

## 对主线的修正

当前最有价值的命题从“B 已知所以显著重叠”变为：**条件专家模型怎样提供足够长、且物理资源互不争用的准确权重交付窗口？** 要回答它，至少需要两个独立设计轴：

1. **依赖轴**：当前仅有本层 A 的几十微秒窗口。探索更早但准确的路由，或更广的计算图调度；必须比较 Pre-Gated MoE，不把已有跨层预门控重做一遍。
2. **资源轴**：mapped kernel 用 SM 从 PCIe 主存读权重，会拖慢并发 GEMM。探索独立 DMA、分块 staging、或更细粒度的资源分配；必须与 COMET 式资源专门化思路区分。

两个轴同时满足，才可能把此前独立拷贝微基准的潜力变成 TPOT/TTFT 收益。下一阶段的实验应先给出同一 checkpoint、相同读取字节与显存预算下，每层 `B ready`、`A start/end`、`B start` 的时间线，再改交付路径。若跨层窗口不能比 Pre-Gated MoE 带来新能力，或独立交付不能显著缩短端到端关键路径，就不应把当前 A/B 重叠作为论文主结果。
