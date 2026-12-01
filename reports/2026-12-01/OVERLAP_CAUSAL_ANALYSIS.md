# A/B 提前交付为何只带来很小的 TPOT 收益

## 先统一实验口径

同一 256 维、有效 batch 8、seed 20261130 checkpoint，贪心生成各路径 SHA256 相同。`mapped-serial` 与 `mapped-pull` 读取相同的 pinned CPU 候选表，使用相同的 CUDA mapped 取块 kernel，区别仅在 B 的提交时刻。前者在 A 计算提交后才提交 B；后者在共享投影前，A/B 路由都已知时连续提交 A/B。结果在 [四种负载原始记录](wide256_generate_b8_p32_fixed.jsonl)及同目录其他 `wide256_generate_b*_fixed.jsonl`。

| batch, prompt | serial TPOT ms | 提前 B TPOT ms | 每批步差值 |
|---|---:|---:|---:|
| 1, 32 | 5.057 | 4.749 | 0.307 ms (6.1%) |
| 1, 128 | 5.085 | 4.811 | 0.274 ms (5.4%) |
| 8, 32 | 6.208 | 6.168 | 0.039 ms (0.6%) |
| 8, 128 | 6.270 | 6.217 | 0.052 ms (0.8%) |

此前独立 3 轮 batch 8、prompt 32 重测是 6.190→6.161 ms，差 0.029 ms；两次方向一致。batch 1 的重叠收益明显大于 batch 8，故“收益只有 0.5%”只适用于当时 batch 8 负载，不能泛化所有负载。TTFT 的提前/延后顺序在上述场景不稳定，尚无可靠 TTFT 收益。

## 理论窗口与实现窗口

两个 router 都依赖本层相同输入 `x`，所以 B 路由 ID 可以在 A 计算前确定；但 B 数值计算依赖 A 输出。理想独立 copy engine 下，每层最多隐藏 `min(T_B交付, T_A计算及交换)`，不是整个 B 交付时间；下一层必须等本层 B 输出，无法无条件跨层重叠。

旧 [独立异步拷贝微基准](wide256_overlap_window_fixed.jsonl) 用 pinned 源和 `cudaMemcpyAsync`：宽 256、batch 8 串行 0.474 ms，重叠 0.385 ms，减少 0.089 ms/层。它测的是另一个交付后端，不可直接外推到 mapped 端到端路径。

新增 [同路径微基准](mapped_overlap_window_probe.jsonl) 用真实 `select_mapped` GPU kernel 从 pinned 主存拉取 A/B：宽 256、batch 8 串行 0.780 ms，提前 B 0.768 ms，仅减少 **0.012 ms/层**；六层约 0.074 ms 的量级，与生成中 0.039–0.052 ms/批步接近。宽 384、batch 8 更只有 0.006 ms/层。batch 1、宽 256 时同路径微基准减少 0.026 ms/层，方向上与端到端 batch 1 收益一致，但量值不能直接相加预测。

## 原因判断

1. `mapped_bank_extension.cu` 的 `pull_bf16` 是 CUDA kernel，线程从映射的 pinned 主存读取 `uint4` 并写入 GPU 输出。它不是独立 DMA copy engine 上的 `cudaMemcpyAsync`。B 拉取和 A 的 GPU 计算同时执行时会竞争 SM、访存和调度资源。**这解释了为何独立拷贝微基准的窗口大，而同路径 mapped 微基准很小**；目前还没有 Nsight 时间线将争用进一步拆成 SM、PCIe 和 HBM 各自份额。
2. 实现使用一个 copy stream：A pull 完成后 B pull 才能开始。计算流在 A ready 后才能执行共享投影和 A；因此 B 只能覆盖这段短窗口。B 权重随 batch 增加到 8 MiB/层时，早启动并不能让整个 B pull 躲进 A 计算。
3. 单层收益被六层主干、注意力、路由、输出投影与同步稀释。原 CPU gather 路径的 26 ms→mapped 6 ms 主要是交付机制替换的收益，不能算作架构重叠收益。

结论：**“B 的路由在 A 前已知”在数据依赖上正确，但不足以保证大幅端到端加速。** 要形成强系统主张，需要一个能与 A 真正并行的 B 交付资源，或改变工作粒度/批处理使 A 的可覆盖窗口变长，同时不以额外计算抵消收益。下面用 Nsight 时间线核对实际重叠；后续应测试独立 DMA 交付方案和不同容量压力，不要仅扩大矩阵宽度就预期收益增长。

## Nsight 时间线复核与并行度试探

12 月 1 日在空闲 A100 用 Nsight Systems 捕获宽 256、batch 8 的同路径单层实验，并将 SQLite 轨迹用 [`analyze_mapped_trace.py`](../../experiments/research_composed_operators/analyze_mapped_trace.py) 解析。15 次串行和 15 次提前提交的中位数：

| 项 | 串行 | 提前 B |
|---|---:|---:|
| B mapped pull kernel | 336.9 μs | 336.4 μs |
| A 的首个 GEMM | 10.3 μs | 46.8 μs |
| B pull 与该 GEMM 的 GPU 时间重叠 | 0 | 46.4 μs |

两流**实际同时执行**，并非 event 串行化；但 A 的首个 GEMM 在并行拉取时慢约 4.5 倍，抵消大部分被隐藏的时间。这是最直接的解释证据。Nsight Systems 仅给时间线，不能把 slowdown 精确分摊到 SM、PCIe、HBM 或调度；需硬件计数器进一步归因。原始 SQLite 轨迹保留在 `mapped_trace_b8w256.sqlite`，其分析脚本与单层 probe 在仓库中。

`pull_bf16` 默认在宽 256、batch 8 时启动 2048 个 CTA。新增可选 `MICRO_MAPPED_CTA_CAP` 网格上限，默认 0 保持原逻辑；kernel 改为 grid-stride 循环保证读取字节与结果不变。60 次单层试探：默认提前 B 0.761 ms；CTA 上限 108 为 0.749 ms、54 为 0.757 ms，改善很小。端到端 5 轮生成中，默认 serial/pull TPOT 为 6.195/6.147 ms；108 为 6.197/6.136 ms；54 为 6.207/6.108 ms。虽然早交付相对串行的差值增大，但 resident 路径在不同跑次中也漂移约 0.09 ms，所以不能将这些几十微秒的跨跑次差异直接归因为 CTA 上限。当前证据不支持把调 CTA 当成主线突破。

**研究判断**：目前 mapped 路径的提前 B 收益受制于交付与计算共享 GPU 资源。要重新获得独立 DMA 微基准展示的窗口，必须降低 B 交付对 A 计算的争用，而不增加同 token 的总工作量。下一步值得比较异构搬运引擎、预选择的连续权重 staging、以及 GPU 路由到主机提交的代价；这些都需要端到端和相同 HBM 预算验证。单靠模型“理论上可提前选 B”无法跨过执行资源瓶颈。
