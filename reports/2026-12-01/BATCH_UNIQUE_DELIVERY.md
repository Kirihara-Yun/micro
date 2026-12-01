# 批内唯一候选交付：从重叠时间转向减少跨设备读取

## 研究问题

前一轮发现，同一 A/B 推理路径上提前交付 B，在 batch 8 只降低约 0.6–0.8% TPOT。Nsight 时间线显示 B 的 mapped 主存读取确实与 A 的 GEMM 同时执行，但 GEMM 从 10.3 μs 延长到 46.8 μs。增加重叠窗口会加剧资源争用。于是先问：同一解码步里，多个请求是否反复从 CPU 读取**同一份**候选矩阵？

当前模型每层 A/B 各有 8 组、每组 16 个 256×256 BF16 候选矩阵。batch 8 时，旧 mapped kernel 对每个 `(请求, 组, 阶段)` 都读一次；两阶段六层合计每步逻辑上请求 96 MiB 矩阵数据。这里的“逻辑读取字节”按矩阵请求计数，并非硬件 PCIe 计数器测得的物理流量。

## 实际路由

使用 `wide256_batch8_probe/latest.pt`，BF16，验证集输入前 32 token，贪心生成 32 token；记录 31 个解码步、六层、A/B 两阶段的**实际批量生成**路由。脚本 [`export_routes.py`](../../experiments/research_composed_operators/export_routes.py) 导出逐请求选项，脚本 [`analyze_batch_route_reuse.py`](../../experiments/research_composed_operators/analyze_batch_route_reuse.py) 计算同一步同层同组唯一候选数。

| batch | A 每组唯一候选均值 | B 每组唯一候选均值 | A 重复选择 | B 重复选择 |
|---:|---:|---:|---:|---:|
| 8 | 4.145 / 8 | 4.127 / 8 | 48.19% | 48.41% |
| 16 | 5.737 / 16 | 5.663 / 16 | 64.15% | 64.60% |

batch 8 另两个固定 token 流窗口的重复选择约 49.5–51.0%，与贪心生成同量级。若 16 个候选被均匀独立选中，batch 8 理论重复比例仅 19.34%，batch 16 为 35.61%；实际更高，表明路由有明显集中。原始路由：[`batch 8 贪心`](wide256_routes_batch8_greedy.jsonl)、[`batch 16 贪心`](wide256_routes_batch16_greedy.jsonl)、[`batch 8 固定流 0`](wide256_routes_batch8.jsonl)、[`固定流 8`](wide256_routes_batch8_offset8.jsonl)。

## 最小实现与配对测量

新增 `mapped-dedup` 交付路径。每个解码步由同组选同一候选的首个请求从 pinned CPU 表读取矩阵，随后请求从首个请求已在 GPU 的结果复制。选择条件只看 GPU 上的路由 ID；不改变 checkpoint、router、矩阵计算或 token 顺序。多 token 前向走旧 kernel。实现位于 [`mapped_bank_extension.cu`](../../experiments/research_composed_operators/mapped_bank_extension.cu) 和 [`execution_runtime.py`](../../experiments/research_composed_operators/execution_runtime.py)。A100 上三种形状、两阶段的选中矩阵均与旧 kernel **逐元素 bit-exact**；实际生成的 token SHA256 在各配对路径一致。

| batch | mapped-pull TPOT P50 | mapped-dedup TPOT P50 | 降低 | 备注 |
|---:|---:|---:|---:|---|
| 1 | 4.762 ms | 4.744 ms | 0.4% | 无批内复用；差值接近漂移 |
| 4 | 5.204 ms | 5.188 ms | 0.3% | 旧路径尚未显著受传输压制 |
| 8 | 6.143 ms | 5.555 ms | 9.6% | 三轮，旧路径先测 |
| 8 | 6.155 ms | 5.457 ms | 11.3% | 五轮，新路径先测 |
| 16 | 10.373 ms | 5.829 ms | **43.8%** | 三轮，旧路径先测 |

以上均是相同 checkpoint、32 token prompt、32 token 生成、单块连续批量贪心生成、A100 BF16 的**原型端到端解码步时间**。batch 8 首轮的 TTFT 130.68→130.58 ms，batch 16 为 262.97→264.73 ms；预填充仍走旧 kernel，因此 TTFT 没有改善。详细原始记录在同目录 `wide256_mapped_dedup_b{1,4,16}*.log` 和 `wide256_mapped_dedup_b8_v2.log`、`wide256_mapped_dedup_b8_reverse.log`。最早一次未设置 CUDAHOSTCXX 的编译失败不参与数据分析。

batch 16 的逻辑唯一矩阵请求比逐 token 请求少约 64%；TPOT 却只少 44%，因为第二次 GPU 复制、A/B 计算、注意力和调度仍耗时。这里没有硬件 PCIe 字节计数器，因此“减少实际 PCIe 流量 64%”尚不能直接下结论。与旧提前 B 的小幅收益形成对照的是：**去掉重复交付在高并发时直接缩短关键路径**。

## 文献位置与下一步

“一个批次只加载被激活的专家”已有明确先例：[SiDA-MoE，MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf) 按当前批次激活专家动态装卸；[Brainstorm，OSDI 2023](https://www.usenix.org/system/files/osdi23-cui.pdf) 对 MoE 路由的相关性和部署位置做优化。因此本实验验证的是本原型执行路径中的真实瓶颈，不能把批内去重单独作为论文创新。

更有价值的问题是：A/B 两个已知路由的参数阶段，能否以**唯一候选集合**为单位同时安排交付、计算与交换，既避免重复 CPU 读取，也避免现在每请求各生成一份 GPU 矩阵和逐请求小 GEMM？需要与已有按专家分组执行、公认强卸载基线比较，并在容量受限而 resident 不可行的模型上测 TTFT、TPOT、吞吐与显存预算。当前 256 维模型全驻留可运行，因而不能把这组速度提升外推到 DeepSeek-V2。
