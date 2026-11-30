# DAC 缓存与 A/B 阶段交付的交叉点

## 具体代码观察

DAC checkout `D:/mecc_message/mecc_package/e2e/tiered_engine.py` 的 `LayerExpertCache.load_experts` 在同层 CPU 命中时调用 `batch_prefetch(cpu_uids)`，把请求排到专用 CUDA copy stream；消费第一个专家前调用 `sync_copy()`，其实现为 `_copy_stream.synchronize()`。因此批量预取可减少交付开销，但整个 batch 的拷贝是第一个计算的屏障。SSD Future 也在 `_load_from_ssd(uid)` 消费时等待。该行为适合原始 MoE 的整专家集合；A/B 的两个有序阶段给了运行时更细的消费期限。

当前 micro 的 `staged-async-copy` 已证明同 checkpoint 输出一致，并在 256 维 batch 8 贪心生成中把 TPOT P50 从 29.64 降到 26.72 ms（9.9%）。这条路径的 host 选块/交付仍贵，不能直接代替 DAC 强基线。

## 集成假设

保留 DAC 的三级放置、冷热识别、替换和 SSD Future；把一次 `load_experts(*uids)` 改为一次**带消费阶段的提交**，返回每个阶段独立的 ready event/handle。A 与 B 都由同一个层输入路由，提交时两组精确 ID 均已知。调度顺序先保证 A 所需权重，A ready 后计算流立即消费 A；copy stream/SSD Future 继续交付 B；B 在 A 和固定交换完成后才阻塞。HBM 命中的块 ready 即刻成立。权重在计算流消费结束前保留，pinned staging、在途 GPU 缓冲和 HBM 常驻均计入预算。

关键是 **同一 DAC 缓存状态** 的配对：`DAC-joint` 在所有选中块到齐后开算；`DAC-stage` 允许 A/B 分阶段就绪。另保留 `no-cache-joint`、`no-cache-stage`，形成缓存 × 阶段就绪的 2×2 对照。相同 checkpoint、路由、物理读取量及容量约束下，才能看出 DAC 的缓存收益与阶段重叠是否互补。如果 DAC 已经把 B 交付隐藏在别处，增量收益可能小；收益不能把两个单独百分比简单相加。

机制测量每层记录：A/B 路由完成、SSD 完成、H2D 完成、A 计算开始/结束、B 计算开始/结束、HBM/CPU/SSD 命中和峰值暂存。端到端报告 TTFT、TPOT、吞吐和 P95，在同显存/主存预算下比较。最先用 256 维 checkpoint 验证 CPU→GPU 两级路径，再接真实 SSD miss；训练质量问题单独归因，不混入交付对照。

## 实施顺序

1. 在 micro 中定义 `submit(layer, stage, ids)`、`wait_ready(stage)`、`release(stage)` 的最小交付契约；用现有 checkpoint 和执行器验证路由、logit 与生成一致。
2. 从 DAC 提取缓存命中与替换决策，权重映射为 `(layer, stage, group, candidate)`，先接 HBM/CPU 两级。保留 DAC 原有联合交付作配对。
3. 加入有界 SSD Future；按真实文件布局和物理字节记账。实现按阶段释放缓冲，避免 batch 预取绕过 HBM 额度。
4. 做 2×2 因果消融及三种预算压力点；再对照原生 Pre-Gated MoE、KTransformers 的机制与边界。

这一方案的研究命题是**已知多个精确请求、但消费时间不同的条件专家，怎样让缓存策略与执行依赖共同决定交付期限**。DAC 提供数据所在位置和缓存策略，A/B 提供新的执行依赖；两者需要在同一运行时里测试，不能只把各自实验数字相加。
