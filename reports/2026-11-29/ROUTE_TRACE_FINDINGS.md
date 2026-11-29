# A/B 路由轨迹的第一轮观测

2026-11-29；使用 100M-token 配对 checkpoint（`two` 与 `two_no_swap`，均 step 3058），同一验证集、同一 64 个随机行（seed 20261129）、每行前 128 token、A100 BF16。采集脚本是 [trace_routes.py](../../experiments/research_composed_operators/trace_routes.py)，分析与绘图脚本是 [analyze_routes.py](../../experiments/research_composed_operators/analyze_routes.py) 和 [plot_route_study.py](../../experiments/research_composed_operators/plot_route_study.py)。两组 trace 的 token SHA256 均为 `294f77759cdc0a6f5c2f040d7c4d1fe996522ccce38a39e5ce4cfa1e1d677ce02`。

![路由熵与缓存曲线](route_traces/route_comparison.png)

| checkpoint | 验证 NLL（既有 100M 结果） | A/B 各层各组平均路由熵 | top-1 候选平均占比 | 每层缓存 64/256 个候选块时 LRU miss |
|---|---:|---:|---:|---:|
| 跨组交换 `two` | 4.6415 | 1.241 bit | 76.8% | 2.30% |
| 恒等映射 `two_no_swap` | 4.6618 | 1.003 bit | 79.9% | 1.12% |

第一层和第二层（索引 0、1）反而是恒等映射的路由熵更高；从索引 2 开始，跨组交换的路由熵更高。随机行与验证集开头 64 行的 `two` 结果相近：64/256 容量下 LRU miss 分别约 2.30% 和 2.25%。这说明结果不是仅由验证集最前面的一个文本片段造成。

**模拟器修订：** 初版把访问错误地排成“每个 token 的 A、B 交替”。真实原型对一个 batch 先访问所有 token 的 A，再访问所有 token 的 B；本文件的缓存数值已经按 batch/阶段顺序从原始路由轨迹重算。路由熵与原始选择 ID 未改变。上述缓存结果仍是串行 LRU 抽象，GPU kernel 的实际并行访存顺序不由它表示。

该结果提出一个新问题：跨组交换改善质量的同时，是否让有用的候选访问更分散，从而提高给定 HBM 预算下的交付量？目前只能说两种模型在这些指标上**相关**。不能由此断言交换直接造成 miss 增加；训练后模型参数和隐藏状态都已变化。这里是验证集教师强制完整因果前向，不是模型自生成的 decode 路由；LRU 仅为离线 trace 模拟，不含 DMA、映射主存、缓存元数据和执行时间。单个 100M 种子也不足以推断普遍的质量—局部性前沿。

最有判别力的下一步：① 在相同两个 checkpoint 上采集真正 greedy decode 路由；② 增加 `single` 与标准 MoE 的同预算 trace；③ 做多个 checkpoint/训练种子；④ 在同一个训练好的 `two` checkpoint 上改变缓存策略与容量，避免模型差异干扰系统归因；⑤ 训练一个轻量局部性正则的配对模型，直接测量质量与 miss 是否可同时改善。若正则只降低路由熵并损害 NLL，就不把它作为主方案。

原始证据：[交换模型 trace](route_traces/routes_100m_val_random64x128.npz) · [无交换 trace](route_traces/routes_100m_no_swap_random64x128.npz) · [交换模型汇总](route_traces/routes_100m_val_random64x128_summary.json) · [无交换汇总](route_traces/routes_100m_no_swap_random64x128_summary.json)。另保留验证集开头 64 行的 [trace](route_traces/routes_100m_val_64x128.npz) 和 [汇总](route_traces/routes_100m_val_64x128_summary.json)。
