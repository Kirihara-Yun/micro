# 主线：扩大 A/B 工作单位并与标准 MoE 配对

## 研究问题

两阶段条件专家的 B 路由在 A 计算前已知。我们要验证：在质量可比、模型确实需要搬运权重的条件下，B 权重交付能否与 A 计算重叠，并改善端到端解码。DeepSeek-V2-Lite 是真实专家规模参照，不消费本实验的 A/B 权重；其 TTFT/TPOT 不进入本实验的收益对照。

## 模型与训练控制

保持 6 层、8 组、每组每阶段 16 个候选、context 512、同一数据与 seed `20261130`。扩大组宽时同时扩大 `d_model=8×group_dim`，`n_heads=16`。标准 MoE 的中间维度以总参数量最近为准。

| 组宽 | d_model | A/B 参数 | 标准 MoE 中间维 | MoE 参数 | 参数差 | batch 8 的 B 选中权重 |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 1536 | 236.11M | 448 | 233.83M | 0.97% | 4.5 MiB/层 |
| 256 | 2048 | 384.02M | 608 | 384.12M | 0.03% | 8 MiB/层 |

总参数接近不等于每 token 激活参数或 FLOPs 相同；正式评估需要同时报告质量、激活参数、实测计算量、显存与访存。当前先做 192 维筛选，256 维是后续扩展。

训练入口 [train_v2.py](../../experiments/research_composed_operators/train_v2.py) 已支持形状 CLI 和约束检查；[形状规划脚本](../../experiments/research_composed_operators/plan_wide_ab.py)输出参数与传输字节。[配对任务](../../experiments/research_composed_operators/run_wide192_pair.sh)在 A100 上按同一 50M target tokens、同一学习率日程和数据，先训练 two、再训练 MoE。每步 8×511=4,088 target tokens，12,231 步约 50.000M tokens；每 1,000 步验证并存 checkpoint。单 seed 是筛选，不做最终显著性结论。

## A100 冒烟与开跑状态

BF16 一步训练和验证两变体均通过。batch 8、4 步校准的稳态结果：two 约 7.1K tok/s、峰值 PyTorch 分配 38.8GB；MoE 约 19–20K tok/s、峰值约 7.0GB。这里 MoE 是逐专家 PyTorch 实现，速度比较只用于训练资源规划。第 4 步验证 NLL（9.193 与 9.500）不能作为质量胜负；训练仅 16K tokens，学习率日程也按 4 步结束。

正式配对已在远端 `/data/qinzy/micro-tiles.K7DSKT/sglang_source` 启动；运行目录分别为 `wide192_50m_two`、`wide192_50m_moe`，驱动日志 `wide192_pair_driver.log`。启动后确认 two 到第 46 步、18.8 万 tokens，约 7.1K tok/s。脚本顺序训练以避免两进程争抢单 A100。训练完成后用相同 checkpoint 与固定 token 流调用 `compare_execution.py`，比较 resident、逐阶段交付、联合交付与提前异步 B，先检查 logits 和路由一致，再报告 P50/P95 与真实 H2D 量。

## 决策门槛

1. 50M tokens 后比较 NLL 曲线与终点；若 A/B 明显差于标准 MoE，先优化模型/训练，不用系统速度掩盖质量损失。
2. 若质量接近，测 192 维真实 checkpoint 的顺序交付与 B 预取；强系统基线必须包含“联合路由/交付”和常驻路径。
3. 若局部重叠仍未转化为端到端收益，拆分路由回传、主机选块、DMA、A/B 核与框架提交开销；再决定是否实现单卡请求队列。
