# 主线：扩大 A/B 工作单位并与标准 MoE 配对

## 研究问题

两阶段条件专家的 B 路由在 A 计算前已知。我们要验证：在质量可比、模型确实需要搬运权重的条件下，B 权重交付能否与 A 计算重叠，并改善端到端解码。DeepSeek-V2-Lite 是真实专家规模参照，不消费本实验的 A/B 权重；其 TTFT/TPOT 不进入本实验的收益对照。

**主结果口径更新：** 以同一单卡 HBM 预算、同一请求流和相同输出检查下的 TTFT、TPOT、吞吐与尾延迟为中心；NLL 只作质量护栏与结构归因。正式性能主对照是优化后的卸载系统，优先将 DAC 的缓存和交付机制适配到同一 checkpoint；Pre-Gated MoE 与 KTransformers 的原生模型实验作为跨系统参照，不能把不同模型的毫秒数直接排成胜负。全驻留只作性能上界和正确性参照：当全部权重放得进 HBM 时，它本来就不需要权重交付。192 维模型已训完，256 维模型用于增加每次 B 交付的物理工作量。此前排队的“同激活量 MoE”长训练已取消，避免继续把 A100 用在非核心质量对照。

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

256 维配对[任务脚本](../../experiments/research_composed_operators/run_wide256_pair.sh)已在远端排队：等待当前 192 维幅度修正 MoE 完成，先做 batch 4 一步 BF16 显存冒烟，再训练约 50M tokens 的 A/B，最后训练总参数接近、门控幅度修正的 MoE。batch 4 每步 2,044 target tokens，24,462 步约 50.000M tokens。256 维训练完成后优先做隔离 GPU 的端到端 TTFT/TPOT，质量曲线用于解释性能-质量取舍。

## 隔离推理结果与当前运行状态

192 维的[生成原始数据](wide192_generation_isolated.jsonl)已返回：单 A100、batch 8、prompt 32、生成 32 tokens、3 次重复，四条路径输出哈希一致。全驻留 TTFT/TPOT P50 为 **11.12/4.92 ms**；CPU 选块 + 同步 pinned 搬运为 **413.19/17.21 ms**；提前异步 B 为 **408.30/15.72 ms**。异步相对同步降低 TPOT 约 8.7%。全驻留数字只表示这个模型在无容量压力时的性能上界，不是卸载研究的主比较对象。当前同步 pinned 是同 checkpoint 的原型对照，尚不能代表优化后的 DAC 或其他 SOTA。下一步需拆开主机选块、路由回传、H2D 与 GPU 计算，并接入相同预算的强卸载基线。

256 维一步 BF16 训练冒烟通过，峰值 PyTorch 分配约 33.5GB；正式 batch 4 A/B 已到第 399 步、约 81.6 万 tokens，稳态约 4.0K tok/s，峰值约 36.5GB。之后脚本将自动跑总参数匹配 MoE。按当前速度，A/B 单组约 3.5 小时，后续 MoE 还需约一小时量级；实际以持续吞吐和定期验证开销为准。脚本 `set -e`：失败时停下并保留日志/最近 checkpoint，但**没有自动续跑或自动分析**。无需人工持续看管，完成或失败后需检查一次。

## 256 维完成与同样本复核（11 月 30 日晚）

两组 50.000M target tokens 全部完成，checkpoint 已保存。原训练记录中的最终 val NLL：A/B 6.2551，参数匹配且门控幅度修正的 MoE 6.4092，相差 0.1541。A/B 最后四次验证 6.3173→6.2838→6.2578→6.2551，仍在下降。A/B 稳态训练约 3.95K tok/s，MoE 约 9.78K tok/s。这是原型训练速度，不能当成最终推理比较。

原训练验证每次使用 20 个 batch；192 维 batch 8 与 256 维 batch 4 因此抽到不同样本。新增 [`eval_checkpoints_fixed.py`](../../experiments/research_composed_operators/eval_checkpoints_fixed.py) 用验证集前 80 行、共 40,880 个 target tokens、同一 batch 4 对最终 checkpoint 复核：192 维 A/B **5.1627**；256 维 A/B **6.3566**；256 维 MoE **6.5087**。256 维 A/B 相对 MoE 的优势约 0.1520 仍在；192→256 的绝对质量倒退约 1.194，**不是原验证抽样造成**。训练 batch、架构宽度、随机初始化和更新次数同时变化，现阶段不能归因于单一因素。值得优先排查训练稳定性及条件矩阵初始化随宽度的缩放。

同一 256 维 A/B checkpoint 的隔离 GPU 贪心生成：batch 8、prompt 32、new 32、3 rounds，四路径生成 token 哈希完全相同。resident TTFT/TPOT P50 = **17.47/5.14 ms**，staged-joint-pinned = **730.81/29.64 ms**，staged-async-copy = **728.34/26.72 ms**。异步搬运相对联合同步搬运 TPOT 降约 9.9%，但现有 host 选块/交付原型仍是主要障碍。这只是同模型的执行策略测量，尚未与同显存预算的强卸载基线比较。

为隔离有效 batch 的影响，远端运行 `wide256_batch8_probe`：256 维 A/B、`batch=4, accum=2`，保持原数据与 seed，采用与 192 维相同的每步 4,088 target tokens、12,231 步 LR 日程及 500 步 warmup；先在第 1,000 步（4.088M tokens）停止并验证，再从 checkpoint 续训。

### 有效 batch 对照和 GPU 选取路径

第 1,000 步结果：256 维有效 batch 8 (`batch=4, accum=2`) 的 val NLL **6.3346**；原 256 维 batch 4 在同 4.088M tokens 点为 **6.6058**；192 维有效 batch 8 同点为 **6.3293**。当前证据将早期质量差距指向有效 batch/更新日程，而非单纯的宽度；已从第 1,000 步 checkpoint 续训到原定 50M tokens，最终结果待回收。此对照同时改变了每 token 的优化器更新次数，因此尚不能将差距单独归因于梯度噪声。

同一旧 256 维 checkpoint 的第二组隔离生成（batch 8, prompt 32, new 32, 3 rounds）：`staged-async-copy` TTFT/TPOT P50 **734.16/26.86 ms**，`mapped-pull` **131.23/6.12 ms**。映射主存路径保持候选表在 CPU，GPU 按路由直接选取所需矩阵，免去 CPU 索引回传与主机 gather；两路径生成哈希一致。此前 256 维阶段 profiler 中主机 gather 占约 **3.24 ms/层**，解释了大量端到端差距。`mapped-pull` 已提前提交 B 交付，因此新增 `mapped-serial`：相同路由与读取字节，仅在 A 计算提交后才发 B。该成对测量已排在 batch 8 续训之后，以隔离 GPU 测架构的重叠收益。

## 进行中的对照修正（同日）

原始 MoE 到 3,270 万 tokens 的验证 NLL 仍约 6.477；同预算 A/B 为 5.305。检查发现当前 top-1 MoE 的所选专家输出乘以约 `1/8` 的 softmax 概率，`down` 矩阵又按 `1/sqrt(2E)` 缩小初始化；而 A/B 初始化特意用候选数补偿了门控缩放。因此这条参数匹配 MoE 可能被初始化和门控幅度削弱，不能直接把质量差距归因于 A/B 结构。

为保留原始跑次，新增可选的 `moe_gate_scale` 与 `moe_down_init_scale`，默认值都是 1、不改变既有 checkpoint。新增对照取 8 与 4，在相同初始随机权重下将 MoE FFN 初始输出放大 32 倍，同时保留 router 梯度；[CPU 审计](../../experiments/research_composed_operators/audit_moe_scale.py)通过。该对照脚本[排队运行](../../experiments/research_composed_operators/run_wide192_moe_scaled.sh)：等待原始 MoE 完成后，再按同样的 50M tokens、数据和 seed 重训。这个幅度修正是更强对照的第一步，仍需看完整 NLL 曲线和与常见 MoE 门控实现的关系。
