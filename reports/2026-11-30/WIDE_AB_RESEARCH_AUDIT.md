# 宽组 A/B：质量对照与执行路径审计

## 三条质量比较线

192 维 A/B 与 MoE 在总参数上接近：236.11M 对 233.83M。但是每 token 的 FFN 激活权重不同：A/B 共享投影和两次组乘共 `3d²+2Gw²=7,667,712`，MoE 的一个专家为 `3dm=2,064,384`，前者约 **3.71 倍**。因此以下控制需要同时保留：

| 对照 | MoE 中间维 | 总参数匹配 | FFN 激活权重匹配 | 用途 |
|---|---:|---|---|---|
| 原始 top-1 MoE | 448 | 是，误差 0.97% | 否 | 历史记录；门控幅度偏弱 |
| 幅度修正 MoE | 448 | 是，误差 0.97% | 否 | 检查质量差距是否源于门控/初始化 |
| 幅度修正、激活匹配 MoE | 1664 | 否，约 503M 总参数 | 是 | 检查质量差距是否源于更多激活计算 |

原始 MoE 50M tokens 终点验证 NLL 6.320，A/B 为 5.137。幅度修正 MoE 12.264M tokens 的验证 NLL 6.271；同预算原始 MoE 6.482，A/B 5.744。这个修正改善了 MoE，尚不能说明差距最终是否还在。激活匹配对照[任务脚本](../../experiments/research_composed_operators/run_wide192_moe_active_matched.sh)已排队：幅度修正 MoE 结束后先做一步显存/反向冒烟，再跑同样 50M tokens。两条新增 MoE 都采用单 seed，作用是筛选质量前沿，不是显著性结论。

实现审查确认 `train_v2.py` 实例化 `model_v2.CausalTransformer`，其 MoE 被替换为 `Top1MoEReference`，训练时逐专家只执行所选项；`model.py` 中历史 `StandardMoEFFN.forward` 是另一条未用于本次训练的稠密路径，不能拿它的代码直接解释本次质量曲线。

## 访存执行入口的正确性

用 A/B 的 50M checkpoint、batch 2、prompt 16、固定 token 流 7 步，对 `compare_execution.py` 的 resident、`staged-joint-pinned` 和 `staged-async-copy` 做了 A100 BF16 冒烟。三策略的所有增量 logits 与参考**逐值相同**，argmax agreement 为 1。CPU 线程数需限为 1：默认 72 线程在当前 pinned 选块路径引起极重主机开销，短冒烟运行超过两分钟仍无结果，故终止并用 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` 重跑。batch 2 的逻辑 H2D 为 14,155,776 bytes/步，常驻为零。

本次一轮 P50（resident 5.76、同步 pinned 13.99、提前异步 18.21 ms/批步）**不能当作性能结论**：测量时另一 MoE 正在同一 A100 上训练，且只有一个短请求流。训练结束后必须隔离 GPU、固定 CPU 线程、交替测量顺序、多轮复测，再拆分主机选块、D2H 路由、H2D 传输和计算。隔离的 192 维阶段探针曾测到 B 上传与 A 计算重叠的局部收益；当前端到端路径尚未展示收益。

## 下一道门槛

质量前沿先看三条 MoE/A/B NLL 曲线；系统前沿只在隔离 GPU 且输出相同的条件下测。若幅度修正且激活匹配的 MoE 追上 A/B，主张必须转向 A/B 在访存可重叠性与缓存工作单位上的系统优势；若完整端到端仍无优势，则回到主机选块和提交路径，不把局部重叠曲线当作论文结论。
