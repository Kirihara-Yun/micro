# 256 维 A/B：12 小时单 A100 实验族

启动时刻北京时间 2026-11-30 22:08；脚本按约 12 小时窗口规划任务，长任务按剩余时间决定是否启动，不在截止时刻强杀进行中的实验。全程串行占用 A100。启动前 `nvidia-smi` 只见 qinzy 的训练 PID 2380608，约 40.0 GiB；未见其他 GPU 计算进程。`/data` 余约 99 GiB。脚本在每项任务前检查 GPU 计算进程，若有其他进程则等待，不抢占、不终止。

| 次序 | 实验 | 预估 | 要回答的问题 |
|---|---|---:|---|
| 1 | 256 维有效 batch 8 从 4.088M 续训至 50M | 剩约 2.9 h | 早期质量差距是否一直消失 |
| 2 | 同检查点 `mapped-serial` vs `mapped-pull`（已排队） | 5–15 min | 提前知道 B 路由的真实重叠收益 |
| 3 | A 计算/B 传输物理窗口，宽 192–512、batch 1/8 | 10–20 min | 可隐藏量随矩阵宽度、batch 如何变化 |
| 4 | 贪心生成 batch 1/8 × prompt 32/128，三策略 3 轮 | 20–60 min | TTFT、TPOT 对负载是否稳定；结果一致性 |
| 5 | 256 维有效 batch 8、同 seed 的幅度修正 MoE 50M | 约 1.5 h | 质量对照恢复同有效 batch |
| 6 | 第二 seed 的 256 维 A/B 50M | 约 3.5 h | A/B 质量与推理机制是否依赖单 seed |
| 7 | 第二 seed 的匹配 MoE 50M（时间允许） | 约 1.5 h | 配对质量顺序是否复现 |

自动任务脚本为 [`run_wide256_12h_family.sh`](../../experiments/research_composed_operators/run_wide256_12h_family.sh)。它等待已有重叠对照结束，逐项记录开始、结束和退出码至 `wide256_12h_family.status`；每项 stdout/stderr 独立落盘。剩余时间不足时跳过长训练。检查点仅存远端，不进 Git。结束后统一检查训练曲线、相同验证样本、生成哈希和 GPU 测量；不能仅凭单个 P50 判断性能结论。

当前已确认：有效 batch 8 的 256 维 A/B 在 4.088M tokens 时 NLL 6.3346，几乎等于 192 维同点 6.3293；旧 256 维 batch 4 为 6.6058。旧 256 维 checkpoint 的 `mapped-pull` TTFT/TPOT 为 131.23/6.12 ms，`staged-async-copy` 为 734.16/26.86 ms。下一项优先隔离 `mapped-pull` 中 A/B 路由提前可知的收益。
