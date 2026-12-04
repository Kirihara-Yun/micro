# 请求分组的确定性推理复核

北京时间 2026-12-04，在同一 DeepSeek-V2-Lite checkpoint、同一 32 条请求、batch 8、每请求 64 token 下，单独启用 SGLang `--enable-deterministic-inference` 做路由与未插桩计时复核。服务结束后已停止，A100 显存释放。

默认执行下，首轮随机/语义/路由亲和三种分组有部分请求在后续 token 上分歧；复核材料见 [`V2_COHORT_REP1.md`](V2_COHORT_REP1.md)。确定性模式下，三种分组的 **32/32 条完整 64-token 输出全部相同**，未插桩三轮的输出 hash 也一致。逐请求输出及时间记录见 `cohort_deterministic_audit/timing_outputs.json`、`timing.json` 和两份 summary。

| 分组 | TTFT P50 | TPOT P50 | 吞吐 |
|---|---:|---:|---:|
| 随机 | 141.94 ms | 21.39 ms | 341.7 tok/s |
| 语义 | 142.34 ms | 21.31 ms | 343.5 tok/s |
| 路由亲和 | 141.40 ms | 21.12 ms | 345.1 tok/s |

在固定生成输出的条件下，路由亲和分组仍沿着“更少不同专家、更短 TPOT”的方向变化。确定性执行与默认执行采用不同的算子路径且整体较慢，两套数据分别保留。后续可以研究既保留稳定输出又保有高效算子的实现，同时继续寻找幅度更大的参数工作集设计。
