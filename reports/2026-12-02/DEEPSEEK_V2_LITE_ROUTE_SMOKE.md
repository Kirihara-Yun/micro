# DeepSeek-V2-Lite 单卡真实路由采集：首轮结果

北京时间 2026-12-02，A100 80 GB PCIe，官方 DeepSeek-V2-Lite BF16 checkpoint，KTransformers 所带 SGLang，TP=1。仅为路由画像：服务以 `--disable-cuda-graph` 启动，`trace_bootstrap/sitecustomize.py` 在 `TopK` 后同步读取 routed expert IDs。该同步会改变耗时，因此本轮**不报告插桩服务的 TTFT/TPOT**。服务在实验结束后停止，显存释放。

## 正确性与采样

- 记录 26 个 MoE 层的 top-6 routed expert IDs；过滤填充项和融合的 shared expert。分析脚本按 `(layer, expert)` 统计，不会把不同层的同号专家当成同一权重。
- batch 8，每条请求生成 8 token，温度 0。相似提示词组与八主题提示词组均无前缀缓存命中。解码记录各有 `26 层 × 8 步 = 208` 个 layer-step 事件，每事件 `8 token × 6 experts = 48` 次专家使用。
- 相似提示词组在有插桩和无插桩的两次服务上，八条请求的输出 token IDs 逐条一致。原始响应见 `v2_route_smoke/response_b8*.json`。
- 八主题组的解码事件按每次调用的 8 token 行数筛选；预填充和启动热身调用未计入下表。

## 解码参数工作集

| batch 8 请求组成 | 专家使用次数 | 不同 `(层, 专家)` 的 layer-step 需求总数 | 每层每步平均不同专家 | 批内重复率 | 最多不同专家/层步 |
|---|---:|---:|---:|---:|---:|
| 相似提示词 | 9,984 | 2,156 | 10.37 / 48 | 78.4% | 14 |
| 八个不同主题 | 9,984 | 5,623 | 27.03 / 48 | 43.7% | 38 |

以 checkpoint 中每个 BF16 routed expert 的 17,301,504 字节为单位，逐 token 搬运的理论载荷是 160.9 GiB；先按批去重则分别是 34.7 / 90.6 GiB。它们是**需求字节的上界式核算**，不是实际 PCIe 流量或推理时延，因为专家可以驻留或跨步缓存。

分析脚本的理想 LRU 回放：在 8 GiB 的 routed-expert 缓存容量下，相似/不同主题组分别需要 19.8 / 88.3 GiB 的冷启动读取；16 GiB 下分别为 14.9 / 39.4 GiB。此模型忽略交付延迟、拷贝与计算重叠、碎片及缓冲区占用，只用于选缓存预算与实验负载。原始轨迹及分析结果分别见 `v2_route_smoke/trace_b8_decode.jsonl`、`v2_route_smoke/analysis_b8_decode.json`、`v2_route_diverse/trace_decode.jsonl`、`v2_route_diverse/analysis_decode.json`。

## 下一步

真实路由显示批内合并很有空间，但空间随请求相关性大幅变化。下一步把相同 checkpoint 接入固定 HBM 预算的整专家缓存和去重交付，测**实际** H2D 字节、TTFT、TPOT，以及混合到达负载。先做不改变模型权重的同模型对照，再把模型结构设计接到已确认的关键路径上。
