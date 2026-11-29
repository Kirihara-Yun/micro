# 固定热点＋映射主存：同 checkpoint 的真实执行

使用 100M-token `two` checkpoint、A100 BF16、自建 PyTorch/CUDA 生成原型。先从 2026-11-29 的固定后续 token 路由校准轨迹，为每层挑出访问最多的 64/256 个候选块，生成 [静态热点布局](static_hot_64_per_layer.npz)。共六层，热点 1.6875 MiB，完整候选表 6.75 MiB。实际测量使用验证集前 8 行，**不与校准轨迹中的 64 行重合**；提示 128 token，各生成 64 token。

新增 [GPU 热点／映射主存混合选择 kernel](../../experiments/research_composed_operators/mapped_hot_extension.cu) 和 [执行策略](../../experiments/research_composed_operators/execution_runtime.py) `mapped-hot`。路由编号留在 GPU；候选在热点表中就读 GPU HBM，否则从映射的 pinned 主存读。独立测试覆盖热点命中与主存回退的 24 种形状／命中率组合，所选矩阵均与纯映射路径逐值相等。短生成及两种顺序的完整生成也均与参考 PyTorch 模型的 token SHA256 一致。

| 测量顺序 | 策略 | TTFT P50 | TPOT P50 / batch step | 64-token 总时延 P50 |
|---|---|---:|---:|---:|
| 映射→热点 | GPU 常规参考 | 5.54 ms | 4.74 ms | 304.68 ms |
| 映射→热点 | 纯映射主存 | 9.81 ms | 4.95 ms | 321.81 ms |
| 映射→热点 | 25% 固定热点＋映射主存 | **5.73 ms** | 4.99 ms | 321.50 ms |
| 热点→映射 | GPU 常规参考 | 5.55 ms | 4.77 ms | 306.79 ms |
| 热点→映射 | 25% 固定热点＋映射主存 | **5.64 ms** | 4.90 ms | 315.05 ms |
| 热点→映射 | 纯映射主存 | 8.79 ms | 4.86 ms | 315.95 ms |

每策略三轮，先预热，表中数值来自 [原顺序](mapped_hot_batch8.log) 和 [换序复测](mapped_hot_batch8_reverse.log)。首 token 改善在换序后保持；TPOT 和完整生成总时延在该小模型上没有稳定的改善，不宣称解码加速。

对与性能测量完全相同的前 8 行提示采集真实贪心路由：[解码 trace](mapped_hot_bench_first8_greedy.npz)和[完整 prefill trace](mapped_hot_bench_first8_prefill.npz)。[命中分析入口](../../experiments/research_composed_operators/measure_hot_coverage.py)按实际选中的候选 ID 统计逻辑读取：

| 阶段 | 纯映射路径的候选读取 | 固定热点后的逻辑主存读取 | 降低 |
|---|---:|---:|---:|
| 完整 prefill，8×128 token | 432.0 MiB | 27.76 MiB | 93.57% |
| 首输出及 63 次增量步，8×64 token | 216.0 MiB | 16.53 MiB | 92.35% |

参见 [prefill 覆盖](mapped_hot_prefill_coverage.json)、[生成轨迹覆盖](mapped_hot_bench_coverage.json)。这是 kernel 代码路径按块宽乘出的**逻辑源读取量**，没有用 PCIe 硬件计数器测链路实际字节；硬件缓存和重复请求可能使实际传输不同。生成轨迹中的“首输出”只记录最后一个 prompt token 在路由器处的选择，完整 prefill 已单列。

**判断：** 质量更好的交换模型确实可以用很小的热点驻留表覆盖绝大多数候选访问；先前 LRU miss 差距不意味着必须搬完整候选表。但在 48×48 的小候选块上，逻辑主存读取减少九成仍没有显著缩短 TPOT。首 token 对较大的 prefill 访问量更敏感。独立形状扫描进一步定位了候选交付成为瓶颈的条件；不能在 6.75 MiB 候选表上宣称容量受限服务优势。

## 独立 CUDA 形状扫描

[脚本](../../experiments/research_composed_operators/profile_mapped_hot.py)固定 8 路请求、4 个组、每组 32 个候选、25% 热点容量，合成约 90% 热点命中，比较纯映射和热点＋映射两个**候选选择 kernel**。下表为 CUDA event 中位数，未包含路由、矩阵乘或完整模型；全部 24 种条件的选中矩阵逐值相等。完整数值在 [原始 JSONL](profile_mapped_hot.jsonl)。

| 矩阵宽度 | 单 token：纯映射 → 热点 | 128-token prefill：纯映射 → 热点 |
|---:|---:|---:|
| 48 | 0.020 → 0.020 ms | 0.516 → 0.090 ms |
| 96 | 0.036 → 0.018 ms | 2.663 → 0.314 ms |
| 192 | 0.104 → 0.018 ms | 11.620 → 1.263 ms |
| 384 | 0.388 → 0.050 ms | 47.505 → 4.729 ms |

这解释了实际模型的 TTFT/TPOT 分化：当前 48×48 单 token 选择几乎没有可节省的时间，但完整 prefill 已有约 0.43 ms/层的 kernel 差距。随着矩阵变宽，单 token 的候选交付成本增加，热点才可能带来可观收益。此扫描只改变合成候选形状，**不构成更大训练模型的质量或端到端加速证据**。下一步应构造容量真正受限、宽候选的同质量模型，验证路由命中率和完整生成时延是否仍成立。

## 与同容量 LRU 的同轨迹对照

用 [对照脚本](../../experiments/research_composed_operators/compare_hot_lru.py)在**相同的两条测量轨迹**上重放每层 64 块的冷启动 LRU，并与此前从独立校准轨迹拟合的固定热点比较。解码逐步访问时，LRU miss 为 **9.40%**，固定热点为 **7.65%**：稳定的热点甚至胜过通用替换策略。完整 prefill 若按阶段、请求、位置把并行选块强行串行化，LRU miss 为 **1.91%**，固定热点为 **6.43%**。后一个结果说明位置之间有很强局部性，但真实 prefill kernel 同时处理整段 token，模拟器的串行 LRU 顺序不能直接转换为可实现的 prefill 时延。两项对照均只是选块 miss，实际执行仍采用固定热点 kernel。

本地与远端测试用相同代码和 checkpoint；远端实验文件放在 `/data/qinzy/micro-tiles.K7DSKT/sglang_source`，未改写远端仓库。第一次远端冒烟因旧 `decode_v2.py` 缺少 `configure` 参数失败；将已在本地的新版放入实验目录后，短生成与完整生成均通过。冒烟原始输出在 [mapped_hot_smoke.log](mapped_hot_smoke.log)。
