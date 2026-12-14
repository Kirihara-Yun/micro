# ExpertFlow (DAC 2026) 接入评估 — 2026-12-14

## 决定

纳入单卡 MoE 卸载基线，并研究它的路由预测和缓存机制与 A/B 结构的结合。它和当前工作的应用场景直接重合，且已有公开实现与预测器权重。源码已拉到 `baselines/expertflow/`，固定版本 `05fe01591c0abe7b0ac0669ad917b4b2484d98e5`。本记录不将论文中的跨机器数字当成本机对比结果。

## 机制和已有结果

- Routing Path Predictor (RPP)：一次预测多个 MoE 层的专家需求；Expert Cache Engine (ECE)：提前搬运并处理预测失败；Token Scheduler (TS)：按预测路径重新组成批次。
- 论文在一块 A40 48 GB 上测 Switch-32/64/128、Mixtral-8x7B、Qwen1.5-MoE 和 DeepSeek-MoE-16B；报告最高 10 倍吞吐改善及 93.72% GPU 内存减少，均是相对于论文自己的对照配置。
- TS 单独在 Switch-32/64/128 的吞吐收益分别为 1.03/1.15/1.17 倍；所以它是可拆开的系统机制，不必一次接完。

论文：https://arxiv.org/html/2410.17954v2 ；代码：https://github.com/expertflow-dac/expertflow 。

## 本机可复现性核对

- A100 服务器已有完整的 `Mixtral-8x7B-Instruct-v0.1` BF16 权重：index 列出 19 个 safetensors 分片，19 个均在，索引标注总大小 93,405,585,408 字节。该模型本身需要卸载，是比当前小型 A/B 原型更接近目标场景的第一选择。
- 官方 README 提供 Mixtral/XSum 和 Mixtral/WMT16 的 RPP checkpoint ID。远端当前未发现相应的预计算 `prompt_text/decode_ids/decode_pattern/predictor_pattern` 数据目录；benchmark 并非给普通 prompt 即可运行，需要准备这个数据集或改造输入路径。
- 现有 `benchmark_offload.py` 支持 Mixtral、Switch、Qwen1.5-MoE、DeepSeek-MoE；`benchmark_schedule.py` 当前只支持 Switch。Mixtral 可以先比 RPP+ECE，不应把未运行的 TS 算入其结果。
- 当前远端的 DeepSeek-V2-Lite 与代码里的 DeepSeek-MoE-16B 不是一个模型，不能直接复用该构建器。
- 官方入口报告批次总时长、forward 时长、峰值显存和 cache hit；没有直接输出在线服务的 TTFT/TPOT。需要加入同一请求轨迹和计时器，才能与本项目的 SGLang 数据并排。
- 依赖包含 torch 2.9.1、transformers 4.57.3、fairscale 等；在独立环境构建，避免更改现有 KT/SGLang 环境。

## 最短实验链

1. 用本机 Mixtral 权重和官方 Mixtral predictor，准备匹配 XSum 或 WMT16 的预计算路由数据；先跑官方 on-demand cache，再跑 RPP+ECE。固定同一模型、prompt、生成 token、cache 容量和 batch 1/4/8，记录吞吐、GPU 常驻字节、CPU→GPU 字节、命中率和输出校验。
2. 为官方 Mixtral 推理入口增加首 token 与相邻 token 时间戳，测 TTFT/TPOT。沿用已有 KT/Mixtral 环境跑同模型对照，再看 ExpertFlow 相对 KT 的差距及命中率与等待时间的关系。
3. 将 RPP/ECE 的缓存单元从整专家换为 A/B 候选矩阵，分别测 A/B 原型、A/B+预测缓存、A/B+调度。先看实际 H2D 字节和关键路径是否减少，再在可用的同模型权重上比端到端服务性能。
4. Switch 路径单独复现完整 RPP+TS+ECE，辨认 TS 在不同 batch 与专家数下的作用；该结果用于理解调度机制，不和解码器 A/B 直接拼成跨模型胜负。

现有 A/B 12 层 664M 与 KT 的速度结果使用不同权重/路由；它们是现阶段执行路径的证据。与 ExpertFlow 的正式胜负应放在相同模型和卸载预算上测。参考：`reports/2026-12-14/AB_VS_KT_12L.md`。

## 2026-12-14 Mixtral/WMT16 首组 A100 配对

模型为完整 Mixtral-8x7B-Instruct-v0.1 BF16，单张 A100 80GB，batch 4，每层 8 专家中的 4 个常驻，输出 16 token。作者发布的 WMT16 数据集和匹配 RPP checkpoint；两条路径使用同一权重、输入顺序和缓存容量。每方 4 批，首批预热，以下总时长和逐步中位数取后 3 批；共 192 个 teacher-forced 输出位置。运行入口 `integrations/expertflow_micro/run_mixtral_pair.sh`，原始日志远端 `/data/qinzy/expertflow_artifacts/results_pair_b4/`。

数据分片 SHA256：`train-00000` 为 `7f5ffab06b40f30b260757fb3ebc1942872b140b6e70f9513bbe4583192bf604`，`train-00001` 为 `8dd95be9ea3fc65c18881efa8d14d2d36f56b91f1d56e4be71f0a6dc599f00e3`；预测器 `pytorch_model.bin` 为 `bbdf1c545a4deac792c8cc5b31fc211693eee3be93c6b2695af52c7fbb948009`。

| 路径 | 预热后 3 批总时长 | 吞吐 | 首步中位数 | 后续步中位数 | 命中率（作者批次均值） | GPU 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 按需缓存 | 109.636 s | 1.751 tok/s | 2884.8 ms | 2290.0 ms | 54.53% | 47.11 GB |
| 离线预测路由缓存 | 83.350 s | 2.304 tok/s | 1506.0 ms | 1777.4 ms | 58.04% | 45.80 GB |

预测缓存比按需缓存吞吐高 31.5%，后续步中位数低 22.4%；这是真实 A100 测得的缓存路径差异，而非论文移植的数字。这里的首步/后续步是作者 teacher-forced 生成循环内的模型步时长，不是 HTTP 服务的 TTFT/TPOT。两方输出 token 由数据集给定，当前运行尚未核对两条路径的输出 logits。

逐位置检查：后 3 批的 45 个配对解码位置中，预测缓存有 44 个更快；三个批次分别为 15/15、14/15、15/15。因此收益并非某个单独批次的偶然尖峰。原始日志已复制到 `reports/2026-12-14/expertflow_mixtral_pair/`。

源码机制剖析：按需 `ExpertCache._swap` 在换入时同时把 GPU 上的旧专家写回 CPU；`ExpertFlowExpertCache` 为所有专家保留 CPU shadow，换出时无需回写，且用独立流预取。后者还省掉了按需缓存的 4 个 GPU buffer，与两方 GPU 峰值相差约 1.31 GB 的量级一致。因此 31.5% 吞吐差同时含缓存实现、回写流量、预取和命中率因素。已加入 `predict_no_prefetch` 消融，待测同一缓存实现下预取本身的收益。

同一前 16 条请求、top-2 预测的离线路由覆盖率：逐 token 的已选专家召回 45.95%；按 batch/层合并后，实际用到的不同专家有 65.46% 被预测集合覆盖，预测集合精度 75.67%。这解释了为何预取有用却无法消除所有按需搬运。统计脚本 `integrations/expertflow_micro/analyze_route_quality.py`。

每个 batch/层/步实际平均访问 5.22 个不同专家，预测集合平均 4.51 个，而 GPU 每层只有 4 个常驻槽。即使预测更准，批内仍需替换部分专家；这给后续缓存与调度实验提供了直接的容量压力指标。

在 2048 个 batch×层×步位置中，实际专家集合能放进 4 个槽的仅 20.4%；相邻步的实际专家集合平均有 72.0% 的元素沿用。也就是说，既存在可利用的时间局部性，也存在显著批内容量压力。单纯提高预测命中率无法令这组配置的 H2D 搬运归零。

若将每个 token 的候选从 top-2 扩到 top-3/top-4，按 batch 合并的实际专家覆盖率从 65.5% 升至 80.1%/88.6%，但预测集合平均也从 4.51 增到 5.78/6.64 个，超过 4 槽容量更多。下一轮值得测试容量约束下的预取选择，而不只是增加候选数。

作者 benchmark 虽调用 `dataset.shuffle(seed=1234)`，但没有接住返回的数据集，因此本次实际取原顺序前 16 条请求；路由分析也使用这 16 条。
这 16 条里前 13 条的 `prompt_text` 完全相同（`translate French to English: .`）。teacher-forced 解码仍使用各行不同的给定 token 与路由，但真实 greedy 生成会形成重复请求。因此已给真实生成入口加入确定性 `diverse` 选样，另测 16 条不同且长度至少 40 字符的 prompt。

## 同缓存关闭预取消融（后续测得）

用相同 Mixtral 权重、前 16 条请求、batch 4、每层 4 槽和 16-token 输出，只将 `ExpertFlowExpertCache` 的提前预取关闭，得到后 3 批总时长 **55.720 s**、吞吐 **3.446 tok/s**、首步中位数 **1461.5 ms**、后续步中位数 **1161.1 ms**、命中率 **54.53%**、GPU 峰值 **45.80 GB**。GPU 峰值与离线预取版相同。相对作者按需 `ExpertCache`，吞吐为 **1.97×**、后续步降低 49.3%；相对离线路由预取，吞吐为 **1.50×**，即离线预取在这组数据和容量下反而拖慢。

关闭预取时共发生 4985 次按需换入，实测 H2D **1,756,322,856,960 B（约 1.60 TiB）**、D2H 为 0。其命中率与按需 `ExpertCache` 的 54.53% 完全相同；两者速度差主要指向 CPU shadow 消除换出回写与不同执行流/缓冲路径。平均 H2D 约 27.4 GB/输出位置，和 1.16 s 后续步时长量级相符。

离线预取补测得到 H2D **2,660,732,239,872 B**、D2H 为 0、预取换入 2923 次、按需 miss 4629 次；相比关闭预取，H2D 多 **904,409,382,912 B（+51.5%）**，按需 miss 只减少 356 次。补测后 3 批用时 83.182 s，与原测 83.350 s 接近。离线、在线与关闭预取三组的每批最终 top-1 输出 ID 完全相同。补测日志为 `reports/2026-12-14/expertflow_mixtral_pair/predict_offline_count_b4_o4.log`。

作者打印的 `Final hit rate` 是每批结束时“截至当前的累计命中率”再取算术均值；上述 54.53% 使用这一原始口径。按最终计数直接计算，关闭预取路径为 `(10885-4985)/10885 = 54.20%`。

逐位置配对的后 45 个解码步里，关闭预取对按需 `ExpertCache` 和离线预取均为 **45/45 更快**；与离线预取相比的逐位置时延比中位数为 1.516。原始日志已复制到本地 `reports/2026-12-14/expertflow_mixtral_pair/`。

## 在线执行 RPP（teacher-forced token）

把预测器的返回路由真正接入缓存，并给它独立的 KV cache 后，同配置结果为后 3 批 **78.559 s**、**2.444 tok/s**、后续步中位数 **1656.4 ms**、命中率批次均值 **60.26%**、GPU 峰值 **45.82 GB**。所有 4 批的最终 top-1 输出 ID 与关闭预取版逐个相同。累计 H2D **2,458,851,999,744 B**，比关闭预取多 **702,529,142,784 B（+40.0%）**；D2H 为 0，预取换入 2571 次，按需 miss 从 4985 降为 4408 次。虽然命中率更高，但额外预取传输使总时长比关闭预取高 **41.0%**。

本组 RPP 实际在 GPU 上运行，但 token ID 仍来自数据集的 teacher-forced 序列，可以提前交给预测器。下一步实际生成 token 的实验要在模型产出新 token 后再预测其路由；不能把本组首步/后续步直接称为在线服务 TTFT/TPOT。

作者 `benchmark_offload.py` 的 `--is_predict` 会启动 RPP 计算，但 `generate_mixtral.py` 原版未把其返回结果用于预取，且 Future 异常未传播。离线路由版本使用已发布的 `predictor_pattern`；在线版本使用集成补丁中的预测状态、KV cache 与路由反馈修复，已在 A100 测量。

运行兼容补丁还修复了 Mixtral 的预测路由维度、Transformers 4.57.3 的 DynamicCache 接口和单批计时事件，并将每层权重分片读取复用。完整补丁与小模型 KV 冒烟位于 `integrations/expertflow_micro/`。2 层随机 Mixtral 已通过完整前向 + 增量 KV 前向检查。

## 真实 greedy 生成：原始前 16 条请求

`benchmark_greedy.py` 让 Mixtral 真正逐步生成 token。RPP 只能在模型生成当前 token 后获得它，再为下一模型步预取；两种模式均使用 `ExpertFlowExpertCache`、同一 BF16 模型、batch 4、每层 4 槽、16 个新 token，首批预热，后 3 批计入延迟与吞吐。这里的 TTFT/TPOT 是进程内模型生成时间，包含该路径的缓存与预取，不包含 HTTP 服务开销。首 13 条 prompt 相同，故这组代表重复请求负载。日志在 `expertflow_mixtral_pair/greedy_first_*.log`。

| 路径 | TTFT P50 | TPOT P50 | 吞吐 | 最终命中率 | H2D 总量 | GPU 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 同缓存、无预取 | 1506.4 ms | 436.8 ms | 5.870 tok/s | 59.23% | 898.1 GB | 45.797 GB |
| 在线 RPP 预取 | 1576.9 ms | 719.2 ms | 4.139 tok/s | 64.57% | 1298.7 GB | 45.797 GB |

两组 4 批输出 SHA256 逐批一致。在线 RPP 使按需 miss 从 2549 减至 2215，但额外产生 1471 次预取换入，H2D 增加 **44.6%**；TPOT 增加 **64.7%**，吞吐降低 **29.5%**。这与 teacher-forced 消融的方向一致。为避免重复请求主导解释，已另起确定性多样 prompt 配对。

## 真实 greedy 生成：16 条不同长句

从同一 WMT16 数据集以固定种子选择 16 条不同且至少 40 字符的 prompt；索引写在两组 `MICRO_GREEDY_PROMPTS` 日志里。其余配置与上一节相同。两组输出 SHA256 逐批相同。日志为 `expertflow_mixtral_pair/greedy_diverse_*.log`，配对校验入口为 `integrations/expertflow_micro/summarize_greedy.py`。

| 路径 | TTFT P50 | TPOT P50 | 吞吐 | 最终命中率 | H2D / D2H 总量 | GPU 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 作者原始按需缓存 | 3725.0 ms | 2173.2 ms | 1.818 tok/s | 53.87% | 1701.4 / 1701.4 GB | 47.355 GB |
| ExpertFlow 缓存、无预取 | 1872.6 ms | 1107.1 ms | 3.568 tok/s | 53.87% | 1701.4 / 0 GB | 46.043 GB |
| ExpertFlow 缓存、在线 RPP 预取 | 1869.1 ms | 1423.3 ms | 2.867 tok/s | 64.32% | 2128.7 / 0 GB | 46.051 GB |

三组 4 批输出 SHA256 逐批一致。原始按需缓存与 ExpertFlow 无预取缓存命中率、miss 次数和 H2D 字节完全相同；后者消除 **1.701 TB D2H 回写**，TTFT/TPOT 均降低约 **49%**、吞吐提高 **96.3%**。两组执行流与缓冲方式也不同，因此不能将全部延迟差单独归因于回写，但回写字节差已直接测到。

在同一个 ExpertFlow 缓存实现内，在线预取减少 **22.7%** 的按需 miss，却增加 **25.1% H2D**；TPOT 增加 **28.6%**，吞吐降低 **19.6%**。TTFT 两者相差约 0.2%。重复请求与多样请求的结论方向一致：当前逐层预取的额外换入量超过了它省下的按需换入。

### 对 A/B 主线的直接行动

把 ExpertFlow 的 CPU shadow、无回写缓存路径作为 A/B 候选矩阵缓存的实现起点；在相同 GPU 驻留字节预算下测试容量受限的候选预取，并以 H2D 总字节、TPOT、TTFT、吞吐同时验收。当前 Mixtral 结果说明，预测命中率不是足够的预取目标：预取决策必须考虑即将挤出的驻留参数及额外换入成本。A/B 候选矩阵更细，可检验同样预算能否覆盖更多实际路由需求；这仍需在训练后 A/B 模型上实测。
