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

| 路径 | 预热后 3 批总时长 | 吞吐 | 首步中位数 | 后续步中位数 | 累计命中率 | GPU 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 按需缓存 | 109.636 s | 1.751 tok/s | 2884.8 ms | 2290.0 ms | 54.53% | 47.11 GB |
| 离线预测路由缓存 | 83.350 s | 2.304 tok/s | 1506.0 ms | 1777.4 ms | 58.04% | 45.80 GB |

预测缓存比按需缓存吞吐高 31.5%，后续步中位数低 22.4%；这是真实 A100 测得的缓存路径差异，而非论文移植的数字。这里的首步/后续步是作者 teacher-forced 生成循环内的模型步时长，不是 HTTP 服务的 TTFT/TPOT。两方输出 token 由数据集给定，当前运行尚未核对两条路径的输出 logits。

源码机制剖析：按需 `ExpertCache._swap` 在换入时同时把 GPU 上的旧专家写回 CPU；`ExpertFlowExpertCache` 为所有专家保留 CPU shadow，换出时无需回写，且用独立流预取。后者还省掉了按需缓存的 4 个 GPU buffer，与两方 GPU 峰值相差约 1.31 GB 的量级一致。因此 31.5% 吞吐差同时含缓存实现、回写流量、预取和命中率因素。已加入 `predict_no_prefetch` 消融，待测同一缓存实现下预取本身的收益。

作者 `benchmark_offload.py` 的 `--is_predict` 会启动 RPP 计算，但 `generate_mixtral.py` 未把其返回结果用于预取，且 Future 异常未传播。本组特意不启用 `--is_predict`，以已发布的 `predictor_pattern` 驱动预取，明确标为离线路由版本。在线预测状态、KV cache 与路由反馈的修复已写入本地集成补丁，待远端部署和测量。

运行兼容补丁还修复了 Mixtral 的预测路由维度、Transformers 4.57.3 的 DynamicCache 接口和单批计时事件，并将每层权重分片读取复用。完整补丁与小模型 KV 冒烟位于 `integrations/expertflow_micro/`。2 层随机 Mixtral 已通过完整前向 + 增量 KV 前向检查。
