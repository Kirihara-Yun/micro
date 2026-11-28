# 从 DAC’27 专家缓存扩展到 micro 条件块执行

2026-11-28 的新证据、对照程序和 PowerPoint 汇报见 [当日研究记录](../../reports/2026-11-28/RESEARCH_LOG.md)。现阶段优先优化可核对的缺失交付路径，再用同一 token 的跨层读量验证尾部放置。最初的两阶段同步与异步对照仍保留。

## 研究问题

DAC’27 通过放置和保留完整专家，减少容量不足时的慢层读取。micro 可以进一步控制一次交付的内容和时间：一个 FFN 由两阶段分组矩阵与固定通道交换组成，两个路由器都读本层同一个输入。因此，运行时能在第一阶段执行前拿到两阶段的精确请求，激活仍按原来的依赖顺序流动。

**在相同 checkpoint、权重字节预算和精度下，同时可知、分阶段消费的请求，能否降低位于关键路径上的权重等待？** 这是系统侧待验证的主张。三个配对种子在 50M tokens 时的验证 NLL 分别改善 0.0258、0.0128 和 0.0056，均值 0.0147，为保留这个模型结构提供了依据。模型质量与系统收益分别验证。 [三种子复验与 profiler](REPORT_SWAP_FOLLOWUP.md)

默认 BF16 配置每块为 4,608 B，六层合计每个增量 token 选中 432 KiB 权重。现有逐阶段搬运与联合同步搬运的有效载荷相同。联合同步搬运减少调用，却让第一阶段等两段数据都到齐才开算。这个对照可以检验调用合并，之后要把它与两个阶段分别就绪的异步实现对照。 [现有执行实现与测量命令](EXECUTION.md)

## 原生 baseline 与相关工作

| 系统 | 现有机制 | micro 的用法 |
|---|---|---|
| Pre-Gated MoE | 门控提前确定下一 MoE 块的专家，fetcher 异步迁移权重 | 保留原生 Switch 实验。对照提前知道请求后的交付开销，以及在途缓冲成本 |
| KTransformers | CPU 专家 kernel、异构放置、提交与同步。论文的 Expert Deferral 还把部分专家结果移到后续层 | 保留原生 Mixtral 实验。micro 的 CPU 块乘对照包含计算位置，保留当前模型的合成顺序 |
| DAC’27 MECC | 每层初始放置、HBM/CPU 联合替换和主机镜像复用。端到端代码也包含跨层共现排序、CPU 批量预取和预填充磁盘 Future | 继承真实整专家工作负载、预算口径和原生回归对照 |

两条外部 baseline 运行的模型、精度和环境不同，分别报告原生实验。同 checkpoint 的因果消融使用 micro 中的匹配执行路径，注明内核和模型差异。 [Pre-Gated MoE §IV–V](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/05/isca24_pregated_moe_camera_ready.pdf) · [KTransformers §3–4](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)

BTT-MoE 已探索结构化输入依赖参数，IntBMoE 已探索块级条件组合，SeqMoE 已针对预测专家做期限调度，MoE-CORE 与 MoE-Infinity 都利用专家访问管理驻留与预取。micro 要验证的差异是，**精确且同时释放的阶段请求，在共享链路和缓冲预算下，能否用不同的物理读取粒度与交付顺序改变端到端结果。** 两阶段、共现打包和期限调度单独都不足以作为创新主张。 [BTT-MoE](https://arxiv.org/abs/2410.02117) · [IntBMoE](https://arxiv.org/abs/2609.21346) · [SeqMoE §3](https://arxiv.org/html/2609.12978v1) · [MoE-CORE §3](https://arxiv.org/html/2610.01950v1) · [MoE-Infinity](https://arxiv.org/abs/2401.14361)

Fiddler 已根据输入规模在 CPU 执行和 GPU 加载专家之间选择。FlashMoE 用缓存替换减少 SSD 读取。SSD-LLaMA 已实现 SSD/RAM/VRAM 交付与异构执行，并保留所有被选专家。因而后续即使实现完整三级系统，实验仍须通过匹配专家粒度、调度和物理布局的控制组定位增益。 [Fiddler §3](https://arxiv.org/html/2402.07033v3) · [FlashMoE §3](https://arxiv.org/html/2601.17063v2) · [SSD-LLaMA](https://arxiv.org/abs/2609.18110)

## 工作仓边界

`micro` 承载新执行器、同模型对照和运行记录。DAC’27 原生复现通过显式指定的 checkout 和独立进程进入工作仓。第一版交换运行配置、路由轨迹和测量结果。DAC 的扁平导入、模型布局和原复现版本保留在各自环境中。

| 区域 | 代码入口与接入方式 |
|---|---|
| 上游源码 | `scripts/checkout_baselines.py` 核对 Pre-Gated MoE 和 KTransformers 的完整提交。原生运行记录携带脚本参数、模型 revision 和精度 |
| DAC 适配器 | `scripts/run_mecc_reference.py` 通过显式 `--mecc-root` 调用 `mecc_package/e2e/run_e2e.py`，保留原生结果和版本记录。后续从 `e2e/compile_config.py` 导出每层槽位、初始排序和模型尺寸。以 `e2e/tiered_engine.py` 的整专家路径作为回归对照。本轮审查的 DAC checkout HEAD 为 `4963b626e31d05bb94730c1aeed261c6ce8ceb1b` |
| 模型与正确性 | 继续使用 `model_v2.py`、`train_v2.py` 与既有 checkpoint。两阶段、恒等交换和单阶段共用 decode 与验证入口 |
| 执行与轨迹 | `execution_runtime.py` 提供同步对照。新增 `export_routes.py` 与 `compare_layouts.py` 把真实路由变成可重放输入。异步交付与有界缓冲放进独立执行接口 |
| 实验记录 | 复用既有实验目录。记录代码 revision、配置、数据和 checkpoint 哈希。权重、完整 trace 和构建产物外置 |

`compiler.py` 的槽位模型以统一尺寸专家为单位。`runtime_spec.py` 是字典模拟。实际端到端的 `LayerExpertCache.load_experts` 交付完整专家，并在交付处同步拷贝流。等尺寸专家槽位可以转成字节账目。分组块和物理段需要重新核算有效数据、填充与暂存。DAC 当前引言使用 HDD，旧复现文档也有 SSD/NVMe 路径。存储介质、挂载、缓存状态和读盘证据随具体 run 记录。Linux 上的 `POSIX_FADV_DONTNEED` 不能单独证明物理冷读。

## 执行契约

1. 请求使用 `(model_revision, layer, stage, group, candidate)` 标识权重，按请求号和 token 位置关联。路由 ID 与分数由模型端计算。交付端消费确定的 ID。物理存储段地址使用独立索引，段内填充计入读取量和容量。
2. 先发阶段一的缺块。阶段一权重就绪后立即开算，交付线程在可用缓冲内继续处理阶段二。交换后的输入和阶段二权重都就绪后，才能计算阶段二。各阶段用独立 CUDA event 表示交付完成。待传、已到和仍被计算使用的缓冲不能提前复用。
3. 先验证简单的阶段一优先。单 H2D 链路下，忽略提交和争用时，阶段二搬运能被覆盖的时间至多是阶段一计算与交换时间和阶段二搬运时间中的较小者。这个边界决定异步路径值不值得做。磁盘需要另测排队、I/O 对齐与 staging。
4. 同批比较采用相同权重字节预算，包含 HBM/CPU 驻留、主机镜像、pinned staging 和设备在途副本。使用磁盘时记录页缓存的占用。触及上限时走有界同步回退。相同后端核对路由 ID 与权重；跨 CPU/GPU 同时报告预设浮点容差、logit 漂移和近似并列造成的路由漂移。

## 实施及去留判据

| 次序 | 最小代码变更 | 验收 |
|---|---|---|
| 1. 锁定模型证据 | 使用既有配对汇总与 profiler | 报告三个种子及完整曲线，核对单阶段与双阶段的主要算子开销 |
| 2. 真实轨迹筛选 | 用同一 token 流导出带交换和恒等交换的 checkpoint；按完整请求拆分拟合与评估 | 比较自然顺序与共选打包，在等存储成本下报告阶段一、分阶段和联合的请求段数与字节。扩大时加入只按频率、随机和仅阶段内布局 |
| 3. 无磁盘的 CUDA 因果实验 | 同一 checkpoint 比较逐阶段同步、两阶段同步合并、两阶段分别就绪 | 同算子、同暂存预算，记录各阶段权重就绪、GPU 等待及端到端 P50/P95。greedy decode 与固定 token 回放分别报告 |
| 4. DAC 整专家接入 | 以固定 checkout 的原生 smoke 校验预算与正确性。接一个有物理 I/O 的原生工作负载 | 做物理布局 × 交付顺序的 2×2 对照，另保留原生联合替换和无磁盘对照 |
| 5. 达到自然容量压力 | 验证一个真实权重超过快层可用容量的工作负载 | 报告实际读盘、P50/P95、TTFT、质量、峰值内存与数据放大。人工限额和合成候选仅作机制实验 |

如果可覆盖窗口小于调度和额外搬运成本，先解决 resident 路径上已确认的开销。布局保留阶段一开算和联合读取总量这两个优化目标。只有同字节预算、多个压力点和预留请求上的关键路径与端到端指标同时受益，才继续扩大磁盘实验。

## 先导证据与代码优先级

**调用合并值得保留，当前 PyTorch 异步实现作为消融。** 单 A100 BF16、batch=1、固定 token 流，每组 8 请求、63 增量步、3 轮。表中是每轮 P50 的中位数。第二个 checkpoint 倒转了主要策略顺序。表内各 GPU 路径的增量 logits 与参考实现逐元素一致。 [原始计时与布局汇总](logs/dac27_micro_pilot/results.json)

| 交付路径 | 种子 20261123 | 种子 20261124 |
|---|---:|---:|
| 全驻留执行对照 | 4.432 ms | 4.414 ms |
| 逐阶段同步搬运 | 5.277 ms | 5.258 ms |
| 两阶段同步合并 | 4.989 ms | 4.979 ms |
| 逐阶段同步搬运，共用 pinned 准备 | 5.272 ms | 5.225 ms |
| 两阶段同步合并，共用 pinned 准备 | 5.124 ms | 5.079 ms |
| 两阶段分别就绪，共用 pinned 准备 | 5.768 ms | 5.694 ms |

CPU 块乘通过了本地同后端检查，在种子 20261123 的跨设备 BF16 replay 下超出预设容差。实际路由中 48,384 个选择有 120 个变了，影响 504 个增量输入中的 109 个。这条路径保留为诊断对照，性能表只接受先通过对应数值与路由检查的后端。旧 profiler 中，两阶段的路由、选块和块乘设备 kernel 开销也高于单阶段。它提示先压低常驻执行的开销，但 profiler 开销意味着不能将分项直接当端到端延迟。

**阶段一的局部性和两阶段联合局部性需要分开优化。** 在有交换的种子 20261123 checkpoint 上采集 64 个请求，前 32 个拟合，后 32 个评估。16 KiB 等容量段的离线统计如下。阶段优先布局在每阶段内部拟合共选关系。跨阶段布局允许把不同阶段的候选放进同一段。

| 16 KiB 布局 | 阶段一所需段数 | 两阶段联合所需段数 |
|---|---:|---:|
| 自然顺序 | 7.870 | 15.866 |
| 仅按频率 | 6.105 | 9.823 |
| 阶段内共选 | 4.731 | 10.239 |
| 跨阶段共选 | 5.916 | 8.904 |

跨阶段共选的联合读取从 8 KiB 方案的 128 KiB，变为 16 KiB 方案的约 142 KiB 和 32 KiB 方案的约 183 KiB，段数分别约为 16、8.9 和 5.7。读更少的段，可能传更多的字节。另在 DAC 存储挂载点做了对现有文件的只读、单队列 `O_DIRECT` 探针。它可作为文件系统接口的延迟核对。该挂载由 RAID 控制器暴露，控制器缓存状态未隔离，探针无法代表物理冷读或推理延迟。

四次按整请求打乱再切分，阶段内布局在阶段一读段更少，跨阶段布局在两阶段合计读段更少。这验证了同一数据集内的稳定性，样本间可能仍共享文档特征。对串行交付队列，令 A 为阶段一数据就绪时间，B 为此后把阶段二余下数据送齐的时间，C1 包含第一阶段与交换，C2 是第二阶段。忽略启动开销时，该层完成时间为 `A + max(B, C1) + C2`。当计算窗口很短，总交付量主导。当窗口足以覆盖剩余交付，阶段一数据何时到齐主导。按这两个量保留候选布局，再用时间线检验并行 I/O、页复用和提交的交互。

因此先把同步合并和全驻留性能基线固化，再测真正约束下的阶段就绪时间。阶段内与跨阶段布局保留为两个竞争对照。DAC 整专家 smoke 已在 Linux 上用远端 checkout `02cc4f6279f662ccf27e67eaee7961267d5b5ac0` 跑通五个原生策略。这证明弥合了工作仓和 DAC 的入口，HDD 归因仍需要独立端到端实验。

## 在一块 A100 上扩大验证

现有双阶段候选权重只有 6.75 MiB。保持隐藏宽度与其他配置时，候选表大小随候选数线性增长，选中载荷不变。靠放大候选数凑出几十 GiB，会使每组路由层和需要训练的参数一起膨胀，也改变候选的训练覆盖。小模型主要用于检验模型依赖和 CUDA 路径。

容量验证先借用现有 Mixtral 权重做一个精确对照。固定原路由与专家权重，按 SwiGLU 中间通道把专家的 gate、up 和 down 对应切片。每个切片能独立计算相应的下投影贡献，贡献求和得到同一专家输出。这样可以在真实权重规模下比较整专家读取与分片读取后逐片计算，并把浮点累加顺序造成的差异单独校验。激活一个专家仍需读全体切片，所以这个对照只能验证 I/O 粒度和交付顺序，无法证明 micro 的条件选块减少了需要读取的权重。该对照若无法在同预算下兑现收益，大模型重训的优先级随之降低。 [已有 SwiGLU 分片代数参考](../../scripts/reference_fractional_swiglu.py)

## 工作仓入口

```bash
cd experiments/research_composed_operators
python export_routes.py --checkpoint logs/v2_swap_ablation_two_20261123/latest.pt \
  --prompts data/val.npy --device cuda --bf16 --requests 64 --output /tmp/two_routes.jsonl
python compare_layouts.py /tmp/two_routes.jsonl --fit-requests 32 --extent-bytes 16384 \
  --write-layouts /tmp/two_layouts.json
```

导出在参考模型上记录增量路由。离线比较把候选放进等大的存储段，并对预留请求计算假定整段读取时的字节和请求数。这里没有跨 token 缓存和延迟数据。

DAC 原生桥接在 Linux 上运行。测试一个既有远端 checkout 时，用 `--revision` 指定其完整提交。

```bash
python scripts/run_mecc_reference.py --mecc-root /path/to/mecc --out /tmp/mecc-smoke
```
