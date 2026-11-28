# micro 研究记录 2026-11-28

## 当日问题

在相同 Mixtral FP16 权重、相同字节预算与相同输入下，区分三个动作的后果：提早送出能算的一片、降低暂存、避免磁盘读取。沿用 Pre-Gated MoE、KTransformers 和 DAC 2027 的原生实验作为机制参照。

## 已验证

| 对照 | 条件 | 结果 |
|---|---|---|
| 整专家与四分片 | A100，三名真实专家，Linux 对齐 pinned 直读。两轮变换方法顺序 | 首批计算约 329 ms 对 83–85 ms。完整计算约 328–331 ms 对 324–326 ms。GPU 权重暂存 336 MiB 对 168 MiB |
| 分片数 | L15 E3，2、4、8、16 片，两槽流水，每种配置 7 次 | 完整输出 P50 为 329.3、324.4、336.8、365.8 ms。越细的分片越早开算，但读请求增多 |
| 局部常驻 | L15 E3，八片，常驻 0、1、2、4、6 片 | 剩余直读量从 336 MiB 依次降到 294、252、168、84 MiB。完整输出 P50 从 337.2 ms 依次降到 295.6、251.7、169.7、86.4 ms |
| 数值与 I/O | 固定输入和原 FP16 权重，分片输出逐片 FP32 累加，再与整专家参考比较 | 已留存每配置最大输出误差。Linux 进程计数器与要求的读入字节一致。RAID 控制器的缓存状态待证 |

这些是受控单专家重放。首轮输入为固定随机张量。分片常驻扫参的驻留大小不同，只用于测量少读字节的影响。Mixtral 仍能装入服务器主存，直读只代表配置强制走磁盘时的服务路径。

[原始测量](expert_delivery_raw.jsonl) · [可重算汇总](expert_delivery_summary.json) · [实验实现](../../scripts/probe_expert_delivery.py) · [汇报](micro_research.pptx)

## 当前判断

单个专家的算子时间相比读盘时间很短。分片的主要确定性收益是降低暂存，因此同一 GPU 可以在更紧的暂存约束下读取专家。分片并未改变有效载荷。调优先从 aligned pinned 直读和减少物理读取字节着手，并保留原生整专家路径作对照。

### 原生 DAC 缺失读取

在同一 DAC checkout、同一 FP16 文件与相同 A100 前向中，两个专家的原生冷交付 P50 为 1341.4 和 1341.1 ms。对齐 pinned 直读为 331.2 和 340.0 ms。每个 trial 的 Linux 读取字节均为 352,321,536，输出逐元素一致。这个对照同时更换文件读取接口和缓冲复制。后续纳入原生 HBM/CPU 缓存策略，才能观察混合命中对实际收益的稀释。 [原始记录](native_dac_delivery.json) · [可选存储适配器](../../scripts/dac_pinned_store.py)

在原生 `LayerExpertCache` 内保持 `ours` 策略、初始化排名和 1 个 HBM／2 个 CPU 槽，仅替换冷取数，实现了两层各 168 个留出 token 的复验。记录的是所选两名专家输出的等权和。两后端逐元素一致，与真实门控系数加权的整层 forward 分开。

| 层 | P50 原生 → 直读 | P95 原生 → 直读 | 缺失次数 |
|---|---:|---:|---:|
| L0（直读先跑） | 1390.48 → 347.12 ms | 2750.03 → 665.73 ms | 216 / 336 |
| L15（原生先跑） | 1380.10 → 351.55 ms | 2753.72 → 682.27 ms | 183 / 336 |

原生缓存分层访问统计一致。L15 两后端内核读量均为 64,474,841,088 B。L0 相差 16 KiB，相比约 70.875 GiB 的读取量很小。初始放置与测量外的权重准备时间未计。 [混合命中原始记录](native_dac_cache_replay.json) · [回放入口](../../scripts/replay_dac_cache_on_mixtral.py)

### 真实激活与等字节驻留

在 A100 上加载 Mixtral-8x7B-Instruct 的前 16 层 FP16 权重，记录 20 条文本的 658 个非填充 token。分别在 L0 E0 和 L15 E3 各取 8 个真实被选激活检查分片，四片的最大绝对误差为 0.000244 和 0.005859，均通过预设容差。整专家与四片流水在两个专家上都约 0.33 秒。 [真实激活测量](captured_activations_delivery.json)

每层驻留两名完整专家等量的字节，使用后 10 条提示的 168 个 token 评估。均值、P95 与最差 5% 平均值均以跨 16 层合计缺片数计。

| 静态策略 | 均值 | P95 | 最差 5% 平均 |
|---|---:|---:|---:|
| 整专家按频率 | 87.38 | 100 | 104.76 |
| 均匀分片 | 96.00 | 96 | 96.00 |
| 各层分别约束均值、优化尾部 | 90.17 | 102 | 104.50 |
| 对齐 token 联合优化整专家 | 88.48 | 100 | 105.24 |
| 对齐 token 联合优化分片 | 89.78 | 98 | 101.45 |
| 打乱各层拟合 token 对应关系，再联合优化分片 | 91.9 | 103 | 104.2 |

逐层优化在此处没有改善全路径 P95。联合优化在本次拆分改善尾部但多读约 2.8%，均匀分片则多读约 9.9%。另外四个按完整输入打乱的拆分，两专家等量预算下，联合分片相对按频率整专家的 P95 分别少 3、8、3、2 片。联合分片优于打乱对照的 P95 在其中三个拆分出现，另一次持平。这些拆分共享同一小型语料，适合筛选机制。 [独立逐层回放](mixtral_independent_residency.json) · [联合回放与全部拆分](mixtral_joint_residency.json)

[真实路由采集](../../scripts/capture_mixtral_prefix.py) · [同字节驻留回放](../../scripts/evaluate_mixtral_residency.py) · [micro 条件块的缓存回放](../../experiments/research_composed_operators/replay_extent_cache.py)

## 方法约束

- 整专家直读和分片直读采用同一 FP16 来源。对比打包后完整读取、分片同步读取和双缓冲流水，以区分布局、读取粒度和交付重叠。
- 专家来源、读量、暂存、P50/P95 以及相对参考的最大绝对误差逐次保存。先导 P95 样本很少，主要用于发现异常和设计复验。
- 实验临时文件保存在用户 A100 工作目录。模板原件、远端 Git 主线和 DAC 原始源码均保留。

## 相关工作的比较边界

SSD-LLaMA 已把每个专家的张量打包为一个对齐区间，使用直接读取和 pinned 暂存。MoE-Lightning 已做 CPU、GPU 与 I/O 的流水线。Bevy 在并发请求间推进已就绪工作，提前暴露精确请求。直接读入 pinned 缓冲是 DAC 实现调优，单独不构成 micro 的新贡献。 [SSD-LLaMA §4](https://arxiv.org/html/2609.18110v1) · [MoE-Lightning](https://pschafhalter.com/papers/2025-asplos-moe-lightning.pdf) · [Bevy](https://arxiv.org/abs/2611.04794)

MoETuner 已利用层间路由依赖来布置多 GPU 专家。Read-ME 已改变模型的路由方式以预先获得请求路径，并用这些路径做缓存与批处理。micro 目前保持原路由和同一组权重，在固定字节约束下比较整专家与分片驻留，以及对齐跨层尾部是否能降低真实缺失等待。联合分片还要在留出分布、不同预算和相同物理交付器上击败整专家对照。 [MoETuner](https://arxiv.org/abs/2502.06643) · [Read-ME](https://proceedings.neurips.cc/paper_files/paper/2024/file/d298cf34e4539f9134db7f38b42f69fe-Paper-Conference.pdf)

Kernel-Managed Tiering 的结果说明内存压力如何施加，会影响设备流量。下一轮磁盘实验需要保留真实有界内存与充裕页缓存两个场景，分别对照应用管理缓存、原生缓冲读取和直接读取。当前 A100 服务器主存充裕，现有实测属于受控缺失。 [Kernel-Managed Tiering](https://arxiv.org/abs/2608.12103)

## 复现入口

```bash
python scripts/probe_expert_delivery.py pack --source "$STORE/L15_E3.bin" \
  --out "$OUT/L15_E3-t4" --tiles 4
python scripts/probe_expert_delivery.py probe --layout "$OUT/L15_E3-t4" \
  --mode pipeline --staging pinned-direct --trials 7
python scripts/probe_dac_pinned_store.py --mecc-root "$DAC" --store-root "$STORE" \
  --layer 15 --expert 3 --rounds 8
python scripts/evaluate_mixtral_residency.py "$CAPTURE" --fit-requests 10 --joint-sweeps 4
python scripts/replay_dac_cache_on_mixtral.py --mecc-root "$DAC" --store-root "$STORE" \
  --capture "$CAPTURE" --layer 15
```

工作版 PPT 用 PowerPoint COM 从模板副本生成。下面的命令在工作仓根目录运行。传入现有模板路径，`$Output` 设为新文件。

```powershell
python scripts/build_micro_deck_evidence.py reports/2026-11-28
$makeDeck = [scriptblock]::Create((Get-Content scripts/make_micro_research_deck.ps1 -Raw -Encoding UTF8))
& $makeDeck -Template $Template -Output $Output -Evidence 'reports/2026-11-28/deck_evidence.json'
```
