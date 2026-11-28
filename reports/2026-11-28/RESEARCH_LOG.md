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

### 完整 Mixtral 的冻结策略对照

单张 A100 上运行全部 32 层、原 FP16 权重与实际 top-2 概率。采用 KV cache 自回归生成，原生 DAC 缓存固定每层 1 个 HBM 槽与 2 个 CPU 槽。在相同 8-token 提示上，TTFT 为 229.8 → 78.9 s，后续四步增量延迟中位数为 42.48 → 10.99 s。TTFT 排除初始化。生成的 5 个 token 和每步 logits SHA256 一致，逐层缓存访问统计一致，两组 CUDA 分配峰值均为 15,200,314,368 B。两条路径读入的内核计量每步最多相差 104 KiB。仅一个请求，主动制造了磁盘缺失，原生先运行。 [端到端记录](mixtral_native_vs_direct_e2e.json) · [推理入口](../../scripts/replay_mixtral_delivery_e2e.py)

L15 E3 冷档拆因中，原生方法、中间拷贝删减后的缓冲读取、对齐 pinned 直接读分别为 1327.9、668.7、329.1 ms。每次内核计量相同的 336 MiB。文件受热时，原生缓冲读取为 373.2 ms，直接缓冲读入 pinned 为 124.6 ms，二者内核计量均为零。即便文件已有热页，直接 I/O 仍以约 330.2 ms 读入 336 MiB。固定权重和输入，输出逐元素一致。 [冷与热暂存消融](dac_staging_ablation.json)

### 独立内存限额下的物理读与复制开销

使用 Linux cgroup v2 私有 scope，限制内存为 1、2、4 GiB 并禁止该 scope 的 swap。每种方法使用独立文件 inode。FineWeb 增量路径 L15 的同一组 top-2 请求，16 token 预热、80 token 记录。比较普通 `preadv` 交付到一块暂存与用户态 LRU 使用 `O_DIRECT`。后者命中时无另一次主机复制。当前回放只包含读与缓冲，无 GPU 前向。

| Scope 内存 | 页缓存读取量 / token P95 | 直接读 LRU 读取量 / token P95 | LRU 槽 |
|---|---:|---:|---:|
| 1 GiB | 40.07 GiB / 1260.1 ms | 36.75 GiB / 631.1 ms | 2 |
| 2 GiB | 13.01 GiB / 1106.1 ms | 15.75 GiB / 627.7 ms | 5 |
| 4 GiB | 0.66 GiB / 180.9 ms | 0.66 GiB / <1 ms | 12（8 名专家） |

2 GiB 处页缓存读盘更少，尾部仍较高。4 GiB 处两组剩余磁盘流量一致，延迟差主要反映复制与命中路径。公平的端到端对照需补上 mmap 或注册主机内存等可消除命中复制的页缓存接口。另保留反序运行来估计测量顺序的影响。 [cgroup 原始数据](host_cache_cgroup.json) · [回放入口](../../scripts/probe_expert_host_cache.py)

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

### 真实增量路由与更强整专家对照

从 FineWeb 留出数据抽 48 段。每段先做 32-token KV prefill，再 teacher-force 64 步。按完整序列拆为 24 段校准与 24 段留出。仍用同一 Mixtral 前 16 层。固定每层 2 名专家的等量驻留字节时，整专家静态、整专家在线 LRU、联合分片的平均/P95 读量分别为 93.74/116、87.88/112、94.76/99 片。打乱层间拟合对齐同样得 99 片 P95。

再将 16 层的预算合为一个总预算，允许每层不同。跨层整专家配置把模型从 93.74/116 改善到 93.52/100。分片搜索从优化后的跨层整专家方案开始，在其基础上达到 94.23/98。额外尾部收益为 2 片，平均多读约 0.7%。在 20 提示的原前缀样本中，从跨层整专家开始的分片局部搜索未得到变化。现有证据优先支持预算可调配，跨层精确时序的独立作用尚缺鲁棒证据。 [FineWeb 固定层预算](fineweb_incremental_residency.json) · [FineWeb 全局预算](fineweb_global_residency.json) · [前缀全局预算](prefix_global_residency.json)

对于固定驻留，每个被选专家仍要完整计算。在等长权重和整专家倍数的容量下，平均节省读量等于各专家访问概率乘以驻留片数再求和。将一个片从更低访问概率迁往更高概率，平均节省量不会下降，所以有按频率填满完整专家的均值最优解。分片此时只能靠尾部、暂存、不同大小的权重或改变实际访问集合来取得额外优势。

为排查单片交换启发式受局部最优影响，将全路径最差 5% 平均缺片（CVaR）写成混合整数约束。每个 token 的缺片数由已选专家和驻留量线性决定。优化共享一个整数预算与 5% 校准均值松弛。分别求解整专家和四分片，同时用允许连续量的线性松弛计算下界。四个校准拆分的求解器相对间隙均小于 1.5%。对留出请求成对重抽样 2000 次得下表。

| 拆分 | P95 差值与 95% 区间 | 最差 5% 缺片均值差与 95% 区间 |
|---|---:|---:|
| 原序 | −3 [−3, 1] | −2.32 [−2.80, −1.43] |
| 17 | +1 [1, 2] | −0.02 [−1.40, 1.01] |
| 41 | +1 [−3, 1] | −1.23 [−2.11, −0.20] |
| 71 | −2 [−3, 1] | −1.91 [−2.44, −0.79] |

差值均为分片减整专家。P95 的改善在加强搜索后仍不稳定。最差 5% 的均值改善更稳定，应与 P95 并列报告。区间只反映固定放置下对此留出样本重抽样的误差。四种拆分共享 48 段语料。 [原始求解与区间](fineweb_placement_bounds.json) · [求解入口](../../scripts/solve_mixtral_residency.py)

### 强化在线缓存对照

普通串行 LRU 可能先处理一名缺失专家，淘汰同一 token 已选中的另一名驻留专家。让路由器选中的快层命中先消费，再处理缺失。保持同一每层预算、warmup 和轨迹，FineWeb 原序拆分上平均缺片数从 88.09 降到 80.01，P95 从 112 降到 104。效果来自消费顺序，同一 token 的 top-2 均已可知。

另将相同全局预算交给在线整专家 LRU 与部分驻留混合 LRU。混合策略允许为每个专家保留固定片数，其余容量缓存完整剩余片。原序、种子 17 和种子 41 的三个校准拆分里，混合求解结果均未启用固定片。原序下两个解的留出 P95 为 100。另两次 P95 为 104 对 100，两个求解都选择了整专家，仅层间槽位分配不同。尾部差值不支持把收益归因到分片。三个配对的顺序收益也一致，先消费命中的均值约 79.9–80.0 片，串行约 87.8–88.1 片。实际延迟待复验。 [动态回放数据](dynamic_residency.json) · [求解与回放](../../scripts/evaluate_dynamic_residency.py)

### 16 层物理验证和资源敏感性

扩展到全部 16 个已采集 Mixtral 前缀层。每方案 10.5 GiB 驻留权重加 168 MiB GPU 暂存，统一四片交付器与计算次序。每个方向均回放同一组 64 个留出 token。三种放置的输出逐元素一致。下表对正、反序计算各自指标后取平均。

| 驻留策略 | 均值 | P95 |
|---|---:|---:|
| 逐层等预算整专家 | 7.26 s | 8.62 s |
| 按对齐路径联合分片 | 7.46 s | 8.13 s |
| 均匀分片 | 7.96 s | 7.98 s |

联合分片在两次实机回放均降低 P95，同时增加平均耗时。这个物理回放暂未包括 FineWeb 的可跨层调配整专家对照，先前的离线强对照仍限制论文归因。 [16 层实机原始记录](physical_tile_residency_16.json)

按 token 核对，内核读取字节总量等于缺片数乘 84 MiB。整专家与联合分片在两种运行顺序中均为每多缺一片增加约 82–83 ms，线性拟合 R² 为 0.998–1.000。持续读速率折合约 0.98–0.99 GiB/s。联合分片的缺片 P95 为 98，对照为 104，对应约 0.49 s 的差异，与实测相符。均匀分片每个 token 都缺 96 片，无法用同一轨迹估计斜率。这里的解释适用于受存储带宽主导的回放。 [读量到时间的核对](physical_tile_io_attribution.json)

反序复验加入 mmap 页触达。三种方法在每个专家取每页一字节验证相同输入，九组采样内容哈希一致。2 GiB 时，普通 `preadv`、显式直读 LRU 和 mmap 的读取量分别为 12.80、15.75、6.77 GiB，P95 分别为 1015、659、742 ms。4 GiB 时三组均读 0.66 GiB，mmap P95 为 1.97 ms，LRU 为 5.11 ms，`preadv` 为 287.49 ms。此处 mmap 的计时包含触达和取样，实际 GPU staging 尚未计入。 [反序和 mmap 对照](host_cache_cgroup_repeat.json)

在私有文件副本上测试 0、25%、50%、75% 与全热缓存。门槛 65%、8 MiB 窗口。窗口合并读取在前缀半热时得到 257 ms，固定直读 329 ms，固定缓冲 398 ms。条纹半热时三者为 303、331、423 ms。纯冷热时缓存检查增加约 11–15 ms。对齐窗口控制粒度，输出逐元素一致。 [缓存感知交付原始记录](dac_partial_page_cache.json)

### 双阶段融合正确性

Triton 融合把两次分组乘法和通道置换放在一个 kernel。A100 上 FP32、FP16、BF16，8 与 48 宽，两种置换的算子对照通过。整模型初次组合了路由、输入投影和通道交换的多项融合。三个种子在前向数值门槛中止，部分配置尚未进入测速。失败的最大绝对 logits 差在 0.13 到 0.26 量级，下一轮隔离各项融合，性能不纳入报告。 [对应测试和失败日志](fused_exchange_checks.json)

### 100M 训练配对

同一 FineWeb-Edu 分词语料、种子 `20261123`、BF16 训练 3058 步，共 100,008,832 个目标 token。余弦计划覆盖全部 3058 步。交换组末步验证 NLL 为 4.6415，恒等组为 4.6618，差为 0.0203。两组在同一批固定提示上做 greedy decode，三轮 P50 中位数为 4.75 和 4.71 ms。沿用有放回训练抽样，因此 100M 是训练目标数。原 50M 三种子结果提供独立补充。参数量匹配的 32 候选单阶段通过本地参数量和续训冒烟，远端在运行。 [配对汇总](matched_training_100m.json) · [逐步日志](matched_training_runs)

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
