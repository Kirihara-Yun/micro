# 条件组合专家：文献边界与 2026-11-29 A100 证据

本记录只讨论新 FFN 架构本身。`x` 是进入 FFN 的 token 隐状态；当前实现从同一个 `x` 同时确定两阶段各组的候选编号，先执行 A 组矩阵，再做固定通道置换，最后执行 B 组矩阵。共享 SwiGLU 输入投影和共享输出投影仍属于模型参数。它是从头训练的新模型，不是把已有 MoE 专家无损拆开。

## 1. 文献最接近到什么程度

| 工作 | 已经做了什么 | 与当前实现的关键差别 | 对创新性判断 |
|---|---|---|---|
| [Monarch, ICML 2022](https://proceedings.mlr.press/v162/dao22a.html) | 两个结构化块对角因子与置换组成高效线性层 | 因子是静态参数；没有 token 级分别选择 A/B 候选 | “两个矩阵加置换”本身没有新意 |
| [BTT-MoE, 2024](https://arxiv.org/html/2410.02117) | 在 BTT 结构的 rank 维上稀疏路由，每个被选分支内部已有 A/B 两因子 | 每个分支整体选取，未展示 A/B 独立路由产生组合路径 | 结构化稀疏 FFN 必须作为强基线 |
| [CartesianMoE, ICLR 2025](https://arxiv.org/html/2410.16077) | 两个串行 MoE 子层；A/B 专家集合的笛卡尔组合；大规模语言模型实验 | 第二层路由使用 A 之后的残差状态，所以不能在 A 计算前确定；每层使用完整子专家 FFN，未用按组矩阵和固定置换 | “两阶段、A/B 组合、专家共享”已被覆盖；这是最危险的先例 |
| [IntBMoE, 2026](https://arxiv.org/html/2609.21346) | 代码本合成多层可复用 block，token 选择整个 block；还报告语言模型和线上推荐结果 | 一个 block 的内部多层共享一次选择；没有独立的 A/B token 路由；参数合成是核心目标 | “多层专家组合”也不是独创主张 |
| [Pre-Gated MoE, ISCA 2024](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/05/isca24_pregated_moe_camera_ready.pdf) / [Read-ME, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/d298cf34e4539f9134db7f38b42f69fe-Paper-Conference.pdf) | 改变路由时序，让后续专家请求能提前得知并安排预取 | 主要处理层间专家路径；当前问题是**同一个 FFN 内**两组独立选择的路径与计算/传输窗口 | “提前知道专家并预取”也已存在；需证明同层组合形成新的可用窗口 |

从这些论文可支持的窄结论是：目前未见与本实现完全相同的“同一 token 状态同时决定 A/B 路由 + 逐组条件矩阵 + 中间跨组置换”配置。但这不能证明全领域不存在相同工作，也不能直接说明该组合有论文价值。尤其不能把“组合专家”或“两阶段”本身写成新贡献。CartesianMoE 的第二阶段路由依赖第一阶段输出，是当前架构可能具有不同执行时序的具体边界。

## 2. 已完成 A100 证据

100M 目标 token、约 29.83M 总参数、同一数据和种子 `20261123` 的结果见 [汇总](../2026-11-28/matched_training_100m.json)。这些训练结果用于确认模型质量，不把训练吞吐作为单机推理方案的主要判据：

| 模型 | 验证 NLL（同 100M token） | 常驻图解码 P50 |
|---|---:|---:|
| single | 4.6668 | 2.382 ms |
| two_no_swap | 4.6618 | 2.417 ms |
| two | **4.6415** | 2.425 ms |

常驻图解码结果均在本目录的 `resident_graph_*.jsonl`；请求数 8、提示长 128、每请求测 63 个解码 token，三轮中位数。三模型图路径与参考逐次 logits 完全一致。CUDA Graph 仅捕获单 token 的 FFN，注意力和 KV 路径照常执行；权重全部驻留 GPU，传输字节为零。因而 2.425/2.382 ms 只能说明此实现下双阶段的 **PyTorch 提交开销可被明显压低**，不是访存重叠或缺显存加速证据。图捕获增加了约 51 MB GPU 峰值分配；两个架构的图路径彼此可比，但不同政策间的峰值统计口径需要继续控制。

同训练 token，two 优于 single 0.0253 NLL，优于 two_no_swap 0.0203 NLL。100M 只有一个种子；此前 50M 三种子 swap 对 no_swap 平均优势 0.0147，不能替代更大预算的多种子统计。等训练时间下 two 的质量较差，属于训练成本信息；对于这里的**单机内存受限推理**，它不否定架构可行性，也不应挤占主要结论。训练时间仍可在附录或资源表中透明报告。

另外，`fused_isolated_*.jsonl` 三个种子显示 resident-fused-router 全部通过输出一致性，P50 约 4.22–4.25 ms；融合共享输入投影或交换的方案在当前 BF16 容差下均不通过（最大 logits 绝对差 0.17–0.22），其性能不能纳入收益。参见本目录原始记录。

此前在小模型上已有真正的 CPU→GPU 搬运先导：[原始记录](../../experiments/research_composed_operators/logs/dac27_micro_pilot/results.json)显示每 token 上传 432 KiB（六层 A/B 总量），逐阶段同步 5.277 ms、联合同步 4.989 ms、现有异步原型 5.768 ms；该次常驻参考约 4.55 ms。异步原型每 token 临时 pin 选中权重，且处理 GPU 路由索引的回传。这说明**现有软件路径尚未实现有效重叠**，不能拿常驻图结果替代这项失败的系统实验。此处只引用独立的条件块执行数据，不接入先导实验里的其他缓存机制。

## 3. 可证伪的核心研究问题

**问题：** 在专家参数不能全部常驻加速器时，能否通过与两阶段条件组合相匹配的“提前知道 B 路由”，使 B 权重交付与 A 计算重叠，同时维持足够好的同资源质量？这里的条件是内存受限和真实权重交付；不能从常驻 CUDA Graph 的成绩外推。

**结构上的质量动机：** 若忽略共享输入/输出投影，把每组 A/B 视作块对角矩阵，恒等置换得到 `B A`，仍是块对角变换；当前置换把每个 A 组的 48 个通道分成八份，使每个 B 组各收到来自八个 A 组的六个通道，得到 `B Π A` 的跨组依赖。这个依赖图解释了为何交换可能带来表示能力，但并不证明任何语料上的质量提升；后者仍以配对训练为准。

**系统上的时间窗口：** B 选择由同一个 `x` 决定，因此在 A 开始前就可提交 B 权重交付。理想化关键路径可从 `T_A + T_Bcopy + T_B` 变成 `max(T_A, T_Bcopy) + T_B`，潜在节省上限是 `min(T_A, T_Bcopy)`；路由、A 权重交付、流同步、带宽竞争和 GPU 内存占用会缩小这个上限。若所有权重常驻，则 `T_Bcopy = 0`，这个机制没有机会贡献加速。

当前配置每阶段每层激活的块权重仅 `8 × 48 × 48 × 2 = 36,864` 字节（BF16，36 KiB）；每层每阶段完整 16 候选表是 576 KiB，六层双阶段总共 6.75 MiB。这个规模在 A100 上极易常驻，也难给 CPU→GPU 搬运提供足够长的重叠窗口。因此要研究内存受限收益，需先确定合理放大的组宽、候选数和层数，并在同等激活 FLOPs/参数预算下重新训练与测量，不能把当前 29.83M 模型人为逐出显存后宣称实际服务收益。

### 11 月 29 日：重叠窗口实测

针对旧路径每 token 对已选张量调用 `pin_memory()`，新增从 CPU 候选表直接选到新 pinned 缓冲的实现；A100 冒烟与完整固定 token 流均与参考 logits 完全一致。新路径把两次路由移到共享投影之前，B 的传输可覆盖投影加 A 的计算。在当前小模型上，CPU 线程数为 72 时，对 16 个 `48×48` 块的 `index_select(out=pinned)` 约 20 ms；限制为单线程后约 0.009 ms。这是主存选块探针，非完整推理加速。

然而新的完整推理仍未赢：8 个独立请求、每请求 63 个增量 token、BF16、每 token 432 KiB H2D 时，batch=1 的同步 staged 路径 P50 为 5.258 ms，提前异步 staged 为 5.971 ms；把 8 个请求合成 batch=8 时，分别是 6.009 和 6.685 ms/批步。[batch=1 原始记录](staged_full.jsonl) · [batch=8 原始记录](staged_batch8.jsonl)。这说明小模型里 CPU 路由索引回传、选块和流提交仍吃掉了潜在重叠；不能宣称端到端收益。

接着用 [独立物理探针](../../experiments/research_composed_operators/probe_overlap_window.py) 隔离这些主机开销：固定 pinned B 来源和设备 A 权重，在 A100 上执行相同的 BF16 双输入投影、组矩阵 A、真实 B H2D、组矩阵 B，只改变 B 传输是放在 A 后还是与投影/A 同时提交。输出逐元素相同；每种次序交替采样 50–60 次，记录 CUDA event 和 CPU wall time 中位数。下面是 batch=8 的重复扫参：[原始记录](overlap_window_repeat.jsonl)。

| 组数 × 组宽 | B 权重 H2D / 批步 | 串行设备时间 | 重叠设备时间 | 加速比 |
|---|---:|---:|---:|---:|
| 8 × 48 | 288 KiB | 0.150 ms | 0.196 ms | 0.76× |
| 8 × 128 | 2 MiB | 0.203 ms | 0.192 ms | 1.06× |
| 8 × 192 | 4.5 MiB | 0.310 ms | 0.238 ms | **1.31×** |
| 8 × 256 | 8 MiB | 0.469 ms | 0.387 ms | **1.21×** |
| 8 × 384 | 18 MiB | 0.889 ms | 0.807 ms | 1.10× |

48 维数字来自首轮 50 次扫参，其余来自重复 60 次扫参。256 维另一次独立运行得到 0.467/0.386 ms、1.21×，与重复结果一致。[首轮记录](overlap_window.jsonl)。CPU wall time 在 192、256 维分别为 0.333→0.258 和 0.490→0.408 ms，趋势与设备事件一致。**积极结论限于物理机制：** 在合适的组宽和并发批次下，真实 H2D 能与当前架构的投影/A 计算并发，并可缩短关键路径。它还不是已训练大模型的端到端单机 MoE 收益；这些组宽对应的参数/质量、真实 CPU 选块和内存预算仍待验证。

**必要对照：**

1. 架构：single、two_no_swap、当前 two，以及复现的 CartesianMoE、BTT-MoE；每组报告总参数、激活参数、FLOPs和同 token 训练后的质量。训练秒数可单列，但不决定推理论点。
2. 将 B 路由改成依赖 A 输出，形成与当前 two 仅路由时序不同的配对；在同训练 token 下比较 NLL，量化“提前路由”的质量代价。需要控制第二路由输入维度和额外层归一化，避免把容量差异归到路由时序。
3. 对当前 two 做交换、恒等置换和若干固定随机置换的多种子复验，辨别跨组信息流收益与特定置换模式/训练噪声。
4. 在候选表确实超过所给 GPU 权重预算的配置上，测量每层 `route(A/B) → B 权重 ready → A compute → B compute` 事件时间；预先 pin 主存候选表，避免每 token pin；实现独立传输流和严格的 ready event。固定模型、候选字节数与 HBM 预算，比较逐阶段同步、联合同步和提前提交 B 的异步路径。
5. 再以相同的 HBM 容量和质量门槛，对照标准 MoE、CartesianMoE、Pre-Gated MoE 的单机推理 P50/P95、吞吐、传输量和峰值内存。训练时间仅作成本说明；如果没有推理前沿收益，就应停止把它作为 MICRO 主线。

**下一轮最小实验：** 先把小模型搬运先导中的每 token pin 和路由索引回传成本拆开，验证 A 计算与 B DMA 在时间线上是否实际并发；同时开展 B 路由时序的质量配对。之后扩大候选表和模型，在真实 HBM 预算下测端到端推理。小模型强制迁出显存只能用于机制调试，不能当作真实服务收益。

## 4. 当前定位

现有证据支持“跨组置换提高了这个小模型在等 token 条件下的验证质量”，也支持“同源两次路由让两组编号可在 A 计算前获得”。它尚未支持“相比现有 CartesianMoE/BTT-MoE 的单机推理更优”或“搬运与计算已经有效重叠”。投稿级主张需要以上配对对照与真实内存受限系统测量同时成立。

## 5. GPU 按路由编号直接交付权重（后续探针）

逐层 CPU 时间拆分表明：8 组、192 维、batch=8 时，选中权重写入 pinned 缓冲约 1.81 ms；复用缓冲后仍约 1.63 ms，分配本身约 0.01 ms。256 维时写入约 3.40 ms，复用后约 3.24 ms。[新分配](stage_profile_fresh.jsonl) · [复用缓冲](stage_profile_reuse.jsonl)。逐块 NumPy 复制可把 192 维的 CPU 复制降至约 1.05 ms，仍远大于设备重叠所省的 0.07 ms。[主存复制记录](host_gather.jsonl)。

据此实现 [GPU 索引映射主存探针](../../experiments/research_composed_operators/probe_mapped_bank.cu)：候选表用 `cudaHostAllocMapped` 一次分配在 pinned 主存，GPU 保留路由编号，单个 CUDA kernel 从映射的候选表按编号读取选中 BF16 权重并写入 HBM。CPU 对照使用**同一个 pinned 候选表**，聚拢到 pinned 暂存，再做 H2D。CPU 对照预先知道相同编号，因此没有计入 GPU→CPU 路由回传时间。两条路径的整个输出逐字节一致。每组 60 次，前五次预热排除，以下是 CPU wall time 中位数：

| 组宽、batch、候选数/组 | pinned 候选表 | 每批交付 | CPU 聚拢+H2D | GPU 直接读取 | 比值 |
|---|---:|---:|---:|---:|---:|
| 192、8、256 | 288 MiB | 9 MiB | 1.534 ms | 0.394 ms | **3.90×** |
| 256、8、256 | 512 MiB | 16 MiB | 3.037 ms | 0.686 ms | **4.42×** |

[192 维原始记录](mapped_192_clean.jsonl) · [256 维原始记录](mapped_256_clean.jsonl)。独立首次运行分别为 3.77×、4.71×，方向一致。编译命令：`/usr/local/cuda-12.4/bin/nvcc -O3 -std=c++17 -arch=sm_80 -ccbin /usr/bin/g++-12 probe_mapped_bank.cu -o probe_mapped_bank`。[CUDA 官方文档](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)说明映射的 pinned 主存可由设备访问，但访问仍经过 CPU–GPU 互连。

**新的系统候选：** 把 B 路由编号留在 GPU，绕开每 token 的编号回传和主存聚拢，直接按编号交付。当前数字只比较权重交付，未包含路由、A/B 计算和互连竞争；整个候选表需要固定在主存。下一步应接入真实 FFN，在固定 pinned 主存与 HBM 预算、相同 checkpoint 下比较完整推理。

## 6. 接入真实 FFN：固定 token 的 KV decode

已将 CUDA 映射主存选块接入 [执行层](../../experiments/research_composed_operators/execution_runtime.py) 和 [扩展](../../experiments/research_composed_operators/mapped_bank_extension.cu)。`mapped-pull` 在 GPU 上得到 A/B 路由编号，拷贝流依次按编号拉取两阶段选中权重；计算流先执行共享投影，分别等 A/B 的 ready event 后执行各阶段。没有 GPU→CPU 路由编号回传，也没有 CPU 选块临时缓冲。两个阶段仍保持原模型的算术和固定置换。

同一 100M token 双阶段 checkpoint、A100 BF16、8 个固定请求合成 batch=8、128 token 提示和每请求 63 个增量 token，三轮测量。短序列冒烟及两次完整测量均与参考实现的逐次 logits 完全一致。交换策略测量顺序后，结果如下；数值为各次三轮 P50 的中位数，单位 ms/批步：

| 策略 | 第一次 | 换序复测 |
|---|---:|---:|
| 候选表 GPU 常驻 | 5.191 | 5.125 |
| CPU 选块 + pinned 同步 H2D | 6.122 | 6.001 |
| GPU 路由编号 + 映射主存直接选块 | **5.352** | **5.417** |

映射主存路径相对同一批权重的 CPU 选块路径降低 **12.6% / 9.7%** 的解码 P50；相对常驻权重的执行路径多约 0.16 / 0.29 ms。[首轮原始记录](mapped_model_batch8.jsonl) · [换序复测](mapped_model_batch8_repeat.jsonl) · [冒烟](mapped_model_smoke.jsonl)。候选表不驻留 HBM，但当前小模型总候选表约 6.75 MiB，本身很容易常驻；因此这里的贡献是**把内存受限执行路径的交付开销显著压低**，还需要扩大模型与候选池来检验实际容量受限收益。所有实验边界和风险统一保留在本日志。

## 7. 完整 greedy 生成：TTFT 和 TPOT

新增 [生成对照入口](../../experiments/research_composed_operators/compare_generation.py)：同一 prompt 做 prefill、greedy `argmax`、KV cache 增量生成，计入每步模型执行与同步，不计 checkpoint 加载。TTFT 是从 prompt prefill 开始到首 token 算出；TPOT 是后续 63 步每个**批步**的 P50，因此 batch=8 时每步产出 8 个 token。128-token prompt、生成 64 token、A100 BF16，三轮。四策略生成的完整 token 序列 SHA256 一致。

| batch | 策略 | TTFT P50 | TPOT P50 | 64-token 总时延 P50 |
|---:|---|---:|---:|---:|
| 1 | GPU 常驻 | 5.28 ms | 4.56 ms | 293.39 ms |
| 1 | CPU 选块 + 同步 H2D | 30.93 ms | 5.18 ms | 358.56 ms |
| 1 | GPU 编号 + 映射主存 | **5.55 ms** | **5.02 ms** | **323.81 ms** |
| 8 | GPU 常驻 | 6.06 / 5.97 ms | 5.21 / 5.09 ms | 335.05 / 327.16 ms |
| 8 | CPU 选块 + 同步 H2D | 413.54 / 412.42 ms | 6.12 / 5.94 ms | 799.32 / 789.27 ms |
| 8 | GPU 编号 + 映射主存 | **9.90 / 10.12 ms** | **5.39 / 5.37 ms** | **349.74 / 348.70 ms** |

batch=8 的两组数字为原顺序与换序复测。[batch=1 原始记录](generation_batch1.jsonl) · [batch=8 原顺序](generation_batch8.jsonl) · [batch=8 换序](generation_batch8_repeat.jsonl)。该路径把 batch=8 的首 token 等待从约 413 ms 降到约 10 ms，完整 64-token 生成从约 0.80 s 降到约 0.35 s。它与原来的固定 token 回放属于不同实验；上述表格才包含真实生成的 TTFT/TPOT。后续研究应扩大候选池和参数规模，并加入更强的主存交付实现；这些实验设计边界只在本地日志维护。

## 8. 更强主存基线与候选池扩容

先把 CPU 路径的 prefill 选块也改为直接写入 pinned 缓冲，避免先分配大型 pageable 选中张量再 pin。对已训练 29.83M 参数 checkpoint，batch=8、128-token prompt、生成 64 token，强 CPU 路径的 TTFT 为 **110.59 ms**、TPOT 为 **6.097 ms/批步**、总生成时延 **495.50 ms**；同场 GPU 映射主存路径分别为 **9.18 ms、5.320 ms、344.69 ms**，常驻路径为 **5.89 ms、5.031 ms、323.15 ms**。输出 token 哈希一致。先前 413 ms 的 CPU TTFT 是较弱 prefill 实现的结果，后续对照采用此更强实现。[强基线原始记录](generation_batch8_strong.jsonl)。

再用 [确定性形状检查点生成器](../../experiments/research_composed_operators/make_shape_checkpoint.py)构造 1536 维、8 组、组宽 192、两层的同结构模型，只改每组候选数 64→256。这里使用未训练参数，目的仅是查看执行成本随候选池容量如何变化，不用于质量结论。两个模型在每种执行策略内完成相同的 greedy 生成和参考输出核对。batch=8、64-token prompt、生成 32 token、两轮结果如下：

| 候选数/组 | BF16 候选表 | GPU 映射主存 TTFT | GPU 映射主存 TPOT | CPU 交付 TPOT | 常驻 TPOT |
|---:|---:|---:|---:|---:|---:|
| 64 | 144 MiB | 49.47 ms | 2.015 ms | 6.299 ms | 1.888 ms |
| 256 | 576 MiB | 49.89 ms | 1.983 ms | 6.391 ms | 1.833 ms |

[64 候选原始记录](shape_n64_generation.jsonl) · [256 候选原始记录](shape_n256_generation.jsonl)。在此规模和分布下，扩大候选池四倍没有显著拉长 GPU 按编号交付的 TTFT/TPOT；两次均只读取路由实际选中的权重。候选表固定在主存中的容量随候选数增长，完整模型的质量和更大容量区间仍需单独研究。

## 9. 接入开源推理引擎

新增 [SGLang 外部模型适配](../../integrations/sglang_micro/README.md)，使用 KTransformers 所带 SGLang 的请求调度、KV cache、RadixAttention 和 HTTP 接口；我们的双阶段 FFN 保持原参数和路由语义。将远端 100M-token `two` checkpoint 导出为 `config.json` 和 safetensors，87 个张量在本地小模型上逐项验证导出值与源 checkpoint 相同。远端 SGLang 正确识别 `MicroComposedForCausalLM`，A100 BF16 下 `resident` 和 `mapped-pull` 两策略均启动服务并完成 `/generate` 请求。

固定贪心生成 4 token，三组提示长度 4、5、32，`mapped-pull` 的 `output_ids` 与原 PyTorch `CausalTransformer` 在同一 checkpoint 上全部一致。长度 4 提示的输出为 `[286, 262, 995, 338]`；`resident` 也得到相同输出。服务验证后已停止，A100 显存回到 1 MiB。远端实验文件置于 `/data/qinzy/micro-tiles.K7DSKT/sglang_source`、`sglang_micro` 与 `sglang_export`，没有改写远端仓库。

本次只完成服务级正确性冒烟。首个 `mapped-pull` 请求包含约 27 秒 CUDA 扩展编译，不能用于 TTFT/TPOT。尚未对 SGLang 的并发、连续批处理、前缀缓存及稳态 TTFT/TPOT 建立成对测量；此前第 7、8 节数据来自自建 PyTorch 生成入口，不能直接称为 SGLang 结果。当前模型本身不是传统完整专家 MoE，因此 KTransformers 的现成 Mixtral 专家核不能直接表示该双阶段 FFN；后续可在同一 SGLang 服务框架下比较原模型、标准 MoE 和双阶段模型。
