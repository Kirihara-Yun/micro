param(
    [Parameter(Mandatory=$true)][string]$Template,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Evidence
)

$ErrorActionPreference = 'Stop'

function RGB([string]$hex) {
    [Convert]::ToInt32($hex.Substring(0,2),16) + 256*[Convert]::ToInt32($hex.Substring(2,2),16) +
      65536*[Convert]::ToInt32($hex.Substring(4,2),16)
}

$ink=RGB '142F49'; $blue=RGB '2865A0'; $pale=RGB 'E9F1F8'; $muted=RGB '516676'
$light=RGB 'F3F6F8'; $rule=RGB 'B5C8D9'; $accent=RGB 'AE642B'; $white=RGB 'FFFFFF'

function Box($s,$x,$y,$w,$h,$color) {
    $a=$s.Shapes.AddShape(1,$x,$y,$w,$h)
    $a.Fill.ForeColor.RGB=$color
    $a.Line.Visible=0
}

function Label($s,$x,$y,$w,$h,[string]$text,[int]$size,$color,[bool]$bold=$false,[int]$align=1) {
    $a=$s.Shapes.AddTextbox(1,$x,$y,$w,$h)
    $frame=$a.TextFrame
    $frame.MarginLeft=0; $frame.MarginRight=0; $frame.MarginTop=0; $frame.MarginBottom=0
    $frame.WordWrap=-1
    $range=$frame.TextRange
    $range.Text=$text
    $range.Font.Name='Times New Roman'
    $range.Font.NameFarEast='Microsoft YaHei'
    $range.Font.Size=$size
    $range.Font.Color.RGB=$color
    $range.Font.Bold=$(if ($bold) {-1} else {0})
    $range.ParagraphFormat.Alignment=$align
}

function Page([string]$title,[string]$subtitle,[string]$takeaway,[string]$source) {
    $s=$script:deck.Slides.Add($script:deck.Slides.Count+1,12)
    $s.FollowMasterBackground=0
    $s.Background.Fill.ForeColor.RGB=$white
    Label $s 45 12 870 47 $title 28 (RGB '161616') $true 2
    Box $s 0 66 960 2 $blue
    Box $s 48 87 7 7 $blue
    Label $s 65 80 842 53 $subtitle 16 $ink
    Box $s 55 476 850 1 $rule
    Label $s 55 488 850 25 $takeaway 16 $ink $true 2
    Label $s 55 520 842 13 $source 9 $muted
    Label $s 908 519 18 13 $s.SlideIndex 10 $blue $false 3
    return $s
}

function Panel($s,$x,$y,$w,$h,$title) {
    Box $s $x $y $w $h $light
    Label $s ($x+14) ($y+10) ($w-28) 27 $title 17 $ink $true
    Box $s ($x+14) ($y+42) ($w-28) 1 $rule
}

function Bars($s,$x,$y,$w,$extent,$items,[string]$units,[int]$spacing=37) {
    for($i=0;$i -lt $items.Count;$i++){
        $item=$items[$i]
        $top=$y+($i*$spacing)
        $barWidth=($w-147)*$item.Value/$extent
        Label $s $x ($top+1) 130 28 $item.Name 13 $ink
        if ($barWidth -gt 0) { Box $s ($x+127) $top $barWidth 24 $item.Color }
        Label $s ($x+131+$barWidth) ($top+2) 75 24 ($item.Display+$units) 13 $ink $true
    }
}

function Stat($s,$x,$y,$w,$value,$caption) {
    Box $s $x $y $w 88 $pale
    Label $s ($x+8) ($y+5) ($w-16) 39 $value 33 $blue $true 2
    Label $s ($x+8) ($y+51) ($w-16) 31 $caption 13 $ink $false 2
}

function Row($s,$x,$y,$w,$tag,$detail) {
    Box $s $x $y $w 50 $pale
    Box $s $x $y 4 50 $blue
    Label $s ($x+12) ($y+7) 140 35 $tag 15 $ink $true
    Label $s ($x+153) ($y+7) ($w-161) 40 $detail 13 $ink
}

function CompareMeanTail($s,$rows,$leftTitle,$rightTitle,$leftMax,$rightMax) {
    Panel $s 62 143 412 294 $leftTitle
    $left=@(foreach($row in $rows){
        @{Name=$row.label; Value=$row.mean; Display=('{0:F1}' -f $row.mean); Color=$(if($row.whole){$rule}else{$blue})}
    })
    Bars $s 78 204 325 $leftMax $left ''
    Panel $s 492 143 406 294 $rightTitle
    $right=@(foreach($row in $rows){
        @{Name=$row.label; Value=$row.p95; Display=('{0:F0}' -f $row.p95); Color=$(if($row.whole){$rule}else{$blue})}
    })
    Bars $s 507 204 320 $rightMax $right ''
}

$data=$null
if($Evidence -and (Test-Path -LiteralPath $Evidence)) {
    $data=Get-Content -LiteralPath $Evidence -Raw -Encoding UTF8 | ConvertFrom-Json
}
$app=New-Object -ComObject PowerPoint.Application
$sourceDeck=$app.Presentations.Open((Resolve-Path -LiteralPath $Template).Path,-1,0,0)
$outputPath=[IO.Path]::GetFullPath($Output)
if($outputPath -eq $sourceDeck.FullName){throw 'Keep the source template intact'}
[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($outputPath))
$temp=Join-Path ([IO.Path]::GetDirectoryName($outputPath)) ('.micro-'+[guid]::NewGuid().ToString()+'.pptx')
$sourceDeck.SaveCopyAs($temp)
$sourceDeck.Close()
$script:deck=$app.Presentations.Open($temp,0,0,0)
try {
    $original=$deck.Slides.Count

    $s=Page 'micro：从整专家缓存到可分段权重交付' '单卡 MoE 研究进展。用原生 baseline 定位瓶颈，用固定权重、固定输入和固定预算检验子专家交付。' '优先验证关键路径和容量收益，再决定是否扩大训练。' '2026-11-28 组会研究记录  |  A100 80GB PCIe  |  micro'
    Stat $s 62 153 253 '3/3' '跨组交换的验证 NLL 改善方向一致'
    Stat $s 353 153 253 '2' '同一层输入确定两阶段的精确路由'
    Stat $s 644 153 253 '1' '一块 A100 上的可复现实验'
    Panel $s 62 269 835 173 '本轮要决定什么'
    Row $s 78 321 802 '系统路径' '哪些收益来自少搬字节，哪些来自更早就绪，哪些只是忽略了暂存预算？'
    Row $s 78 380 802 '科研判断' '保留有证据的组成模型，把机制对照与新贡献分开，给负结果明确的停止条件。'

    $s=Page '原生 baseline 回答不同机制问题' '三条路径各有自己的模型、权重格式和后端。统一记录实验配置，同模型收益用匹配对照归因。' 'micro 的待证问题是同一次前向中的精确请求如何按依赖交付。' 'Pre-Gated MoE · ISCA 2024  |  KTransformers · SOSP 2025  |  DAC 27 MECC'
    Panel $s 62 140 835 300 '三条可复现路径'
    Row $s 78 194 802 'Pre-Gated MoE' 'Switch T5。用上一块的门控提前选中专家，异步搬权重到 GPU。源码 6b0a666。'
    Row $s 78 259 802 'KTransformers' 'Mixtral。CPU 专家核与 GPU 主干协作，需匹配精度和 CPU 后端。源码 ca198c5。'
    Row $s 78 324 802 'DAC 27 MECC' '完整专家、初始放置和 HBM/CPU 联合替换。已有真实整专家工作负载与原生冒烟。'
    Label $s 78 395 802 26 '以上原生系统保留独立复现入口，PyTorch 对照用于隔离机制。' 14 $muted

    $s=Page '跨组交换的质量收益可重复，幅度有波动' '50M tokens。每个种子内匹配初始化和训练条件，比较跨组交换与恒等索引。' '平均改善 0.0147 NLL。双阶段的解码成本要另外解决。' 'REPORT_SWAP_FOLLOWUP.md  |  855aae1  |  NLL(恒等) − NLL(交换)'
    Panel $s 62 142 490 294 '三个配对种子的 NLL 改善'
    Bars $s 80 213 388 0.03 @(
        @{Name='20261123'; Value=.0258; Display='0.0258'; Color=$blue},
        @{Name='20261124'; Value=.0128; Display='0.0128'; Color=$blue},
        @{Name='20261125'; Value=.0056; Display='0.0056'; Color=$blue}
    ) ''
    Panel $s 576 142 321 294 '结果怎样用'
    Label $s 593 204 284 77 '三个终点都为正。最小效应只有最大效应的约五分之一。' 17 $ink
    Label $s 593 296 284 94 'Profiler 中双阶段的路由、索引和块乘均更重。硬件优化必须单独测量。' 16 $ink

    $s=Page '两阶段调度：同一输入决定全部请求' '路由同时可知，激活仍沿第一阶段、通道交换、第二阶段流动。固定 checkpoint 可直接比较三种交付顺序。' '先保留同步合并。当前 PyTorch 异步事件与提交开销超过可覆盖窗口。' 'A100 BF16 固定 token 回放  |  两个 checkpoint  |  3 轮每轮 P50 的中位数'
    Panel $s 62 141 412 299 '模型依赖'
    Row $s 79 193 377 '输入 x' '路由器 1 与路由器 2 同时读 x'
    Row $s 79 255 377 '第一阶段' '选块 → 组内乘 → 通道交换'
    Row $s 79 317 377 '第二阶段' '使用交换后激活和自己的块'
    Panel $s 491 141 406 299 '种子 20261123 的 P50'
    Bars $s 510 199 315 6 @(
        @{Name='全驻留'; Value=4.432; Display='4.43'; Color=$rule},
        @{Name='逐阶段同步'; Value=5.277; Display='5.28'; Color=$blue},
        @{Name='联合同步'; Value=4.989; Display='4.99'; Color=$blue},
        @{Name='分阶段异步'; Value=5.768; Display='5.77'; Color=$accent}
    ) ' ms'
    Label $s 509 369 360 55 '异步为 pinned 对照。对应联合 pinned 路径为 5.12 ms。' 12 $muted

    $s=Page '真实 Mixtral 权重：提早开算与整体完成' 'FP16 单专家 336 MiB。整专家和分片读相同的权重字节；直接读入对齐的 pinned 内存，避免中间复制。' '首片更早可用，整体完成仍由剩余读取决定。' '三名真实 Mixtral 专家  |  Linux O_DIRECT  |  FP16  |  先导批次'
    Panel $s 62 144 834 296 'L15 E3 首批计算时间与完整输出时间'
    $whole=330.03; $pipe=325.04; $firstWhole=329.72; $firstPipe=83.43
    if($data -and $data.mixtral){$whole=$data.mixtral.whole; $pipe=$data.mixtral.pipeline; $firstWhole=$data.mixtral.first_whole; $firstPipe=$data.mixtral.first_pipeline}
    Bars $s 80 207 610 360 @(
        @{Name='整专家 · 开算'; Value=$firstWhole; Display=('{0:F1}' -f $firstWhole); Color=$rule},
        @{Name='四分片 · 开算'; Value=$firstPipe; Display=('{0:F1}' -f $firstPipe); Color=$blue},
        @{Name='整专家 · 完成'; Value=$whole; Display=('{0:F1}' -f $whole); Color=$rule},
        @{Name='四分片 · 完成'; Value=$pipe; Display=('{0:F1}' -f $pipe); Color=$blue}
    ) ' ms'
    Label $s 79 381 783 39 '四分片双缓冲的显存权重暂存为 168 MiB，整专家为 336 MiB。文件系统直读无法证明 RAID 控制器冷缓存。' 13 $muted

    if($data -and $data.geometry){
        $s=Page '分片越细，首片越早，整体完成有拐点' '固定 L15 E3 权重和 batch=1。各配置使用两槽流水、对齐 pinned 直读，读入同样的 336 MiB。' '四片在本设备上最快。继续细分可压低暂存，但要付出更多读取请求。' '原始数据 expert_delivery_raw.jsonl  |  每配置 7 次  |  图示为中位数'
        Panel $s 62 143 412 293 '至首批 GPU 计算（ms）'
        $starts=@(foreach($row in $data.geometry){
            @{Name=([string]$row.tiles+' 片'); Value=$row.first_compute_p50_ms; Display=('{0:F1}' -f $row.first_compute_p50_ms); Color=$blue}
        })
        Bars $s 78 203 326 180 $starts ''
        Panel $s 491 143 406 293 '至完整专家输出（ms）'
        $ends=@(foreach($row in $data.geometry){
            @{Name=([string]$row.tiles+' 片'); Value=$row.wall_p50_ms; Display=('{0:F1}' -f $row.wall_p50_ms); Color=$(if($row.tiles -eq 4){$blue}else{$rule})}
        })
        Bars $s 507 203 319 390 $ends ''
        Label $s 78 369 780 45 '2、4、8、16 片的 GPU 权重暂存预算实际用量分别为 336、168、84、42 MiB。' 13 $muted

        $s=Page '真正少读权重，比提前开算更有效' '在相同八分片执行器里提高预驻留份额。每次仍执行整个专家，GPU 汇总全部分片。' '单专家结果显示字节缩减的潜力。多专家等字节驻留必须在真实路由上复验。' 'L15 E3 · batch=1  |  每配置 7 次  |  O_DIRECT 请求与内核读取字节均已核对'
        Panel $s 62 143 408 294 '剩余直读权重（MiB）'
        $bytes=@(foreach($row in $data.partial){
            @{Name=('常驻 '+$row.resident_tiles+' / 8 片'); Value=$row.disk_mib; Display=('{0:F0}' -f $row.disk_mib); Color=$blue}
        })
        Bars $s 78 199 324 360 $bytes ''
        Panel $s 491 143 406 294 '完整输出 P50（ms）'
        $latencies=@(foreach($row in $data.partial){
            @{Name=('常驻 '+$row.resident_tiles+' / 8 片'); Value=$row.wall_p50_ms; Display=('{0:F1}' -f $row.wall_p50_ms); Color=$blue}
        })
        Bars $s 507 199 321 360 $latencies ''
        Label $s 78 394 776 24 '本页驻留预算随片数变化，用于隔离少读字节的作用。' 13 $muted
    }

    if($data -and $data.dac_probe){
        $s=Page '先调优 DAC 的真实缺页交付路径' '用同一原生 FP16 文件和同一 GPU 前向，对照 DAC 原生读入并 pin，与直接读入对齐的 pinned 存储。' '两条路径读取同样多的字节，输出逐元素一致。收益仍需在缓存混合命中时复验。' 'probe_dac_pinned_store.py  |  8 次每路径  |  等权重、等 I/O 有效载荷'
        Panel $s 62 143 837 290 '从取权重到输出（ms）'
        $items=@(foreach($row in $data.dac_probe){
            @{Name=$row.label; Value=$row.ms; Display=('{0:F0}' -f $row.ms); Color=$(if($row.direct){$blue}else{$rule})}
        })
        Bars $s 77 204 628 1450 $items ' ms'
        Label $s 77 371 777 38 '每次内核读量 336 MiB。此对照同时改变文件读取接口与暂存复制，需独立拆因。' 13 $muted
    }

    if($data -and $data.dac_cache){
        $s=Page '调优进入原生缓存后，缺失尾部仍下降' '两层各回放 168 个真实激活 token。使用原生 DAC HBM 与 CPU 缓存，只替换冷缺失的取权重接口。' '这是单层专家路径，原生缓存命中与数值结果一致。整模型收益另测。' 'native_dac_cache_replay.json  |  每层 1 个 HBM 槽与 2 个 CPU 槽  |  L0 反序运行'
        Panel $s 62 143 412 292 '每 token 的专家路径 P50（ms）'
        $med=@(foreach($row in $data.dac_cache){
            @{Name=$row.label; Value=$row.p50; Display=('{0:F0}' -f $row.p50); Color=$(if($row.direct){$blue}else{$rule})}
        })
        Bars $s 78 204 326 1500 $med ''
        Panel $s 491 143 406 292 '每 token 的专家路径 P95（ms）'
        $tail=@(foreach($row in $data.dac_cache){
            @{Name=$row.label; Value=$row.p95; Display=('{0:F0}' -f $row.p95); Color=$(if($row.direct){$blue}else{$rule})}
        })
        Bars $s 507 204 320 2900 $tail ''
        Label $s 78 370 780 36 'L15 两条路径都约 54.5% 访问触发存储缺失。L0 为约 64.3%。' 13 $muted
    }

    if($data -and $data.e2e){
        $s=Page '完整 Mixtral 32 层，数值一致的端到端先导' '同一 A100、同一 FP16 权重、同一原生 DAC 缓存。8 个输入 token，1 个首 token 加 4 次增量前向。' '这组强制落盘的单请求支持直接交付优化。更长输入和多请求仍需复验。' 'mixtral_native_vs_direct_e2e.json  |  TTFT 排除模型加载  |  增量值为 4 步中位数'
        Panel $s 62 143 412 294 '首 token（秒）'
        $ttft=@(foreach($row in $data.e2e){
            @{Name=$row.label; Value=$row.ttft; Display=('{0:F1}' -f $row.ttft); Color=$(if($row.whole){$rule}else{$blue})}
        })
        Bars $s 78 210 326 250 $ttft ''
        Panel $s 491 143 407 294 '增量解码（秒 / token）'
        $decode=@(foreach($row in $data.e2e){
            @{Name=$row.label; Value=$row.decode_p50; Display=('{0:F1}' -f $row.decode_p50); Color=$(if($row.whole){$rule}else{$blue})}
        })
        Bars $s 507 210 321 47 $decode ''
        Label $s 79 331 778 62 '每一步 logits 的 SHA256、生成 token、逐层缓存访问统计、CUDA 分配峰值均一致。' 15 $ink
    }

    if($data -and $data.staging){
        $s=Page '冷存与热页的最优交付不同' '同一专家做暂存拆因。冷读方法全部读取 336 MiB；热页对照由内核确认零物理读。' '保留两种后端。热页常驻时直接读入 pinned 最快，强制冷缺失时选择 O_DIRECT。' 'dac_staging_ablation.json  |  固定 FP16 输出  |  每条件 8 次'
        Panel $s 62 143 412 292 '冷缺失完成时间（ms）'
        $cold=@(foreach($row in $data.staging.cold){
            @{Name=$row.label; Value=$row.ms; Display=('{0:F0}' -f $row.ms); Color=$(if($row.whole){$rule}else{$blue})}
        })
        Bars $s 78 206 327 1450 $cold ''
        Panel $s 491 143 407 292 '热页回放完成时间（ms）'
        $warm=@(foreach($row in $data.staging.warm){
            @{Name=$row.label; Value=$row.ms; Display=('{0:F0}' -f $row.ms); Color=$(if($row.label -eq 'pinned 直读'){$rule}else{$blue})}
        })
        Bars $s 506 206 328 410 $warm ''
        Label $s 79 359 775 41 '同一 pinned 读缓冲在两个场景中都用来去除额外暂存复制。' 13 $muted
    }

    if($data -and $data.host){
        $s=Page '真实内存限额下，读盘量与延迟可以分离' '相同 L15 专家请求，1、2、4 GiB 独立 cgroup 限额。比较内核页缓存与用户态直接读 LRU。' '容量仅容纳部分专家时，先同时报告物理读量与尾延迟。此处 2 GiB 是二者不一致的例子。' 'host_cache_cgroup.json  |  16 token 预热，80 token 测量  |  CPU 读取回放'
        Panel $s 62 143 412 294 '内核计量的读取量（GiB）'
        $reads=@(foreach($row in $data.host){
            $method=if($row.explicit){'显式 LRU'}else{'页缓存'}
            @{Name=('{0} GiB · {1}' -f $row.limit,$method); Value=$row.read_gib; Display=('{0:F2}' -f $row.read_gib); Color=$(if($row.explicit){$blue}else{$rule})}
        })
        Bars $s 78 195 311 43 $reads '' 33
        Panel $s 491 143 407 294 '每 token 读取时间 P95（ms）'
        $tails=@(foreach($row in $data.host){
            $method=if($row.explicit){'显式 LRU'}else{'页缓存'}
            @{Name=('{0} GiB · {1}' -f $row.limit,$method); Value=$row.p95; Display=$(if($row.p95 -lt 1){'<1'}else{'{0:F0}' -f $row.p95}); Color=$(if($row.explicit){$blue}else{$rule})}
        })
        Bars $s 506 195 307 1350 $tails '' 33
    }

    $s=Page '布局影响读取请求，缓存预算决定影响多大' '固定 16 KiB 物理段，按完整请求拆分校准与留出。先用同一批路由比较不同装箱，后加入等字节缓存。' '后续将物理读取、缓存驻留和计算分片分别选择。' 'DAC27_TO_MICRO.md  |  64 条固定输入  |  32 条留出  |  每层每 token'
    Panel $s 62 144 412 292 '阶段一所需段数'
    Bars $s 78 219 326 9 @(
        @{Name='自然顺序'; Value=7.87; Display='7.87'; Color=$rule},
        @{Name='阶段内共选'; Value=4.73; Display='4.73'; Color=$blue},
        @{Name='跨阶段共选'; Value=5.92; Display='5.92'; Color=$accent}
    ) ''
    Panel $s 491 144 406 292 '两阶段联合所需段数'
    Bars $s 507 219 322 17 @(
        @{Name='自然顺序'; Value=15.87; Display='15.87'; Color=$rule},
        @{Name='阶段内共选'; Value=10.24; Display='10.24'; Color=$blue},
        @{Name='跨阶段共选'; Value=8.90; Display='8.90'; Color=$accent}
    ) ''
    Label $s 78 373 780 37 '读段数是离线账目。增大段可能减少请求，同时增加读入字节。' 13 $muted

    if($data -and $data.residency){
        $s=Page '真实路由下，逐层更稳不保证全路径更稳' 'Mixtral 的 16 层 FP16 前缀。20 个输入，按完整提示校准和留出。固定相同静态驻留字节。' '联合优化在本次拆分降低尾部，代价是平均读量增加约 2.8%。' 'mixtral_joint_residency.json  |  168 个留出 token  |  离线缺片数量'
        Panel $s 62 142 410 297 '平均缺片数'
        $meanItems=@(foreach($row in $data.residency){
            @{Name=$row.label; Value=$row.mean; Display=('{0:F1}' -f $row.mean); Color=$(if($row.whole){$rule}else{$blue})}
        })
        Bars $s 78 209 327 110 $meanItems ''
        Panel $s 491 142 406 297 '缺片数 P95'
        $p95Items=@(foreach($row in $data.residency){
            @{Name=$row.label; Value=$row.p95; Display=[string]$row.p95; Color=$(if($row.whole){$rule}else{$blue})}
        })
        Bars $s 506 209 318 110 $p95Items ''
        Label $s 78 368 781 39 '每层保留两名专家等量的字节。打乱层间拟合对应关系的对照，P95 为 103 片。' 13 $muted
    }

    if($data -and $data.physical){
        $s=Page '等字节物理回放：实际尾部改善有代价' 'L0 与 L15 的留出真实路由。三组驻留权重字节和暂存上限一致，使用同一四片交付器。' '在这组输入中，联合分片降低 P95，整专家策略的平均时间更低。' 'physical_tile_residency.json  |  每方向 64 token  |  正序和反序的指标取平均'
        CompareMeanTail $s $data.physical '平均完成时间（ms）' '完成时间 P95（ms）' 1100 1400
        Label $s 78 365 780 44 '两层共驻留 1344 MiB，另用 168 MiB GPU 暂存。输出逐元素一致。' 13 $muted
    }

    if($data -and $data.fineweb){
        $s=Page '扩大到真实增量路径后，仍需强对照' 'FineWeb 验证数据抽样 48 段。每段先做 KV prefill，再重放 64 个增量 token。留出 1536 token。' '整专家 LRU 省平均读量，分片控制尾部。此负载的尾部改善无法单独归因于层间对齐。' 'fineweb_incremental_residency.json  |  每层两专家等量字节  |  16 层逻辑缺片数'
        CompareMeanTail $s $data.fineweb '每 token 平均缺片数' '每 token 缺片数 P95' 105 125
        Label $s 78 369 780 41 '打乱跨层拟合对齐与联合分片的 P95 在这组留出数据上均为 99。' 13 $muted
    }

    if($data -and $data.global_residency){
        $s=Page '允许预算跨层调配，分片的额外尾部收益缩小' 'FineWeb 留出增量路径。固定全局字节数，同时允许整专家和分片在各层之间重新分配预算。' '跨层整专家比每层等额分配省 16 个 P95 缺片。对它再改成分片只省 2 片，并多读约 0.7%。' 'fineweb_global_residency.json  |  等于 32 名专家的全局驻留预算  |  离线逻辑账目'
        CompareMeanTail $s $data.global_residency '每 token 平均缺片数' '每 token 缺片数 P95' 105 125
        Label $s 78 368 780 42 '尾部用校准数据优化，均值最多放宽 5%。分片从跨层整专家解出发。' 13 $muted
    }

    $s=Page '决定下一轮投入的验证门槛' '先交付可复现的机制证据。每项对照同时保留获胜和失败的配置。' '阶段重叠只有在相同预算下改善完整输出，才进入原生推理集成。' '代码与证据入口见 micro 的 DAC 27 接入方案和研究日志。'
    Panel $s 62 142 835 296 '优先顺序'
    Row $s 78 195 802 '短期验收' '复核真实 Mixtral 的专家路由与输入。报告完整输出等待、暂存字节和数值误差。'
    Row $s 78 255 802 '容量对照' '等字节比较整专家驻留与分片驻留，保留峰值工作集和留出路径下的尾部读量。'
    Row $s 78 315 802 '投资边界' '明确压力区间和反例后再考虑接入原生内核或扩大训练。'

    for($i=$original;$i -ge 1;$i--){$deck.Slides.Item($i).Delete()}
    for($i=1;$i -le $deck.Slides.Count;$i++){
        $slide=$deck.Slides.Item($i)
        $slide.Shapes.Item($slide.Shapes.Count) | Out-Null
        foreach($sh in $slide.Shapes){
            if($sh.HasTextFrame -eq -1 -and $sh.Left -gt 900 -and $sh.Top -gt 510){
                $sh.TextFrame.TextRange.Text=[string]$i
            }
        }
    }
    $deck.Save()
} finally {
    $deck.Close()
}
Move-Item -LiteralPath $temp -Destination $outputPath -Force
Write-Output $outputPath
