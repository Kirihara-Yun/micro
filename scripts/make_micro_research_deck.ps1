param(
    [Parameter(Mandatory=$true)][string]$Template,
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$Evidence
)

$ErrorActionPreference='Stop'
function RGB([string]$h) { [Convert]::ToInt32($h.Substring(0,2),16)+256*[Convert]::ToInt32($h.Substring(2,2),16)+65536*[Convert]::ToInt32($h.Substring(4,2),16) }
$navy=RGB '163A62'; $ink=RGB '172B3D'; $muted=RGB '425B72'; $bg=RGB 'FFFFFF'
$blue=RGB '2866A1'; $soft=RGB 'E8F1F8'; $line=RGB 'BBCAD8'; $white=RGB 'FFFFFF'
$black=RGB '151515'; $red=RGB 'DE342D'; $amberText=RGB 'A67240'

function Rect($s,$x,$y,$w,$h,$color) {
    $a=$s.Shapes.AddShape(1,$x,$y,$w,$h)
    $a.Fill.Solid(); $a.Fill.ForeColor.RGB=$color; $a.Line.Visible=0
}
function Txt($s,$x,$y,$w,$h,[string]$text,[int]$size,$color,[bool]$bold=$false,[int]$align=1) {
    $a=$s.Shapes.AddTextbox(1,$x,$y,$w,$h)
    $f=$a.TextFrame
    $f.MarginLeft=0; $f.MarginRight=0; $f.MarginTop=0; $f.MarginBottom=0; $f.WordWrap=-1
    $f.AutoSize=0
    $r=$f.TextRange; $r.Text=$text
    $r.Font.Name='Times New Roman'; $r.Font.NameFarEast='SimSun'; $r.Font.Size=$size
    $r.Font.Color.RGB=$color; $r.Font.Bold=$(if($bold){-1}else{0}); $r.ParagraphFormat.Alignment=$align
    $a.Width=$w; $a.Height=$h
}
function Segment($s,$x1,$y1,$x2,$y2,$color,[float]$weight=1,[bool]$arrow=$false) {
    $a=$s.Shapes.AddLine($x1,$y1,$x2,$y2)
    $a.Line.ForeColor.RGB=$color; $a.Line.Weight=$weight
    if($arrow){$a.Line.EndArrowheadStyle=3}
}
function Blank {
    $s=$script:deck.Slides.Add($script:deck.Slides.Count+1,12)
    $s.DisplayMasterShapes=0; $s.FollowMasterBackground=0; $s.Background.Fill.Solid()
    $s.Background.Fill.ForeColor.RGB=$bg
    return $s
}
function Page([string]$section,[string]$title,[string]$subtitle,[string]$source,[string]$notes) {
    $s=Blank
    Txt $s 42 9 876 43 "$($section): $title" 28 $black $true 2
    Rect $s 0 66 960 2 $navy
    Rect $s 55 79 8 8 $blue
    Txt $s 73 74 825 69 $subtitle 17 $ink $true
    Segment $s 61 472 898 472 $line
    Txt $s 61 514 804 17 $source 9 $muted
    Txt $s 871 510 45 19 ([string]($s.SlideIndex-$script:original)) 11 $red $false 3
    Notes $s $notes
    return $s
}
function Notes($s,[string]$value) {
    $s.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text=$value
}
function Heading($s,$x,$y,$w,$text) { Txt $s $x $y $w 28 $text 18 $navy $true 2 }
function Band($s,[string]$value) {
    Txt $s 61 480 837 26 $value 16 $navy $true 2
}
function Node($s,$x,$y,$w,$h,$title,$body,[bool]$active=$false) {
    Rect $s $x $y $w $h $(if($active){$blue}else{$soft})
    Txt $s ($x+12) ($y+11) ($w-24) 29 $title 17 $(if($active){$white}else{$ink}) $true
    if($body){Txt $s ($x+12) ($y+43) ($w-24) ($h-44) $body 13 $(if($active){$white}else{$muted})}
}
function Bar($s,$x,$y,$label,$value,$scale,$display,$color) {
    Txt $s $x ($y-1) 114 24 $label 14 $muted
    $w=$value*$scale
    if($w -gt 0){Rect $s ($x+116) $y $w 20 $color}
    Txt $s ($x+125+$w) ($y-2) 82 25 $display 15 $ink $true
}
function TileRow($s,$x,$y,[int]$kept,$caption) {
    for($i=0;$i -lt 4;$i++){
        Rect $s ($x+($i*67)) $y 59 38 $(if($i -lt $kept){$blue}else{$line})
    }
    Txt $s $x ($y+45) 257 28 $caption 14 $muted
}
function Highlight($s,$x,$y,$value,$caption) {
    Txt $s $x $y 260 65 $value 48 $navy $true 2
    Txt $s ($x+1) ($y+67) 264 40 $caption 16 $muted $false 2
}

$data=Get-Content -LiteralPath $Evidence -Raw -Encoding UTF8 | ConvertFrom-Json
$app=New-Object -ComObject PowerPoint.Application
$templatePath=(Resolve-Path -LiteralPath $Template).Path
$outputPath=[IO.Path]::GetFullPath($Output)
if($templatePath -eq $outputPath){throw 'Use a separate output file'}
[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($outputPath))
$temp=Join-Path ([IO.Path]::GetDirectoryName($outputPath)) ('.micro-'+[guid]::NewGuid()+'.pptx')
$source=$app.Presentations.Open($templatePath,-1,0,0)
try {$source.SaveCopyAs($temp)} finally {$source.Close()}
$script:deck=$app.Presentations.Open($temp,0,0,0)
$script:original=$deck.Slides.Count
try {
    $s=Page 'Research Problem' '单卡 MoE 的权重交付' 'MoE 每层选出少数专家。显存装不下全部权重时，缺失数据必须先到达，token 才能继续向前。研究问题是如何在等预算下选择交付粒度与时机。' 'micro 组会研究进展  /  2026.11.28  /  固定权重、路由、输入与 GPU 驻留字节' '比较同模型的整专家与分片。单独记录完整输出、首批计算、实际磁盘字节与分片暂存。路径尾部是跨层合计。'
    Rect $s 61 154 511 289 (RGB 'F4F7F9')
    Heading $s 75 165 480 '从专家路由到计算'
    Segment $s 75 196 558 196 $line
    Txt $s 80 213 126 24 '本层选中专家' 15 $navy $true
    for($i=0;$i -lt 8;$i++){
        $x=205+43*$i; $hit=$i -in @(2,6)
        Rect $s $x 207 34 28 $(if($hit){$blue}else{$soft})
        Txt $s $x 212 34 21 ('E'+($i+1)) 14 $(if($hit){$white}else{$navy}) $true 2
    }
    $tiers=@(@('GPU 显存','命中后直接执行'),@('CPU 主存','权重搬运到 GPU，或在 CPU 上执行'),@('存储','读取缺失权重，再交付给计算端'))
    for($i=0;$i -lt 3;$i++){
        $y=253+55*$i; $row=$tiers[$i]
        Rect $s 76 $y 480 42 $white
        Rect $s 76 $y 5 42 $(if($i -eq 2){$blue}else{$line})
        Txt $s 88 ($y+10) 112 26 $row[0] 16 $navy $true
        Txt $s 204 ($y+10) 343 26 $row[1] 15 $navy
    }
    Heading $s 594 165 301 '等预算下的两个问题'
    Segment $s 595 196 892 196 $line
    Rect $s 596 207 295 87 $soft
    Txt $s 609 217 275 28 '交付粒度' 17 $navy $true
    Txt $s 609 249 270 38 '保留部分权重能否减少缺失读取？' 15 $ink
    Rect $s 596 310 295 87 (RGB 'F2F5F7')
    Txt $s 609 320 275 27 '交付时机' 17 $navy $true
    Txt $s 609 353 270 37 '提前就绪能否减少输出等待？' 15 $ink
    Band $s '同时测量平均延迟、P95、真实读取字节和暂存，守住原模型输出。'

    $s=Page 'Importance' '容量缺口会成为逐 token 的等待' '一个常见的公开模型已经越过单卡容量。缺失代价跨解码层反复出现，并直接累加到请求尾部。' 'Mixtral-8×7B FP16 约 94 GB 参数  /  单卡 A100 PCIe 80 GB  /  DAC 原生专家文件' '94 GB 与 80 GB 是十进制的模型和设备标称容量，336 MiB 是本实验的精确单专家文件大小。还须给 KV cache 与运行时留空间。'
    Highlight $s 57 205 '≈94 GB' 'Mixtral FP16 权重'
    Highlight $s 351 205 '80 GB' '单张 A100 标称显存'
    Highlight $s 645 205 '336 MiB' '一次整专家缺失的载荷'
    Segment $s 57 360 902 360 $line
    Txt $s 58 372 846 43 '如果频繁回到慢层，即使每层只缺一名专家，代价也会沿模型深度累积。' 17 $ink
    Band $s '留给 KV cache、权重暂存和在途数据的空间也要纳入容量预算。'

    $s=Page 'Related Work' '请求、计算与驻留' '这三条路径作为实现来源和机制对照，各自在已核对的原生环境下复现。' 'Hwang et al. · ISCA 2024   /   Chen et al. · SOSP 2025   /   DAC 2027 工作仓' 'Pre-Gated 的提早时间来自模型结构。KTransformers 在主存上用 CPU 计算专家。MECC 处理跨层缓存替换。在统一模型和权重时才做数值消融。'
    $related=@(
        @('Pre-Gated MoE','提早发出请求','改写门控依赖，提前拿到专家 ID，再异步搬运。'),
        @('KTransformers','选择在哪儿计算','CPU 专家核与 GPU 主干协作，用主存带宽换显存。'),
        @('MECC · DAC 2027','决定整专家驻留','在 HBM、CPU 和存储之间安排放置、替换及预取。')
    )
    for($i=0;$i -lt $related.Count;$i++){
        $y=176+74*$i; $row=$related[$i]
        Rect $s 54 $y 852 64 $(if($i%2 -eq 0){$soft}else{$white})
        Txt $s 70 ($y+17) 241 31 $row[0] 19 $ink $true
        Txt $s 320 ($y+18) 174 30 $row[1] 16 $blue $true
        Txt $s 497 ($y+17) 394 39 $row[2] 15 $muted
    }
    Band $s '相同 checkpoint 的机制消融，单独报告。'

    $s=Page 'Open Problems' '整专家交付受哪些约束？' '提前路由、异构执行和多级缓存各自有效。我们关心它们在同一条慢路径上还剩多少权重等待。' '原生 baseline 复现记录  /  SSD-LLaMA §4 已有对齐直读与 pinned 暂存' '右边是待测缺口。小 Switch 放得进 GPU。KTransformers 的主存热路径和当前强制物理读实验需分别看。'
    Heading $s 57 183 395 '已有结果的适用条件'
    Heading $s 518 183 382 '同预算下仍待回答'
    Segment $s 475 180 475 411 $line
    Txt $s 58 225 392 54 '提前给出 ID 后，所选权重仍要通过有限带宽。' 17 $ink
    Txt $s 58 294 392 54 'CPU 专家核的收益依赖主存命中和硬件能力。' 17 $ink
    Txt $s 58 362 392 54 '整专家替换只能保留或淘汰整份权重。' 17 $ink
    Txt $s 519 225 378 54 '提前开算会拉低完整输出延迟吗？' 17 $blue $true
    Txt $s 519 294 378 54 '少一份暂存能换来多少可用容量？' 17 $blue $true
    Txt $s 519 362 378 54 '强整专家对照下，分片还能少读多少？' 17 $blue $true
    Band $s '直读属于实现调优。研究主张需要同交付路径上的等预算增益。'

    $s=Page 'Motivation' '83 ms 就能开算，输出仍等到 325 ms' '真实 Mixtral 专家。整读与四分片各读取 336 MiB，使用同一 A100 和对齐 pinned 直读。' 'expert_delivery_summary.json  /  三名专家两轮  /  条长按实测时间' '深色代表计算开始之前，浅色代表后续直到结果完成。四分片把 GPU 权重暂存从 336 MiB 降到 168 MiB。'
    $scale=1.67
    foreach($i in 0..1){
        $first=if($i -eq 0){$data.mixtral.first_whole}else{$data.mixtral.first_pipeline}
        $done=if($i -eq 0){$data.mixtral.whole}else{$data.mixtral.pipeline}
        $label=if($i -eq 0){'整专家'}else{'四分片'}; $y=222+$i*78
        Txt $s 58 ($y+6) 120 27 $label 17 $ink $true
        Rect $s 190 $y ($done*$scale) 31 $line
        Rect $s 190 $y ($first*$scale) 31 $blue
        Txt $s (201+$done*$scale) ($y+1) 136 28 ('完成 {0:F0} ms' -f $done) 16 $ink $true
        Txt $s ([Math]::Max(191,190+$first*$scale-51)) ($y+35) 177 23 ('首算 {0:F0} ms' -f $first) 13 $muted
    }
    Band $s '首算等待降到约四分之一，完整输出只快约 1.5%。少读是另一条待证路径。'

    $s=Page 'Insight' '把请求的就绪与激活的依赖分开' '两阶段 FFN 的路由器读取同一层输入 x。两组所选块都能在阶段一开算前确定。' '固定 x 下两个路由器精确地给出 ID   /   激活顺序由模型结构决定' '上排是权重请求，下排是激活计算。两个请求可提前发。阶段二仍等阶段一与通道交换。覆盖上界受第一阶段计算时间与在途字节约束。'
    Txt $s 58 205 125 26 '权重路径' 15 $blue $true
    Txt $s 58 318 125 26 '激活路径' 15 $ink $true
    Node $s 185 193 124 72 '输入 x' ''
    Node $s 367 193 188 72 '阶段一选块' '路由器一读取 x' $true
    Node $s 650 193 197 72 '阶段二选块' '路由器二读取 x' $true
    Segment $s 309 231 359 231 $blue 2 $true
    Segment $s 309 209 328 170 $blue 1.7
    Segment $s 328 170 749 170 $blue 1.7
    Segment $s 749 170 749 187 $blue 1.7 $true
    Node $s 185 308 150 74 '共享投影' ''
    Node $s 367 308 188 74 '第一阶段乘法' ''
    Node $s 575 308 71 74 '交换' ''
    Node $s 670 308 177 74 '第二阶段乘法' ''
    Segment $s 336 345 359 345 $muted 2 $true
    Segment $s 555 345 571 345 $muted 2 $true
    Segment $s 646 345 666 345 $muted 2 $true
    Segment $s 463 266 463 301 $blue 2 $true
    Segment $s 751 266 751 301 $blue 2 $true
    Band $s '同时知道两个请求后，还要测量前一阶段能覆盖多少交付等待。'

    $s=Page '机制设计' '精确路由不变，按需交付可计算的权重' '在真实 Mixtral 上用 SwiGLU 的中间通道做分片。同一专家的各片输出求和，保留原路由和权重。' 'FP16 权重，分片和在 FP32 累加  /  数值按参考容差检查' '蓝块代表驻留，灰块代表要读。实际整专家策略会把另一个专家完整留下。图中一行只展示一个要用的专家。策略之间比较全局驻留字节与同一暂存上限。'
    Heading $s 57 191 360 '按整专家放置'
    Heading $s 503 191 360 '允许部分常驻'
    TileRow $s 58 238 0 '这一专家缺失，读取四片'
    TileRow $s 504 238 2 '两片已驻留，读取其余两片'
    TileRow $s 58 326 4 '容量用来完整保留其他专家'
    TileRow $s 504 326 2 '同样的容量分配给更多专家'
    Band $s '同计算、同字节预算，改变的是把哪些字节留在快层。'

    if($data.physical16){
        $s=Page '证据  /  实际 I/O' '尾部更低，平均耗时更高' '真实 Mixtral 16 层专家路径回放。两种运行顺序，各测同一组 64 个留出 token。' 'physical_tile_residency_16.json  /  10.5 GiB 常驻 + 168 MiB GPU 暂存  /  输出逐元素一致' '三组走同样交付器和片上计算，原始记录中每组内核读量可核算。这里展示跨层专家路径回放的时间。完整端到端测试另有一页。'
        Heading $s 57 192 390 '平均完成时间（秒）'
        Heading $s 499 192 395 'P95 完成时间（秒）'
        for($i=0;$i -lt $data.physical16.Count;$i++){
            $r=$data.physical16[$i]; $c=if($r.whole){$line}else{$blue}; $y=239+$i*48
            Bar $s 58 $y $r.label $r.mean 20 ('{0:F2}' -f $r.mean) $c
            Bar $s 500 $y $r.label $r.p95 20 ('{0:F2}' -f $r.p95) $c
        }
        Band $s '联合分片 P95 低约 5.6%，平均慢约 2.9%。均匀分片继续降尾部，代价更大。'
    }

    $s=Page '证据  /  更强的对照' '允许跨层调预算，分片增益缩小' 'FineWeb 48 段真实增量路由，24 段校准、24 段留出。整专家和分片使用同一全局字节上限。' 'fineweb_global_residency.json 与 fineweb_placement_bounds.json  /  16 层、1536 个留出 token' '拟合优化最差 5% 的平均缺片。经 MIP 求解器对四种数据切分求近优解，分片 P95 差分别为 −3、+1、+1、−2，支持谨慎解释。'
    $rows=@($data.global_residency | Select-Object -First 3)
    Heading $s 58 189 450 '每 token 的 P95 缺片数'
    for($i=0;$i -lt $rows.Count;$i++){
        $r=$rows[$i]; Bar $s 58 (237+$i*48) $r.label $r.p95 2.55 ([string]$r.p95) $(if($r.whole){$line}else{$blue})
    }
    Rect $s 562 190 340 207 $soft
    Txt $s 580 205 305 48 '四种拆分，P95 差值' 20 $ink $true
    Txt $s 580 263 301 53 '−3  /  +1  /  +1  /  −2' 26 $blue $true
    Txt $s 580 327 305 54 '分片减整专家。尾部改善方向随留出样本改变。' 15 $muted
    Band $s '跨层整专家解释大部分 P95 降幅，分片还必须证明真实的尾部收益。'

    if($data.e2e){
        $s=Page '证据  /  DAC 实现调优' '改掉冷缺失的中间拷贝，端到端更快' '完整 Mixtral 32 层、同一 DAC 缓存策略、同一 FP16 权重。8-token 提示，随后做 4 步增量解码。' 'mixtral_native_vs_direct_e2e.json  /  单请求先导  /  TTFT 排除模型装载' '保留原生缓存但此版本未接上原生 prefill Future。强制经过磁盘的冷读实验。五个 token 和逐次 logits 的哈希一致。'
        Heading $s 57 193 381 '首 token 时间（秒）'
        Heading $s 503 193 400 '增量解码中位数（秒）'
        for($i=0;$i -lt $data.e2e.Count;$i++){
            $r=$data.e2e[$i]; $c=if($r.whole){$line}else{$blue}; $y=241+$i*56
            $label=if($r.whole){'DAC 原生'}else{'对齐直读'}
            Bar $s 58 $y $label $r.ttft .91 ('{0:F1}' -f $r.ttft) $c
            Bar $s 504 $y $label $r.decode_p50 4.9 ('{0:F1}' -f $r.decode_p50) $c
        }
        Txt $s 59 365 836 30 '生成 token、逐步 logits 指纹、逐层缓存访问统计均相同。' 16 $ink
        Band $s '这个结果支持部署调优，投稿主张还需独立于直接读优化。'
    }

    if($data.partial_pages){
        $s=Page '证据  /  主机缓存' '半热文件适合混合交付' '以 8 MiB 为窗检查页驻留，热窗走缓冲读，冷窗走直接读。三条路径写入同一对齐 pinned 缓冲。' 'dac_partial_page_cache.json  /  单专家、前缀热页、每点 4 次  /  输出逐元素一致' '每个点在私有文件副本上单独重建热页状态。50% 条纹热页的适应性结果为 303 ms。全热和全冷用固定模式省去缓存探测。'
        $series=@(@('direct','固定直读',$muted),@('buffered','固定缓冲',$amberText),@('adaptive','按窗口选择',$blue))
        for($tick=100;$tick -le 700;$tick+=200){
            $y=398-$tick*.28
            Segment $s 99 $y 587 $y $line
            Txt $s 54 ($y-8) 38 22 ([string]$tick) 12 $muted $false 3
        }
        Txt $s 55 179 160 22 '交付完成（ms）' 13 $ink $true
        for($i=0;$i -lt $series.Count;$i++){
            $spec=$series[$i]; $key=$spec[0]; $last=$null
            foreach($point in $data.partial_pages.$key){
                $current=@((101+480*$point.fraction),(398-.28*$point.ms))
                if($null -ne $last){Segment $s $last[0] $last[1] $current[0] $current[1] $spec[2] 2.4}
                Rect $s ($current[0]-2.6) ($current[1]-2.6) 5.2 5.2 $spec[2]
                $last=$current
            }
            $y=227+35*$i
            Segment $s 632 $y 656 $y $spec[2] 3
            Txt $s 667 ($y-11) 210 27 $spec[1] 15 $ink
        }
        foreach($percent in @(0,25,50,75,100)){
            Txt $s (79+$percent*4.8) 393 45 25 "$percent%" 12 $muted $false 2
        }
        Txt $s 633 334 260 63 '在 50% 前缀热页的文件上，混合读为 257 ms。' 16 $ink $true
        Band $s '缓存检查也有开销。全冷与全热的文件适合固定交付路径。'
    }

    $s=Page '证据  /  模型质量' '交换帮助了质量，执行成本单独核算' '对三组配对种子保持训练预算和初始化，唯一差异是跨组交换或恒等索引。' 'REPORT_SWAP_FOLLOWUP.md  /  50M tokens  /  恒等组 NLL − 交换组 NLL' '三个方向一致，但量值差距大。单阶段 50M 旧结果参数不相等，100M 增加同参数的单阶段对照。小模型结论不外推到 Mixtral。'
    Heading $s 57 191 445 '三个配对种子的 NLL 改善'
    $gain=@(.0258,.0128,.0056); $seeds=@('20261123','20261124','20261125')
    for($i=0;$i -lt 3;$i++){Bar $s 58 (240+$i*47) $seeds[$i] $gain[$i] 8950 ('{0:F4}' -f $gain[$i]) $blue}
    Rect $s 535 194 366 196 $soft
    Txt $s 555 209 319 49 '+0.0147 NLL' 29 $blue $true
    Txt $s 556 258 314 36 '50M tokens 三组平均改善。' 16 $ink
    if($data.matched_training){
        Txt $s 555 305 320 45 ('{0:+0.0000;-0.0000;0} NLL' -f $data.matched_training.swap_gain) 27 $blue $true
        Txt $s 556 350 319 32 '100M tokens 的单种子配对改善。' 15 $ink
    } else {
        Txt $s 556 305 310 58 '双阶段多一次选块和乘法，原始解码仍比单阶段慢。' 16 $ink
    }
    Band $s '质量对照支持保留交换。融合路径通过整模型数值门槛后才纳入性能表。'

    $s=Page '研究判断' '让更强的对照决定下一步' '目前证据支持优化快慢层之间的交付，是否值得为分片与同时发请求改变模型，仍取决于两条验收线。' '所有原始结果与复现脚本见 micro/reports/2026-11-28' '结束时说清三件事。能复现的：整专家冷读调优。适用范围：限预算的真实读取回放。待证：跨分布的尾部收益与候选组合的质量/速度共同改善。'
    Rect $s 55 190 847 84 $soft
    Heading $s 72 208 189 '系统验收'
    Txt $s 263 207 617 52 '统一读取后端与缓存预算。观察 P95、最差 5% 均值、平均读量及输出一致性。' 17 $ink
    Rect $s 55 292 847 84 $white
    Heading $s 72 310 189 '模型验收'
    Txt $s 263 309 617 52 '补上同参数单阶段和更长训练。核对 NLL、路由变化和增量解码延迟。' 17 $ink
    Band $s '现阶段可展示机制与反例，投稿主张以通过上述验收为准。'

    $s=Page '参考与复现' '从论文到原始数据' '论文提供机制定义，工作仓保留复现实验和每次运行的证据。' 'micro  /  research/micro-20261128  /  2026.11.28' '可以按这张附录找原论文、baseline 与当日数据。'
    Txt $s 57 181 848 52 'Pre-Gated MoE · ISCA 2024  /  arXiv:2308.12066' 20 $ink $true
    Txt $s 57 235 848 52 'KTransformers · SOSP 2025  /  清华大学 MADSys 论文页' 20 $ink $true
    Txt $s 57 289 848 52 'SSD-LLaMA · 专家直读与暂存对照  /  arXiv:2609.18110' 20 $ink $true
    Txt $s 57 343 848 52 'DAC 接入说明与实验记录  /  DAC27_TO_MICRO.md · RESEARCH_LOG.md' 20 $ink $true

    for($i=$script:original;$i -ge 1;$i--){$deck.Slides.Item($i).Delete()}
    $deck.Save()
} finally {$deck.Close()}
Move-Item -LiteralPath $temp -Destination $outputPath -Force
Write-Output $outputPath
