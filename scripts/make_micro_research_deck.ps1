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
$paper=RGB 'F4F7F9'; $amberPale=RGB 'F6E8D5'; $gray=RGB 'E3E8EC'; $midBlue=RGB '8DAFD0'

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
function Bar($s,$x,$y,$label,$value,$scale,$display,$color) {
    Txt $s $x ($y-1) 114 24 $label 14 $muted
    $w=$value*$scale
    if($w -gt 0){Rect $s ($x+116) $y $w 20 $color}
    Txt $s ($x+125+$w) ($y-2) 82 25 $display 15 $ink $true
}
function PairedBars($s,$rows,$leftTitle,$rightTitle,$leftField,$rightField,$format) {
    PanelHeading $s 60 160 387 $leftTitle
    PanelHeading $s 505 160 393 $rightTitle
    $ls=207/($rows.$leftField | Measure-Object -Maximum).Maximum
    $rs=207/($rows.$rightField | Measure-Object -Maximum).Maximum
    for($i=0;$i -lt $rows.Count;$i++){
        $r=$rows[$i]; $c=if($r.whole){$line}else{$blue}; $y=215+$i*51
        Bar $s 61 $y $r.label $r.$leftField $ls ($format -f $r.$leftField) $c
        Bar $s 506 $y $r.label $r.$rightField $rs ($format -f $r.$rightField) $c
    }
}
function Chip($s,$x,$y,$w,$h,$name,$fill=$soft,$color=$navy,[int]$size=14) {
    Rect $s $x $y $w $h $fill
    Txt $s ($x+2) ($y+[Math]::Max(1,($h-$size-3)/2)) ($w-4) ($size+8) $name $size $color $true 2
}
function TileRow($s,$x,$y,[int]$kept,$prefix='T',[int]$w=42) {
    for($i=0;$i -lt 4;$i++){
        $held=$i -lt $kept
        Chip $s ($x+($i*($w+4))) $y $w 26 ($prefix+($i+1)) $(if($held){$blue}else{$amberPale}) $(if($held){$white}else{$amberText}) 13
    }
}
function PanelHeading($s,$x,$y,$w,$name) {
    Heading $s $x $y $w $name
    Segment $s $x ($y+30) ($x+$w) ($y+30) $line
}
function Matrix($s,$x,$y,$w,$h,$name,[bool]$column,[int]$highlight) {
    Txt $s $x ($y-24) $w 23 $name 14 $navy $true 2
    for($i=0;$i -lt 4;$i++){
        $fill=if($i -eq $highlight){$blue}else{$soft}
        $dx=if($column){$i*$w/4}else{0}; $dy=if($column){0}else{$i*$h/4}
        $sw=if($column){$w/4-2}else{$w}; $sh=if($column){$h}else{$h/4-2}
        Rect $s ($x+$dx) ($y+$dy) $sw $sh $fill
    }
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
    Heading $s 75 165 480 '同一 token 选择 E3 和 E7'
    Segment $s 75 196 558 196 $line
    Txt $s 80 213 126 24 '本层选中专家' 15 $navy $true
    for($i=0;$i -lt 8;$i++){
        $x=205+43*$i; $hit=$i -in @(2,6)
        Rect $s $x 207 34 28 $(if($hit){$blue}else{$soft})
        Txt $s $x 212 34 21 ('E'+($i+1)) 14 $(if($hit){$white}else{$navy}) $true 2
    }
    $tiers=@(@('GPU 显存',@('E3','E5'),'E3 已到位'),@('CPU 主存',@('E2','E6'),'E7 未驻留'),@('存储',@('E1','E4','E7','E8'),'读取 E7'))
    for($i=0;$i -lt 3;$i++){
        $y=253+55*$i; $row=$tiers[$i]
        Rect $s 76 $y 480 42 $white
        Rect $s 76 $y 5 42 $(if($i -eq 2){$blue}else{$line})
        Txt $s 88 ($y+10) 112 26 $row[0] 16 $navy $true
        for($j=0;$j -lt $row[1].Count;$j++){
            $e=$row[1][$j]; $fill=if($e -eq 'E3'){$blue}elseif($e -eq 'E7'){$amberPale}else{$gray}
            Chip $s (200+43*$j) ($y+8) 38 25 $e $fill $(if($e -eq 'E3'){$white}else{$navy})
        }
        Txt $s 398 ($y+11) 145 25 $row[2] 15 $navy $true
    }
    PanelHeading $s 595 165 297 '两条分支何时就绪？'
    Chip $s 602 215 53 31 'E3' $blue $white
    Segment $s 658 231 699 231 $blue 1.7 $true
    Chip $s 705 215 157 31 '显存中直接计算' $soft $navy
    Chip $s 602 281 53 31 'E7' $amberPale $amberText
    Segment $s 658 297 688 297 $amberText 1.7 $true
    Chip $s 694 281 95 31 '读盘＋搬运' $amberPale $amberText
    Segment $s 792 297 807 297 $blue 1.7 $true
    Chip $s 813 281 49 31 '计算'
    Segment $s 780 248 780 266 $line
    Segment $s 780 266 876 266 $line
    Segment $s 876 266 876 347 $muted 1.4 $true
    Segment $s 836 314 836 346 $muted 1.5 $true
    Chip $s 706 351 176 39 '按门控权重加和' $soft $navy 16
    Txt $s 598 406 297 32 'E7 的交付决定两路何时会合。' 15 $navy $true 2
    Band $s '同时测量平均延迟、P95、真实读取字节和暂存，守住原模型输出。'

    $s=Page 'Importance' '容量缺口会成为逐 token 的等待' '一个常见的公开模型已经越过单卡容量。缺失代价跨解码层反复出现，并直接累加到请求尾部。' 'Mixtral-8×7B FP16 约 94 GB 参数  /  单卡 A100 PCIe 80 GB  /  DAC 原生专家文件' '94 GB 与 80 GB 是十进制的模型和设备标称容量，336 MiB 是本实验的精确单专家文件大小。还须给 KV cache 与运行时留空间。'
    PanelHeading $s 62 149 393 '权重规模与显存容量'
    Txt $s 63 198 390 25 'Mixtral FP16 权重 约 94 GB' 16 $navy $true
    Rect $s 63 228 382 29 $soft
    Rect $s 388 228 57 29 $amberPale
    Txt $s 63 282 390 25 'A100 标称显存 80 GB' 16 $navy $true
    Rect $s 63 311 325 29 $blue
    Segment $s 388 215 388 350 $muted
    Txt $s 64 370 379 48 'KV cache 与暂存也占显存。' 15 $ink
    PanelHeading $s 487 149 411 '一次缺失与跨层累积'
    foreach($i in 0..2){
        Chip $s (495+129*$i) 204 120 36 (@('W_gate','W_up','W_down')[$i]) $(if($i -eq 2){$midBlue}else{$soft}) $navy
        Txt $s (495+129*$i) 246 120 24 '112 MiB' 14 $muted $false 2
    }
    Segment $s 496 272 872 272 $line
    Txt $s 497 281 377 26 '一个 E7 专家合计 336 MiB' 16 $navy $true 2
    foreach($i in 0..2){
        $x=493+$i*136
        Txt $s $x 329 118 22 (@('第 ℓ 层','第 ℓ+1 层','第 ℓ+2 层')[$i]) 14 $navy $true 2
        Chip $s $x 355 80 30 '权重等待' $amberPale $amberText 13
        Chip $s ($x+83) 355 30 30 '算' $blue $white 13
        if($i -lt 2){Segment $s ($x+115) 370 ($x+131) 370 $blue 1.4 $true}
    }
    Band $s '留给 KV cache、权重暂存和在途数据的空间也要纳入容量预算。'

    $s=Page 'Related Work' '请求、计算与驻留' '这三条路径作为实现来源和机制对照，各自在已核对的原生环境下复现。' 'Hwang et al. · ISCA 2024   /   Chen et al. · SOSP 2025   /   DAC 2027 工作仓' 'Pre-Gated 的提早时间来自模型结构。KTransformers 在主存上用 CPU 计算专家。MECC 处理跨层缓存替换。在统一模型和权重时才做数值消融。'
    PanelHeading $s 60 140 262 'Pre-Gated MoE'
    PanelHeading $s 349 140 262 'KTransformers'
    PanelHeading $s 638 140 262 'MECC · DAC 2027'
    Segment $s 335 172 335 419 $line
    Segment $s 624 172 624 419 $line

    Chip $s 66 192 110 29 '当前块输入'
    Segment $s 119 222 119 248 $blue 1.5 $true
    Segment $s 177 207 199 207 $blue 1.5 $true
    Chip $s 205 192 111 29 '下一块门控'
    Chip $s 66 253 110 34 '当前块计算' $blue $white
    Segment $s 260 222 260 248 $amberText 1.5 $true
    Chip $s 205 253 111 34 '搬下一块 E7' $amberPale $amberText
    Segment $s 121 288 121 307 $blue 1.5
    Segment $s 121 307 260 307 $blue 1.5
    Segment $s 260 288 260 325 $blue 1.5 $true
    Chip $s 105 330 176 33 '下一块用 E7 计算'
    Txt $s 61 385 258 27 '路由提前，权重搬运重叠' 14 $navy $true 2

    Chip $s 410 192 141 29 '路由选出 E3、E7'
    Segment $s 480 223 480 236 $blue 1.4
    Segment $s 413 236 547 236 $blue 1.4
    Segment $s 413 236 413 256 $blue 1.4 $true
    Segment $s 547 236 547 256 $blue 1.4 $true
    Chip $s 352 260 122 34 'GPU 算 E3' $blue $white
    Chip $s 486 260 122 34 'CPU 算 E7' $amberPale $amberText
    Segment $s 413 295 413 316 $blue 1.4
    Segment $s 547 295 547 316 $amberText 1.4
    Segment $s 413 316 547 316 $blue 1.4
    Segment $s 480 316 480 330 $blue 1.4 $true
    Chip $s 410 334 141 29 '在 GPU 合并结果'
    Txt $s 350 385 260 27 '专家计算可留在主存侧' 14 $navy $true 2

    Chip $s 640 196 78 28 '显存' $blue $white
    Chip $s 640 250 78 28 '主存'
    Chip $s 640 304 78 28 '存储' $amberPale $amberText
    Chip $s 748 304 64 28 'E7' $amberPale $amberText
    Chip $s 748 250 64 28 'E7'
    Chip $s 748 196 64 28 'E7' $blue $white
    Segment $s 780 302 780 280 $amberText 1.5 $true
    Segment $s 780 248 780 226 $blue 1.5 $true
    Txt $s 820 213 75 33 '提升' 13 $muted
    Txt $s 820 268 75 33 '冷读' 13 $muted
    Txt $s 639 385 260 27 '缓存放置和替换决定缺失' 14 $navy $true 2
    Band $s '三个 baseline 分别定位提前知道、在哪计算，以及如何保留权重。'

    $s=Page 'Open Problems' '整专家对照也受消费顺序影响' '一个 token 同时选中 E7 和 E3。显存只有两个槽，左槽是 LRU。以下是单层缓存示例。' '两槽 LRU 机制示意  /  相同选中专家与驻留预算  /  动态回放见 dynamic_residency.json' '这张只画显存缓存。所谓补载可能来自主存或存储。完整 DAC 缓存还包含 CPU 层。在线离线强化对照比较同轨迹的 HBM/专家命中先消费。'
    PanelHeading $s 62 143 398 '按 E7 → E3 串行处理'
    PanelHeading $s 500 143 398 '先消费已经命中的 E3'
    foreach($panel in 0..1){
        $x=if($panel -eq 0){62}else{500}
        $states=if($panel -eq 0){@(@('E3','E5'),@('E5','E7'),@('E7','E3'))}else{@(@('E3','E5'),@('E5','E3'),@('E3','E7'))}
        $steps=if($panel -eq 0){@('起始显存','补载 E7','再补载 E3')}else{@('起始显存','直接算 E3','补载 E7')}
        $events=if($panel -eq 0){@('E3 将先被逐出','逐出 E3','E3 成了新缺失')}else{@('E3 仍在显存','E3 变为最近使用','逐出 E5')}
        for($j=0;$j -lt 3;$j++){
            $y=192+$j*69
            Rect $s $x $y 398 44 $paper
            Txt $s ($x+9) ($y+13) 93 22 $steps[$j] 14 $navy $true
            foreach($k in 0..1){
                $id=$states[$j][$k]; $fill=if($id -eq 'E3'){$blue}elseif($id -eq 'E7'){$amberPale}else{$gray}
                Chip $s ($x+105+$k*51) ($y+8) 47 28 $id $fill $(if($id -eq 'E3'){$white}else{$navy})
            }
            Txt $s ($x+213) ($y+13) 177 22 $events[$j] 14 $muted
            if($j -lt 2){Segment $s ($x+153) ($y+45) ($x+153) ($y+64) $line 1.5 $true}
        }
        Chip $s ($x+91) 407 216 31 $(if($panel -eq 0){'补载 2 个专家'}else{'补载 1 个专家'}) $(if($panel -eq 0){$amberPale}else{$soft}) $navy 16
    }
    Band $s '比较分片之前，整专家对照也要先消除同一 token 内的无效逐出。'

    $s=Page 'Motivation' '83 ms 就能开算，输出仍等到 325 ms' '真实 Mixtral 专家。整读与四分片各读取 336 MiB，使用同一 A100 和对齐 pinned 直读。' 'expert_delivery_summary.json  /  三名专家两轮  /  条长按实测时间' '深色代表计算开始之前，浅色代表后续直到结果完成。四分片把 GPU 权重暂存从 336 MiB 降到 168 MiB。'
    $scale=1.78
    PanelHeading $s 60 135 836 '同一时间轴上的首算与完成'
    foreach($i in 0..1){
        $first=if($i -eq 0){$data.mixtral.first_whole}else{$data.mixtral.first_pipeline}
        $done=if($i -eq 0){$data.mixtral.whole}else{$data.mixtral.pipeline}
        $label=if($i -eq 0){'整专家'}else{'四分片'}; $y=181+$i*63
        Txt $s 58 ($y+6) 120 27 $label 17 $ink $true
        Rect $s 190 $y ($done*$scale) 23 $gray
        Rect $s 190 $y ($first*$scale) 23 $midBlue
        Segment $s (190+$first*$scale) ($y-4) (190+$first*$scale) ($y+27) $blue 1.7
        Txt $s (197+$done*$scale) ($y+1) 139 26 ('完成 {0:F0} ms' -f $done) 15 $ink $true
        Txt $s ([Math]::Min(715,190+$first*$scale-35)) ($y+29) 156 22 ('首算 {0:F0} ms' -f $first) 13 $muted
    }
    PanelHeading $s 60 327 835 'GPU 权重暂存'
    Txt $s 65 367 120 22 '整专家' 15 $navy $true
    foreach($i in 0..3){Chip $s (190+71*$i) 363 66 27 ('T'+($i+1)) $soft $navy 13}
    Txt $s 480 367 100 25 '336 MiB' 15 $navy $true
    Txt $s 65 410 120 24 '四分片' 15 $navy $true
    Chip $s 190 406 66 27 '槽 A' $blue $white 13
    Chip $s 261 406 66 27 '槽 B' $blue $white 13
    Txt $s 337 410 95 24 '168 MiB' 15 $navy $true
    Txt $s 586 365 306 66 '两槽轮换，四片都要到齐，才能合出最终结果。' 16 $navy $true
    Band $s '首算等待降到约四分之一，完整输出只快约 1.5%。少读是另一条待证路径。'

    $s=Page 'Insight' '两个请求同时知道，激活仍逐阶段流动' '两阶段 FFN 的两个路由器读取同一个 x。下方放大两个分组，展示跨组交换如何重组第二阶段的输入。' '条件块原型示意  /  实际为 8 组，每组 48 通道  /  model.py' '上方的两个阶段都从 x 计算候选 ID，不依赖 a 或 b。实际交换把组 g 的第 j 个子块放入第二阶段第 j 组。图中 2×2 是缩小后的同一置换。'
    Txt $s 66 149 130 25 '权重请求' 15 $navy $true
    Chip $s 178 143 84 30 '输入 x'
    Segment $s 263 158 299 158 $blue 1.5 $true
    Chip $s 305 143 133 30 '路由器一选块' $blue $white
    Segment $s 222 141 222 119 $blue 1.4
    Segment $s 222 119 671 119 $blue 1.4
    Segment $s 671 119 671 139 $blue 1.4 $true
    Chip $s 605 143 133 30 '路由器二选块' $blue $white
    Segment $s 371 175 371 204 $blue 1.4 $true
    Segment $s 671 175 671 204 $blue 1.4 $true
    Chip $s 275 209 193 29 '阶段一块已选定'
    Chip $s 575 209 193 29 '阶段二块已选定'
    Segment $s 371 239 371 244 $blue
    Segment $s 61 244 371 244 $blue
    Segment $s 61 244 61 403 $blue
    Segment $s 61 315 73 315 $blue 1.2 $true
    Segment $s 61 403 73 403 $blue 1.2 $true
    Segment $s 770 223 907 223 $blue
    Segment $s 907 223 907 403 $blue
    Segment $s 907 315 895 315 $blue 1.2 $true
    Segment $s 907 403 895 403 $blue 1.2 $true
    Txt $s 62 252 232 28 '阶段一输出' 16 $navy $true
    Txt $s 750 252 143 28 '阶段二输入' 16 $navy $true 2
    Txt $s 410 250 145 25 '固定通道置换' 15 $navy $true 2
    $rY=@(284,319,371,406)
    $left=@('a₀','a₁','b₀','b₁'); $right=@('a₀','b₀','a₁','b₁'); $dest=@(0,2,1,3)
    foreach($i in 0..3){
        $yc=$rY[$i]+13; $yd=$rY[$dest[$i]]+13; $c=if($i -lt 2){$blue}else{$amberText}
        Segment $s 394 $yc 564 $yd $c 1.6 $true
        Chip $s 326 $rY[$i] 60 26 $left[$i] $(if($i -lt 2){$soft}else{$amberPale}) $c 16
        Chip $s 575 $rY[$i] 60 26 $right[$i] $(if($i%2 -eq 0){$soft}else{$amberPale}) $(if($i%2 -eq 0){$blue}else{$amberText}) 16
    }
    Chip $s 71 197 139 29 '共享输入投影'
    Segment $s 219 175 219 211 $muted 1.4
    Segment $s 219 211 213 211 $muted 1.4 $true
    Segment $s 139 227 139 248 $muted 1.4 $true
    Chip $s 76 298 145 35 '第 1 组块乘' $soft $navy
    Chip $s 76 385 145 35 '第 2 组块乘' $amberPale $amberText
    foreach($i in 0..1){
        $base=if($i -eq 0){284}else{371}; $center=$base+31
        Segment $s 222 $center 316 $center $line 1.5 $true
        Segment $s 638 $center 741 $center $line 1.5 $true
        Chip $s 748 ($base+14) 144 35 ('第 '+($i+1)+' 组块乘') $soft $navy
    }
    Band $s '两个阶段都可提前取权重。阶段二执行前，还要等交换后的激活。'

    $s=Page 'Design I' '沿中间通道切开专家，再按片打包' '以 Mixtral 的一个专家 E7 为例。将 14,336 个中间通道分成四组，T3 同时取三个矩阵中对应的部分。' 'Mixtral FP16  /  d = 4096，m = 14336  /  scripts/probe_expert_delivery.py' 'W_gate 与 W_up 沿行切，W_down 沿列切。每片含 3,584 个中间通道，约 84 MiB，大小是精确的二进制 MiB。逐片下投影直接输出隐藏维度 d，FP32 累加，同精度的整专家按容差比较。'
    PanelHeading $s 61 140 427 '(a) 切同一组中间通道'
    PanelHeading $s 515 140 385 '(b) 按计算单元组织文件'
    Matrix $s 80 208 105 123 'W_gate [m, d]' $false 2
    Matrix $s 216 208 105 123 'W_up [m, d]' $false 2
    Matrix $s 352 208 105 123 'W_down [d, m]' $true 2
    Txt $s 82 342 238 28 '各取 T3 对应的 3,584 行' 14 $navy $true 2
    Txt $s 347 342 115 29 '取对应列' 14 $navy $true 2
    foreach($i in 0..3){
        $active=$i -eq 2
        Chip $s (518+$i*94) 204 85 35 ('T'+($i+1)) $(if($active){$blue}else{$soft}) $(if($active){$white}else{$navy}) 16
    }
    Segment $s 705 240 550 270 $blue 1.3
    Segment $s 791 240 865 270 $blue 1.3
    foreach($i in 0..2){Chip $s (550+$i*107) 271 103 37 (@('gate₃','up₃','down₃')[$i]) $soft $navy 16}
    Txt $s 551 319 313 29 '三段相邻，一次 84 MiB 对齐读取' 15 $navy $true 2
    Chip $s 520 369 44 26 'x' $paper $navy 13
    Segment $s 565 382 585 382 $muted 1.3 $true
    Chip $s 590 369 100 26 'SiLU(g₃) × u₃' $soft $navy 13
    Segment $s 691 382 711 382 $muted 1.3 $true
    Chip $s 716 369 65 26 'down₃' $soft $navy 13
    Segment $s 782 382 802 382 $muted 1.3 $true
    Chip $s 807 369 86 26 '贡献 y₃' $blue $white 13
    Txt $s 530 409 359 26 '四个 d 维贡献在 FP32 中加和' 14 $navy $true 2
    Band $s '每片带齐自己的 gate、up 和 down 权重，读到后就能计算一项输出贡献。'

    $s=Page 'Design II' '同样四片容量，决定哪些片留在显存' '仅展开 E3 和 E7。每种放置总共驻留四片，其他被选专家在两组中保持一致。' '机制示意  /  1 片为 84 MiB  /  实测另见 16 层回放' '在两种策略中都以固定预算对比。左边是 E3 全常驻右边各留两片。一次选择 E3、另一次选择 E7，其余专家不变。读量被均摊不能保证平均更低。'
    PanelHeading $s 62 143 401 '(a) 完整保留 E3'
    PanelHeading $s 498 143 401 '(b) E3 和 E7 各保留两片'
    foreach($panel in 0..1){
        $x=if($panel -eq 0){62}else{498}
        $kept=if($panel -eq 0){@(4,0)}else{@(2,2)}
        for($i=0;$i -lt 2;$i++){
            $y=193+$i*60
            Txt $s ($x+4) ($y+5) 38 22 (@('E3','E7')[$i]) 15 $navy $true
            TileRow $s ($x+45) $y $kept[$i] 'T' 40
            Txt $s ($x+224) ($y+5) 172 26 ('选中时补读 {0} 片' -f (4-$kept[$i])) 16 $navy $true
        }
        Segment $s $x 310 ($x+400) 310 $line
        Txt $s ($x+5) 325 380 29 '逐次请求的读量' 15 $navy $true 2
        foreach($i in 0..1){
            $y=362+$i*36; $miss=4-$kept[$i]
            Txt $s ($x+30) $y 109 24 (@('选中 E3','选中 E7')[$i]) 14 $muted
            if($miss -gt 0){Rect $s ($x+140) ($y+2) (46*$miss) 16 $amberPale}
            Txt $s ($x+147+46*$miss) $y 52 24 ([string]$miss+' 片') 14 $amberText $true
        }
    }
    Chip $s 62 440 77 23 '已驻留' $blue $white 12
    Chip $s 147 440 77 23 '需读取' $amberPale $amberText 12
    Band $s '示例中最大缺失由四片降为两片，同时 E3 从全命中变为读两片。'

    $s=Page 'Design III' '双缓冲让读、搬、算逐片推进' '每片 84 MiB，主存 pinned 缓冲和 GPU 暂存各用两个槽。下图按事件先后排列，横距不代表耗时。' '事件依赖示意  /  O_DIRECT → pinned host → PCIe → GPU  /  scripts/probe_expert_delivery.py' '主机同步读到自己的槽。传输流等待该 GPU 槽上一片的计算完成，发起 H2D 后记录 ready。计算流等待 ready 后执行；主机槽到 ready 才能再次读入。四片末尾加和。'
    PanelHeading $s 64 138 830 'E7 的四片交付与槽位复用'
    $lanes=@(@('存储 → 主机',198),@('主机 → GPU',258),@('GPU 计算',318))
    foreach($lane in $lanes){
        Txt $s 64 ($lane[1]+6) 140 25 $lane[0] 15 $navy $true
        Segment $s 196 ($lane[1]+14) 882 ($lane[1]+14) $line
    }
    for($i=0;$i -lt 4;$i++){
        $base=200+143*$i; $n=$i+1; $slot=if($i%2 -eq 0){'A'}else{'B'}
        Chip $s $base 198 94 28 ("读 T$n · $slot") $amberPale $amberText 13
        Segment $s ($base+78) 229 ($base+104) 255 $muted 1.3 $true
        Chip $s ($base+80) 258 89 28 ("搬 T$n · $slot") $soft $navy 13
        Segment $s ($base+145) 289 ($base+169) 315 $blue 1.3 $true
        Chip $s ($base+150) 318 74 28 ("算 T$n") $blue $white 13
    }
    Chip $s 63 384 91 28 '槽 A 复用' $paper $navy 13
    Chip $s 164 381 108 34 'T1 搬完' $soft $navy 14
    Segment $s 274 398 302 398 $muted 1.4 $true
    Chip $s 310 381 209 34 '才可把 T3 读入主机槽 A' $amberPale $amberText 14
    Chip $s 164 425 108 32 'T1 算完' $soft $navy 14
    Segment $s 274 440 302 440 $muted 1.4 $true
    Chip $s 310 425 209 32 '才可把 T3 搬入 GPU 槽 A' $soft $navy 14
    Chip $s 644 393 254 41 '四个贡献到齐 → 完整输出' $paper $navy 16
    Band $s '主机槽等搬完再覆盖，GPU 槽等算完再覆盖。两个事件分别保护两份数据。'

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

    $s=Page '更强对照' '允许跨层调预算，分片增益缩小' 'FineWeb 48 段真实增量路由，24 段校准、24 段留出。整专家和分片使用同一全局字节上限。' 'fineweb_global_residency.json · fineweb_placement_bounds.json · dynamic_residency.json  /  16 层' '拟合优化最差 5% 的平均缺片。对四种静态切分求近优解，分片 P95 差分别为 −3、+1、+1、−2。在线混合对照允许分片和整专家，三次均选了整专家。'
    $rows=@($data.global_residency | Select-Object -First 3)
    Heading $s 58 189 450 '每 token 的 P95 缺片数'
    for($i=0;$i -lt $rows.Count;$i++){
        $r=$rows[$i]; Bar $s 58 (237+$i*48) $r.label $r.p95 2.55 ([string]$r.p95) $(if($r.whole){$line}else{$blue})
    }
    if($data.placement_bounds){
        Rect $s 562 181 339 255 $paper
        Txt $s 575 192 312 26 '四种拆分的 P95 差值' 16 $navy $true 2
        Txt $s 576 224 310 23 '分片 − 整专家，横线为 95% 区间' 13 $muted $false 2
        $zero=773; $dx=29
        Segment $s $zero 250 $zero 374 $muted 1
        for($i=0;$i -lt $data.placement_bounds.Count;$i++){
            $run=$data.placement_bounds[$i]; $y=257+30*$i
            Txt $s 574 ($y-6) 91 21 $run.label 12 $muted
            Segment $s ($zero+$dx*$run.p95.interval_95[0]) ($y+4) ($zero+$dx*$run.p95.interval_95[1]) ($y+4) $midBlue 1.8
            Rect $s ($zero+$dx*$run.p95.observed-3.5) ($y+.5) 7 7 $blue
        }
        foreach($i in @(-3,0,2)){Txt $s ($zero+$dx*$i-9) 375 18 21 ([string]$i) 12 $muted $false 2}
        Txt $s 573 405 316 20 '三个在线混合解也都选择整专家。' 13 $navy $true 2
    }
    Band $s '跨层整专家解释大部分 P95 降幅，分片还必须证明真实的尾部收益。'

    if($data.physical_global){
        $record=$data.physical_global
        $s=Page '强对照实测' '跨层预算下的分片收益检验' ('用 FineWeb 真激活回放 16 层，保持全局驻留和两槽暂存。每次 {0} token，已完成 {1} 个运行顺序。' -f $record.tokens,$record.runs) 'physical_global_residency.json  /  实读字节与缺片逐项核对  /  输出逐元素一致' '与前面的固定逐层容量不同，这里整专家与分片都能在层间调整驻留。每次运行顺序各自计算 P95，有双向时取平均。'
        PairedBars $s $record.rows '平均完成（秒）' 'P95 完成（秒）' 'mean' 'p95' '{0:F2}'
        $meanDiff=$record.rows[1].mean-$record.rows[0].mean; $tailDiff=$record.rows[1].p95-$record.rows[0].p95
        Txt $s 66 398 824 28 ('分片减整专家  平均 {0:+0.00;-0.00;0.00} 秒  /  P95 {1:+0.00;-0.00;0.00} 秒' -f $meanDiff,$tailDiff) 17 $navy $true 2
        Band $s '这是固定权重与等预算的物理回放，延迟差可与实际读盘量对照。'
    }

    if($data.dac_order){
        $s=Page 'DAC 调优' '批内先消费两级命中，避免同批重复搬运' '一批请求同时触发 E1、E2、E3、E5、E7。显存一槽、主存两槽。按初始位置把请求分成三组。' '两级 LRU 示例  /  相同状态下的逻辑最小读量  /  scripts/dac_cache_order.py' '批开始时，E3 在显存，E5 和 E7 在主存，E1 和 E2 不在两级。左侧先补 E1 和 E2 导致两次主存逐出。右侧先用 E3，再用 E5/E7，每次主存命中晋升都先释放主存槽，之后才读 E1/E2。每批达到当前初始状态的下界。'
        Txt $s 63 143 111 26 '批开始时' 15 $navy $true
        Chip $s 167 138 93 31 '显存 E3' $blue $white
        Chip $s 279 138 158 31 '主存 E5、E7' $soft $navy
        Chip $s 456 138 167 31 '两级缺失 E1、E2' $amberPale $amberText
        PanelHeading $s 61 189 400 '(a) 原生次序先补 E1、E2'
        PanelHeading $s 499 189 399 '(b) 显存 → 主存 → 落盘'
        Chip $s 67 241 111 30 '先装 E1、E2' $amberPale $amberText 14
        Segment $s 179 256 222 256 $amberText 1.4 $true
        Chip $s 227 241 218 30 '主存依次逐出 E5、E7' $amberPale $amberText 14
        Segment $s 336 272 336 290 $amberText 1.4 $true
        Chip $s 67 299 378 34 'E3 从主存补搬，E5 和 E7 重新读盘' $paper $navy 15
        Chip $s 516 241 90 30 '用 E3' $blue $white 14
        Segment $s 608 256 630 256 $blue 1.4 $true
        Chip $s 636 241 123 30 '搬 E5、E7' $soft $navy 14
        Segment $s 761 256 781 256 $blue 1.4 $true
        Chip $s 787 241 104 30 '读 E1、E2' $amberPale $amberText 14
        Segment $s 701 272 701 291 $blue 1.4 $true
        Chip $s 516 299 375 34 '主存命中先释放自己的槽，再接收显存降级' $paper $navy 14
        Chip $s 67 370 378 43 '读盘 4 次 · 向显存搬运 5 次' $amberPale $amberText 16
        Chip $s 516 370 375 43 '读盘 2 次 · 向显存搬运 4 次' $soft $navy 16
        Band $s '按批开始的状态计账，可以把必要搬运与顺序引起的重复搬运分开。'

        $s=Page '轨迹回放' '批大小决定先用命中的收益落在哪一层' 'FineWeb 留出请求按增量步交错组成 batch=4，16 层共 384 批，每层 1 个显存槽和 2 个主存槽。' 'dac_order_sweep.json  /  DAC 状态机回放  /  读量以 336 MiB 的完整专家计' '本页复现 DAC 两级 LRU 和其小批 CPU 预晋升行为。状态机在 3,750 个合成批次上与原生引擎的槽位、读取和搬运一致。逻辑回放没有读取耗时，真实 A100 实验独立报告。'
        PanelHeading $s 61 146 389 '整专家存储读取（千次）'
        PanelHeading $s 505 146 391 'CPU → GPU 搬运（千次）'
        $batch4=$data.dac_order.'4'; $batch1=$data.dac_order.'1'
        for($i=0;$i -lt $batch4.Count;$i++){
            $r=$batch4[$i]; $y=200+$i*49
            $c=@($line,$midBlue,$blue)[$i]
            Bar $s 62 $y $r.label ($r.disk/1000) 6.8 ('{0:F1}' -f ($r.disk/1000)) $c
            Bar $s 506 $y $r.label ($r.copies/1000) 5.75 ('{0:F1}' -f ($r.copies/1000)) $c
        }
        $deltaDisk=100*(1-$batch4[2].disk/$batch4[0].disk)
        $deltaB1=100*(1-$batch1[2].copies/$batch1[0].copies)
        Chip $s 63 366 393 42 ('batch=4  整专家读盘减少 {0:F1}%' -f $deltaDisk) $soft $navy 16
        Chip $s 505 366 392 42 ('batch=1  向显存搬运减少 {0:F1}%' -f $deltaB1) $soft $navy 16
        Band $s 'batch=1 的磁盘读取量几乎不变，节省主要发生在 PCIe。'
    }

    if($data.dac_tier_budget){
        $s=Page '容量对照' '调配容量和消除重复搬运，是两套动作' '相同全局预算，显存、主存各 32 槽。分别在原生次序和命中优先次序下拟合跨层槽位。' 'dac_tier_budget.json  /  FineWeb batch=4  /  拟合按读盘次数 + 0.045 × H2D 次数' '动态规划在双容量约束下精确最小化校准工作量。图中为留出原序拆分，另外两次按请求打乱的趋势相同。只计逻辑存储缺失。'
        PanelHeading $s 61 148 826 '每批平均读取的完整专家数'
        Txt $s 275 198 199 28 '逐层等额分配' 16 $navy $true 2
        Txt $s 615 198 199 28 '跨层调配' 16 $navy $true 2
        $methods=@('native','resident-first'); $names=@('DAC 原生','先用两级命中')
        for($i=0;$i -lt 2;$i++){
            $y=240+$i*87; $row=$data.dac_tier_budget.($methods[$i]); $c=if($i -eq 0){$line}else{$blue}
            Txt $s 70 ($y+11) 180 25 $names[$i] 16 $navy $true
            Chip $s 280 $y 188 45 ('{0:F1}' -f $row.uniform.mean) $(if($i -eq 0){$paper}else{$soft}) $navy 21
            Segment $s 480 ($y+22) 599 ($y+22) $c 2 $true
            Chip $s 620 $y 188 45 ('{0:F1}' -f $row.optimized.mean) $(if($i -eq 0){$paper}else{$soft}) $navy 21
        }
        Txt $s 74 410 800 27 '另外两个请求拆分方向一致。' 15 $muted $false 2
        Band $s '加强容量对照后，两级命中优先仍然降低读量。'
    }

    if($data.dac_order_a100){
        $d=$data.dac_order_a100
        $s=Page '次序实测' '同一交付器下核对批内重复搬运' ('L15 真实激活按 4 个请求交错合批。3 种顺序都用对齐直读，记录 {0} 个运行顺序。' -f $d.runs) 'dac_cache_order_a100.json  /  固定 HBM 1 槽 + CPU 2 槽  /  输出逐元素一致' '原生的方法保留 CPU 批量预晋升。右侧 P95 对已完成运行顺序各自求值再平均。H2D 提交点计数与独立状态机逐批核对。'
        PairedBars $s $d.rows '实读量（GiB）' '每批 P95 完成（秒）' 'disk' 'p95' '{0:F2}'
        Txt $s 65 401 824 27 ('向显存搬运原生 {0:F0} 次，先用两级命中 {1:F0} 次。' -f $d.rows[0].copies,$d.rows[2].copies) 16 $navy $true 2
        Band $s '相同权重、输入与读路径，变化来自已有权重的消费次序。'
    }

    if($data.e2e){
        $s=Page 'DAC 调优' '对齐直读缩短冷缺失等待' '完整 Mixtral 32 层、同一 DAC 缓存策略、同一 FP16 权重。8-token 提示，随后做 4 步增量解码。' 'mixtral_native_vs_direct_e2e.json  /  单请求先导  /  TTFT 排除模型装载' '两组保留原生缓存策略，均同步发起缺失读取。强制经过磁盘。五个 token 和逐次 logits 的哈希一致。'
        $cols=@(161,289,426,585,745)
        $path=@('磁盘文件','字节缓冲','CPU 张量副本','pinned 权重','显存')
        Txt $s 62 152 90 26 'DAC 原生' 15 $navy $true
        Txt $s 62 203 90 26 '对齐直读' 15 $navy $true
        for($i=0;$i -lt $cols.Count;$i++){
            $x=$cols[$i]; $mid=$i -in @(1,2)
            Chip $s $x 147 109 31 $path[$i] $(if($mid){$amberPale}else{$soft}) $(if($mid){$amberText}else{$navy}) 14
            if($i -lt 4){Segment $s ($x+110) 163 ($cols[$i+1]-4) 163 $muted 1.4 $true}
        }
        Chip $s 161 198 109 31 '磁盘文件'
        Segment $s 272 214 581 214 $blue 1.5 $true
        Txt $s 300 188 257 25 'O_DIRECT 直接填入' 14 $blue $true 2
        Chip $s 585 198 109 31 'pinned 权重' $blue $white
        Segment $s 696 214 740 214 $blue 1.5 $true
        Chip $s 745 198 109 31 '显存'
        PanelHeading $s 59 261 381 '首 token 时间（秒）'
        PanelHeading $s 502 261 394 '增量解码中位数（秒）'
        for($i=0;$i -lt $data.e2e.Count;$i++){
            $r=$data.e2e[$i]; $c=if($r.whole){$line}else{$blue}; $y=307+$i*44
            $label=if($r.whole){'DAC 原生'}else{'对齐直读'}
            Bar $s 58 $y $label $r.ttft .91 ('{0:F1}' -f $r.ttft) $c
            Bar $s 504 $y $label $r.decode_p50 4.9 ('{0:F1}' -f $r.decode_p50) $c
        }
        Txt $s 59 414 836 30 '生成 token、逐步 logits 指纹、逐层缓存访问统计均相同。' 15 $ink
        Band $s '这个结果支持部署调优，投稿主张还需独立于直接读优化。'
    }

    if($data.batched_full -and $data.batched_full.Count -ge 2){
        $s=Page '端到端复验' '两请求合批与原生预取' '完整 Mixtral 32 层，batch=2，启用 DAC 预填充缺失预取。每条提示 8 token，随后 4 次增量。' 'mixtral_batched_delivery.json  /  固定同一模型和请求  /  所示路径 logits 与生成 token 一致' '这些是单次短请求的配对复验。启动时间和专家驻留预热不计入。原始数据保留磁盘字节、H2D 提交与输出指纹。'
        PairedBars $s $data.batched_full '首 token（秒）' '增量中位数（秒）' 'first' 'decode' '{0:F1}'
        Band $s '批量预取和读取后端可以组合，继续用相同请求核对真实读量与延迟。'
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
            $x=98+$i*168
            Segment $s $x 429 ($x+22) 429 $spec[2] 2.6
            Txt $s ($x+29) 421 135 23 $spec[1] 13 $ink
        }
        foreach($percent in @(0,25,50,75,100)){
            Txt $s (79+$percent*4.8) 393 45 25 "$percent%" 12 $muted $false 2
        }
        PanelHeading $s 626 160 271 '50% 前缀热页的文件'
        for($i=0;$i -lt 8;$i++){
            Rect $s (631+33*$i) 209 29 21 $(if($i -lt 4){$midBlue}else{$amberPale})
        }
        Txt $s 632 239 119 22 '已驻留的窗' 13 $blue $true 2
        Txt $s 763 239 128 22 '未驻留的窗' 13 $amberText $true 2
        Segment $s 689 260 689 278 $blue 1.3 $true
        Segment $s 825 260 825 278 $amberText 1.3 $true
        Chip $s 631 282 117 28 '缓冲读' $soft $navy 14
        Chip $s 766 282 117 28 '直接读' $amberPale $amberText 14
        Segment $s 689 312 689 328 $blue 1.3 $true
        Segment $s 825 312 825 328 $amberText 1.3 $true
        Chip $s 631 332 252 32 '合入同一 pinned 缓冲' $paper $navy 15
        Txt $s 631 385 253 33 '完成 257 ms' 17 $blue $true 2
        Band $s '缓存检查也有开销。全冷与全热的文件适合固定交付路径。'
    }

    $s=Page '证据  /  模型质量' '交换帮助了质量，执行成本单独核算' '对三组配对种子保持训练预算和初始化，唯一差异是跨组交换或恒等索引。' 'REPORT_SWAP_FOLLOWUP.md  /  50M tokens  /  恒等组 NLL − 交换组 NLL' '三个方向一致，但量值差距大。单阶段 50M 旧结果参数不相等，100M 增加同参数的单阶段对照。小模型结论不外推到 Mixtral。'
    Heading $s 57 191 445 '三个配对种子的 NLL 改善'
    $gain=@(.0258,.0128,.0056); $seeds=@('20261123','20261124','20261125')
    for($i=0;$i -lt 3;$i++){Bar $s 58 (240+$i*47) $seeds[$i] $gain[$i] 8950 ('{0:F4}' -f $gain[$i]) $blue}
    Rect $s 535 194 366 196 $soft
    if($data.matched_training.single){
        Txt $s 547 204 339 26 '100M tokens 同参数对照' 17 $navy $true 2
        Txt $s 701 241 83 23 '验证 NLL' 13 $navy $true 2
        Txt $s 793 241 98 23 '解码 P50（ms）' 13 $navy $true 2
        $kinds=@('single','two_no_swap','two'); $names=@('单阶段','双阶段恒等','双阶段交换')
        for($i=0;$i -lt 3;$i++){
            $row=$data.matched_training.($kinds[$i]); $y=266+$i*33
            Chip $s 551 $y 144 27 $names[$i] $(if($i -eq 2){$blue}else{$paper}) $(if($i -eq 2){$white}else{$navy}) 14
            Txt $s 704 ($y+4) 79 24 ('{0:F4}' -f $row.val_nll) 14 $navy $true 2
            Txt $s 800 ($y+4) 83 24 ('{0:F2}' -f $row.decode_ms) 14 $navy $true 2
        }
    } elseif($data.matched_training){
        Txt $s 555 209 319 49 '+0.0147 NLL' 29 $blue $true
        Txt $s 556 258 314 36 '50M tokens 三组平均改善。' 16 $ink
        Txt $s 555 305 320 45 ('{0:+0.0000;-0.0000;0} NLL' -f $data.matched_training.swap_gain) 27 $blue $true
        Txt $s 556 350 319 32 '100M tokens 的单种子配对改善。' 15 $ink
    } else {
        Txt $s 556 305 310 58 '双阶段多一次选块和乘法，原始解码仍比单阶段慢。' 16 $ink
    }
    Band $s '质量对照支持保留交换。融合路径通过整模型数值门槛后才纳入性能表。'

    if($data.resident_graph){
        $s=Page '执行优化' '保留算子顺序，只减少提交开销' '对 100M checkpoint 只捕获逐 token FFN 子图。相同 BF16 算子、路由和权重，核对完整固定 token 流的 logits。' 'composed_decode_followup.json  /  每轮 8 请求，三轮  /  图中数值逐元素一致' '只有 bitwise 一致的候选进入图。捕获一次的开销在预热中，图示运行热点延迟，图使用固定单 token 缓冲和单流。'
        $rows=@(foreach($r in $data.resident_graph){
            $label=switch($r.kind){'single'{'单阶段'} 'two'{'双阶段交换'} default{'双阶段恒等'}}
            @{label=$label; whole=$false; eager=$r.eager; p50=$r.p50}
        })
        $rows=@($rows | ForEach-Object {[PSCustomObject]$_})
        PairedBars $s $rows '普通 resident P50（ms）' 'FFN 图重放 P50（ms）' 'eager' 'p50' '{0:F2}'
        Band $s 'CUDA Graph 是执行对照，帮助区分算子代价和提交开销。'
    }

    $s=Page '研究判断' '让更强的对照决定下一步' '目前证据支持优化快慢层之间的交付，是否值得为分片与同时发请求改变模型，仍取决于两条验收线。' '所有原始结果与复现脚本见 micro/reports/2026-11-28' '结束时说清三件事。能复现的：整专家冷读调优。适用范围：限预算的真实读取回放。待证：跨分布的尾部收益与候选组合的质量/速度共同改善。'
    PanelHeading $s 61 142 836 '两条验收路径'
    $accept=@(
        @('系统','相同字节预算','整专家 / 分片','实读量 + P95'),
        @('模型','相同参数量','单阶段 / 双阶段','NLL + 解码延迟')
    )
    foreach($i in 0..1){
        $y=200+$i*105; $row=$accept[$i]
        Rect $s 61 ($y-10) 836 82 $paper
        Chip $s 74 $y 77 42 $row[0] $blue $white 17
        Chip $s 170 $y 198 42 $row[1] $soft $navy 16
        Segment $s 370 ($y+21) 412 ($y+21) $muted 1.5 $true
        Chip $s 422 $y 196 42 $row[2] $white $navy 16
        Segment $s 620 ($y+21) 664 ($y+21) $muted 1.5 $true
        Chip $s 673 $y 207 42 $row[3] $soft $navy 16
    }
    Txt $s 69 407 816 30 '两条路径都先核对输出与路由，再解释性能。' 16 $navy $true 2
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
