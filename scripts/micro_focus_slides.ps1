# Three editable mechanism figures for the opening research narrative.
function AddResearchProblem {
    $s=FocusPage 'Research Problem' '一个批次的专家请求，如何交付到一张 GPU？' '机制示意：一个 batch 的精确 top-2 请求；固定模型权重、路由与驻留字节' '四个 token 的专家集合在本页只是机制示意。去重后同一专家只请求一次。颜色对应请求开始时的层级，最终需要在 GPU 完成原模型计算。'
    Caption $s 63 91 232 '① 批次路由：4 个 token' 16
    Caption $s 343 91 186 '② 去重后 4 名专家' 16
    Caption $s 590 91 298 '③ 权重当前在哪一层？' 16
    $routes=@(@('t0','E3','E7'),@('t1','E1','E3'),@('t2','E2','E7'),@('t3','E1','E2'))
    for($i=0;$i -lt 4;$i++){
        $y=145+59*$i
        Node $s 69 $y 44 31 $routes[$i][0] $paper $navy 13
        Segment $s 115 ($y+15) 141 ($y+15) $line 1.4 $true
        for($j=1;$j -le 2;$j++){
            $id=$routes[$i][$j]
            $fill=if($id -eq 'E3'){$blue}elseif($id -eq 'E7'){$amberPale}else{$soft}
            $tc=if($id -eq 'E3'){$white}elseif($id -eq 'E7'){$amberText}else{$navy}
            Node $s (150+64*($j-1)) $y 56 31 $id $fill $tc 15
        }
    }
    Segment $s 285 248 326 248 $blue 2.0 $true
    $ids=@('E1','E2','E3','E7')
    for($i=0;$i -lt 4;$i++){
        $y=143+59*$i
        $fill=if($i -eq 2){$blue}elseif($i -eq 3){$amberPale}else{$soft}
        $text=if($i -eq 2){$white}elseif($i -eq 3){$amberText}else{$navy}
        Node $s 370 $y 64 32 $ids[$i] $fill $text 16
    }
    Segment $s 448 248 516 248 $blue 2.0 $true
    Rect $s 526 126 358 255 $paper
    $tier=@(
        @{label='HBM / 显存'; y=145; ids=@('E3'); fill=$blue; color=$white},
        @{label='DRAM / 主存'; y=222; ids=@('E1','E2'); fill=$soft; color=$navy},
        @{label='SSD / 存储'; y=299; ids=@('E7'); fill=$amberPale; color=$amberText}
    )
    foreach($t in $tier){
        Txt $s 542 ($t.y+11) 141 27 $t.label 16 $navy $true
        for($j=0;$j -lt $t.ids.Count;$j++){Node $s (700+$j*69) $t.y 59 36 $t.ids[$j] $t.fill $t.color 16}
        Segment $s 540 ($t.y+55) 870 ($t.y+55) $line
    }
    Segment $s 709 385 709 404 $blue 1.7 $true
    Node $s 595 408 229 34 'GPU 计算并逐 token 合并' $soft $navy 16
    Rect $s 61 453 837 2 $navy
    Caption $s 62 459 836 '固定：输出、请求、显存预算     优化：物理读取量与完成时间' 16
    return $s
}

function AddMotivation {
    $s=FocusPage 'Motivation' '为什么已命中的专家还会重新装载？' '上：两槽 LRU 机制反例；下：FineWeb 真实路由、16 层、B=4 的逻辑状态回放，尚非物理延迟' '上方缓存例子的起始顺序是 E3 为 LRU、E5 为 MRU。选中集是 {E7,E3}。按 E7 再 E3，E7 逐出 E3，E3 又成为缺失。先消费已在 HBM 的 E3，再装 E7，只需装一次。下方三种调度在真实路由上各自演化缓存状态，统计全程逻辑读盘专家次数。'
    $native=($data.dac_order.'4' | Where-Object {$_.label -eq 'DAC 原生'} | Select-Object -First 1).disk
    $ordered=($data.dac_order.'4' | Where-Object {$_.label -eq '两级命中先用'} | Select-Object -First 1).disk
    if(!$native -or !$ordered){throw 'Missing batch=4 cache-order evidence'}
    $ratio=100*($native-$ordered)/$native
    Caption $s 65 91 830 '同一批请求 {E7, E3}，HBM 仅有 2 槽；起点均为 [E3, E5]' 16
    Caption $s 63 130 398 '按路由串行：E7 → E3' 17
    Caption $s 500 130 398 '批内命中优先：E3 → E7' 17
    Segment $s 480 129 480 319 $line
    foreach($panel in 0..1){
        $x=if($panel -eq 0){62}else{500}
        $states=if($panel -eq 0){@(@('E3','E5'),@('E5','E7'),@('E7','E3'))}else{@(@('E3','E5'),@('E5','E3'),@('E3','E7'))}
        $events=if($panel -eq 0){@('起点','装 E7，逐出 E3','装 E3，再次缺失')}else{@('起点','用 E3，更新 LRU','装 E7，逐出 E5')}
        for($j=0;$j -lt 3;$j++){
            $xx=$x+4+$j*131
            Rect $s $xx 189 116 68 $paper
            for($k=0;$k -lt 2;$k++){
                $id=$states[$j][$k]
                $fill=if($id -eq 'E3'){$blue}elseif($id -eq 'E7'){$amberPale}else{$gray}
                $tc=if($id -eq 'E3'){$white}elseif($id -eq 'E7'){$amberText}else{$navy}
                Node $s ($xx+7+$k*53) 203 47 30 $id $fill $tc 14
            }
            Txt $s ($xx-5) 264 133 36 $events[$j] 12 $muted $false 2
            if($j -lt 2){Segment $s ($xx+117) 221 ($xx+128) 221 $blue 1.3 $true}
        }
        Node $s ($x+112) 307 176 32 $(if($panel -eq 0){'2 次装载'}else{'1 次装载'}) $(if($panel -eq 0){$amberPale}else{$soft}) $(if($panel -eq 0){$amberText}else{$navy}) 17
    }
    Segment $s 61 352 898 352 $line
    Txt $s 65 363 830 27 '真实路由上的累计逻辑磁盘请求' 16 $navy $true 2
    Rect $s 146 402 310 21 $gray
    Rect $s 146 437 (310*$ordered/$native) 21 $blue
    Txt $s 63 399 77 25 '原顺序' 14 $muted $true
    Txt $s 63 434 85 25 '两级命中' 14 $navy $true
    Txt $s 467 398 130 27 ('{0:N0}' -f $native) 16 $ink $true
    Txt $s (157+310*$ordered/$native) 433 130 27 ('{0:N0}' -f $ordered) 16 $ink $true
    Node $s 654 400 220 55 ('少 {0:F1}% 逻辑读盘' -f $ratio) $soft $navy 17
    return $s
}

function AddInsight {
    $s=FocusPage 'Insight' '把精确请求组织成带依赖的执行图' '研究假设与待验证设计：两阶段模型的路由器均读取 x；批内层级排序来自已测逻辑回放' '两个路由器都读同一个输入 x，可提前得到阶段一与阶段二的专家 ID。阶段二的权重可提前交付，但阶段二计算依赖阶段一输出经过跨组置换。批内先消费 HBM 命中，随后 CPU 命中，最后真实存储缺失；调度仍遵守逐 token 激活依赖。该页为待验证的联合设计，不把单独排序收益归为联合系统的已测结果。'
    Caption $s 66 86 826 '① 请求先可知：同一批输入 x，同时产生两阶段的专家 ID' 16
    Node $s 68 137 93 47 'B=4  x' $paper $navy 17
    Segment $s 162 161 215 128 $blue 1.6 $true
    Segment $s 162 161 215 194 $blue 1.6 $true
    Node $s 218 107 106 40 '路由器 1' $soft $navy 15
    Node $s 218 174 106 40 '路由器 2' $soft $navy 15
    Segment $s 327 127 372 127 $blue 1.5 $true
    Segment $s 327 194 372 194 $blue 1.5 $true
    Node $s 377 107 188 40 '阶段一 {E3, E2}' $blue $white 16
    Node $s 377 174 188 40 '阶段二 {E7}' $amberPale $amberText 16
    Segment $s 565 127 610 162 $blue 1.5 $true
    Segment $s 565 194 610 162 $amberText 1.5 $true
    Node $s 614 139 248 45 '去重请求 + 层级状态' $paper $navy 17
    Segment $s 61 230 898 230 $line
    Caption $s 66 242 826 '② 按层级交付权重；计算只在激活依赖满足后开始' 16
    $lanes=@(
        @{y=283; tier='HBM'; id='E3'; path='直接计算'; fill=$blue; tc=$white},
        @{y=326; tier='DRAM'; id='E2'; path='H2D → 计算'; fill=$soft; tc=$navy},
        @{y=369; tier='SSD'; id='E7'; path='读取 → H2D'; fill=$amberPale; tc=$amberText}
    )
    foreach($lane in $lanes){
        Node $s 81 $lane.y 95 30 $lane.tier $lane.fill $lane.tc 14
        Node $s 188 $lane.y 53 30 $lane.id $lane.fill $lane.tc 14
        Segment $s 244 ($lane.y+15) 278 ($lane.y+15) $blue 1.4 $true
        Node $s 281 $lane.y 148 30 $lane.path $lane.fill $lane.tc 14
    }
    Segment $s 436 298 462 298 $blue 1.5
    Segment $s 462 298 462 320 $blue 1.5
    Segment $s 436 341 462 341 $blue 1.5
    Segment $s 462 341 462 320 $blue 1.5
    Segment $s 462 320 479 320 $blue 1.5 $true
    Segment $s 436 384 722 384 $amberText 1.5 $true
    Node $s 481 303 101 34 '阶段一 FFN' $blue $white 14
    Segment $s 584 320 603 320 $blue 1.5 $true
    Node $s 607 303 71 34 '交换 P' $soft $navy 14
    Segment $s 680 320 715 320 $blue 1.5 $true
    Segment $s 729 382 729 342 $amberText 1.5 $true
    Node $s 719 303 104 34 '阶段二 FFN' $blue $white 14
    Segment $s 824 320 843 320 $blue 1.5 $true
    Node $s 845 303 51 34 'y' $paper $navy 17
    Txt $s 481 351 199 22 'a 必须先算出' 13 $muted $false 2
    Txt $s 714 403 175 22 'E7 权重可先读' 13 $amberText $true 2
    Rect $s 61 443 837 2 $navy
    Caption $s 65 451 830 '目标：减少慢层读取与空等，同时保持原路由、原输出和显存预算' 16
    return $s
}
