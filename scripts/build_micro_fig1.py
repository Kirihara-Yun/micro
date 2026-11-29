"""Create an editable conference-style comparison of conventional MoE and micro.

The panels are mechanism sketches, not a latency or quality comparison.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "2026-11-29"
OUT.mkdir(parents=True, exist_ok=True)

FONT = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42

NAVY = "#173A5E"
INK = "#203346"
BLUE = "#3677AE"
BLUE_LIGHT = "#E5F0F7"
ORANGE = "#C77C39"
ORANGE_LIGHT = "#F8EBDD"
TEAL = "#2A8879"
TEAL_LIGHT = "#E7F3EF"
GRAY = "#8B9CAD"
LINE = "#C6D2DC"
PAPER = "#F5F8FA"
WHITE = "#FFFFFF"

fig = plt.figure(figsize=(16, 9), facecolor=WHITE)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1600)
ax.set_ylim(900, 0)
ax.axis("off")


def rect(x, y, w, h, fill=WHITE, edge=LINE, lw=1.4, radius=10, z=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def txt(x, y, value, size=18, color=INK, weight="normal", ha="center", va="center", z=10):
    ax.text(
        x, y, value, fontsize=size, color=color, fontproperties=FONT,
        fontweight=weight, ha=ha, va=va, zorder=z,
    )


def arrow(x1, y1, x2, y2, color=BLUE, lw=2.2, head=14, z=5, style="arc3"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=head,
        linewidth=lw, color=color, connectionstyle=style, zorder=z,
    ))


def polyline(points, color=BLUE, lw=2.0, z=4):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=z)


def node(x, y, w, h, value, fill=BLUE_LIGHT, edge=BLUE, color=NAVY, size=18):
    rect(x, y, w, h, fill, edge, 1.6, 8)
    txt(x+w/2, y+h/2, value, size, color, "bold")


def matrix_icon(x, y, color=BLUE, alpha=1.0, cell=18):
    for row in range(2):
        for col in range(2):
            ax.add_patch(Rectangle(
                (x + col*(cell+4), y + row*(cell+4)), cell, cell,
                facecolor=color, edgecolor=WHITE, linewidth=1.0,
                alpha=alpha, zorder=8,
            ))


def expert(x, y, name, selected=False, tone=BLUE):
    fill = WHITE if selected else PAPER
    edge = tone if selected else LINE
    rect(x, y, 160, 166, fill, edge, 2.4 if selected else 1.3, 10)
    txt(x+80, y+25, name, 22, tone if selected else GRAY, "bold")
    for j in range(3):
        yy = y+52+j*34
        rect(x+20, yy, 120, 26, tone if selected else "#E7EDF1", "none", 0, 4)


# Header
txt(55, 49, "Fig. 1", 20, NAVY, "bold", ha="left")
txt(150, 49, "从整专家 MoE 到可组合的两阶段条件计算", 31, INK, "bold", ha="left")
txt(55, 100, "同一个 FFN 位置：左侧选择完整专家，右侧从两套小块中分别选择并组合", 17, GRAY, ha="left")
polyline([(55, 127), (1545, 127)], NAVY, 2.1)

# Panel frames and headings
rect(55, 150, 710, 683, WHITE, LINE, 1.6, 14)
rect(835, 150, 710, 683, WHITE, LINE, 1.6, 14)
rect(55, 150, 710, 56, PAPER, "none", 0, 14)
rect(835, 150, 710, 56, PAPER, "none", 0, 14)
txt(83, 178, "(a) 传统 MoE", 22, NAVY, "bold", ha="left")
txt(863, 178, "(b) 我们的想法：A/B 两阶段小块", 22, NAVY, "bold", ha="left")

# Left: route to whole experts.
node(96, 243, 77, 55, "输入 x", WHITE, LINE, NAVY, 19)
node(244, 243, 128, 55, "路由器", BLUE_LIGHT, BLUE, NAVY, 19)
arrow(174, 270, 240, 270)
node(443, 243, 230, 55, "选中 E3、E7", WHITE, BLUE, NAVY, 20)
arrow(374, 270, 439, 270)

txt(410, 341, "从整套专家中选", 16, GRAY)
expert(107, 375, "E1", False)
expert(303, 375, "E3", True, BLUE)
expert(499, 375, "E7", True, ORANGE)
arrow(524, 299, 382, 369, BLUE, 2.0, 13)
arrow(592, 299, 580, 369, ORANGE, 2.0, 13)
polyline([(383, 542), (383, 575), (481, 575)], BLUE, 2.1)
polyline([(579, 542), (579, 575), (481, 575)], ORANGE, 2.1)
arrow(481, 575, 481, 598, NAVY, 2.3)
node(371, 605, 220, 48, "加权合并 → 输出", PAPER, NAVY, NAVY, 18)

# Left payload icon.
txt(96, 709, "交付单位", 16, NAVY, "bold", ha="left")
rect(206, 688, 150, 42, BLUE_LIGHT, BLUE, 1.3, 5)
rect(365, 688, 150, 42, ORANGE_LIGHT, ORANGE, 1.3, 5)
txt(281, 709, "完整 E3", 16, NAVY, "bold")
txt(440, 709, "完整 E7", 16, ORANGE, "bold")
arrow(525, 709, 628, 709, NAVY, 2.0)
txt(682, 709, "GPU", 16, NAVY, "bold")
txt(410, 773, "路由后，交付被选中的完整专家", 19, NAVY, "bold")

# Right: route both tables from the same x.
node(872, 240, 77, 55, "输入 x", WHITE, LINE, NAVY, 19)
node(1031, 220, 105, 46, "路由 A", BLUE_LIGHT, BLUE, NAVY, 17)
node(1031, 286, 105, 46, "路由 B", ORANGE_LIGHT, ORANGE, ORANGE, 17)
polyline([(950, 267), (994, 267)], NAVY, 2.0)
arrow(994, 267, 1026, 243, BLUE, 2.0)
arrow(994, 267, 1026, 309, ORANGE, 2.0)
arrow(1138, 243, 1194, 243, BLUE, 2.0)
arrow(1138, 309, 1194, 309, ORANGE, 2.0)
rect(1198, 215, 299, 57, BLUE_LIGHT, BLUE, 1.4, 8)
rect(1198, 281, 299, 57, ORANGE_LIGHT, ORANGE, 1.4, 8)
matrix_icon(1220, 224, BLUE, cell=16)
matrix_icon(1280, 224, BLUE, cell=16)
matrix_icon(1220, 290, ORANGE, cell=16)
matrix_icon(1280, 290, ORANGE, cell=16)
txt(1402, 243, "选 A 小块", 18, NAVY, "bold")
txt(1402, 309, "选 B 小块", 18, ORANGE, "bold")

# Right: compute graph; the crossed arrows explain the fixed channel permutation.
txt(938, 379, "第一轮", 17, BLUE, "bold")
txt(1212, 379, "交换通道", 17, TEAL, "bold")
txt(1440, 379, "第二轮", 17, ORANGE, "bold")
for yy, aa, bb in ((418, "A2", "B3"), (496, "A5", "B1")):
    node(878, yy, 176, 54, aa+" 处理一组", BLUE_LIGHT, BLUE, NAVY, 18)
    node(1364, yy, 160, 54, bb+" 处理一组", ORANGE_LIGHT, ORANGE, ORANGE, 18)
for yy in (432, 458, 510, 536):
    rect(1080, yy, 38, 16, BLUE if yy < 490 else "#85A9C9", "none", 0, 3)
    rect(1298, yy, 38, 16, TEAL if yy in (432, 510) else "#70B4A6", "none", 0, 3)
polyline([(1119, 440), (1292, 440)], TEAL, 2.0)
polyline([(1119, 466), (1292, 518)], TEAL, 2.0)
polyline([(1119, 518), (1292, 466)], TEAL, 2.0)
polyline([(1119, 544), (1292, 544)], TEAL, 2.0)
for yy in (445, 523):
    arrow(1056, yy, 1076, yy, BLUE, 1.8, 12)
    arrow(1337, yy, 1359, yy, ORANGE, 1.8, 12)
polyline([(1444, 473), (1444, 577)], ORANGE, 2.0)
polyline([(1444, 551), (1444, 577)], ORANGE, 2.0)
arrow(1444, 577, 1444, 601, NAVY, 2.1)
node(1364, 605, 160, 48, "合并 → 输出", PAPER, NAVY, NAVY, 18)

# Right: overlap window.
txt(877, 681, "权重交付与计算", 16, NAVY, "bold", ha="left")
rect(1053, 672, 125, 36, BLUE_LIGHT, BLUE, 1.3, 5)
txt(1115, 690, "交付 A", 16, NAVY, "bold")
rect(1185, 672, 162, 36, BLUE, BLUE, 1.3, 5)
txt(1266, 690, "计算 A", 16, WHITE, "bold")
rect(1185, 718, 162, 36, ORANGE_LIGHT, ORANGE, 1.3, 5)
txt(1266, 736, "交付 B", 16, ORANGE, "bold")
rect(1354, 672, 142, 36, ORANGE, ORANGE, 1.3, 5)
txt(1425, 690, "计算 B", 16, WHITE, "bold")
polyline([(1185, 765), (1347, 765)], TEAL, 2.0)
txt(1266, 791, "可重叠", 18, TEAL, "bold")

# Small caption, intentionally free of performance claims.
polyline([(55, 850), (1545, 850)], NAVY, 1.6)
txt(55, 878, "核心机制：A、B 的选块都由同一个输入决定；B 的权重可在 A 计算期间准备，B 的计算仍等待 A 的结果。", 15, INK, ha="left")

for ext in ("svg", "pdf", "png"):
    fig.savefig(OUT / f"fig1_moe_vs_composed.{ext}", dpi=240, facecolor=WHITE)
plt.close(fig)
print(OUT / "fig1_moe_vs_composed.png")
