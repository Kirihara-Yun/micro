"""Build a compact, fully editable Chinese Fig. 1 using PowerPoint shapes."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "2026-11-29" / "fig1_composable_expert_zh.pptx"
OUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = "193A5B"
BLUE = "2E6FA5"
BLUE_PALE = "E8F1F8"
AMBER = "AF6C2D"
AMBER_PALE = "F8EDDF"
GREEN = "287E70"
GREEN_PALE = "EAF4F0"
INK = "223548"
MUTED = "627789"
LINE = "C9D4DC"
FAINT = "F5F7F9"
WHITE = "FFFFFF"


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = rgb(WHITE)


def rect(x, y, w, h, fill=WHITE, stroke=LINE, width=1.0, roundness=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if roundness else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if stroke is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(stroke)
        shape.line.width = Pt(width)
    if roundness:
        shape.adjustments[0] = 0.06
    for effect in shape._element.xpath("./p:style/a:effectRef"):
        effect.set("idx", "0")
    return shape


def text(x, y, w, h, content, size=15, fill=INK, bold=False,
         align=PP_ALIGN.CENTER, font="Microsoft YaHei"):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.margin_left = frame.margin_right = Inches(0.01)
    frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = content
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(fill)
    return shape


def path(x1, y1, x2, y2, fill=BLUE, width=1.5, arrow=False):
    shape = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    shape.line.color.rgb = rgb(fill)
    shape.line.width = Pt(width)
    if arrow:
        ln = shape._element.spPr.get_or_add_ln()
        end = OxmlElement("a:tailEnd")
        end.set("type", "triangle")
        ln.append(end)
    return shape


def node(x, y, w, h, title, fill=WHITE, stroke=LINE, title_color=INK, size=15):
    rect(x, y, w, h, fill, stroke, 1.3, True)
    text(x+0.02, y+0.02, w-0.04, h-0.04, title, size, title_color, True)


def expert(x, y, title, active=False):
    shade = BLUE if active else LINE
    rect(x, y, 1.02, 1.02, BLUE_PALE if active else FAINT, shade,
         1.7 if active else 0.9, True)
    text(x, y+0.06, 1.02, 0.28, title, 17, BLUE if active else MUTED, True)
    for j in range(3):
        rect(x+0.16, y+0.40+j*0.17, 0.70, 0.09,
             BLUE if active else "DFE6EB", None)


# Figure header; all edges and labels follow a two-column grid.
text(0.55, 0.16, 12.23, 0.48, "图 1  从完整专家到可组合专家", 25, NAVY, True)
rect(0.55, 0.78, 12.23, 0.018, NAVY, None)

rect(0.55, 1.06, 6.06, 4.96, WHITE, LINE, 1.0)
rect(6.73, 1.06, 6.05, 4.96, WHITE, LINE, 1.0)
rect(0.55, 1.06, 0.055, 0.70, BLUE, None)
rect(6.73, 1.06, 0.055, 0.70, AMBER, None)
text(0.80, 1.17, 5.47, 0.32, "(a) 传统 MoE：选择完整专家", 18, NAVY, True, PP_ALIGN.LEFT)
text(6.99, 1.17, 5.45, 0.32, "(b) 新模型：组合式专家计算", 18, NAVY, True, PP_ALIGN.LEFT)
text(0.80, 1.56, 5.47, 0.23, "每次调用一套完整专家权重", 12, MUTED, False, PP_ALIGN.LEFT)
text(6.99, 1.56, 5.45, 0.23, "旧专家库由新结构替代，需要重新训练", 12, MUTED, False, PP_ALIGN.LEFT)
rect(0.80, 1.89, 5.52, 0.012, LINE, None)
rect(6.99, 1.89, 5.53, 0.012, LINE, None)

# Left: E3 selector, E3 card, and output share one vertical centerline.
node(0.88, 2.19, 0.91, 0.51, "输入 x", WHITE, LINE, NAVY, 15)
node(2.16, 2.19, 1.10, 0.51, "路由器", BLUE_PALE, BLUE, NAVY, 15)
node(3.49, 2.19, 1.11, 0.51, "选择 E3", WHITE, BLUE, NAVY, 15)
path(1.82, 2.445, 2.13, 2.445, BLUE, arrow=True)
path(3.29, 2.445, 3.46, 2.445, BLUE, arrow=True)

text(0.91, 3.02, 1.38, 0.28, "完整专家库", 15, NAVY, True, PP_ALIGN.LEFT)
for x, name, selected in (
    (0.86, "E1", False), (2.15, "E2", False),
    (3.54, "E3", True), (4.91, "E4", False),
):
    expert(x, 3.51, name, selected)
path(4.045, 2.73, 4.045, 3.48, BLUE, 1.6, True)
path(4.045, 4.56, 4.045, 4.87, BLUE, 1.6, True)
node(3.20, 4.90, 1.69, 0.48, "E3(x) → 输出", BLUE_PALE, BLUE, NAVY, 15)

# Left path summary.
text(0.89, 5.50, 1.17, 0.28, "权重交付", 12, MUTED, True)
rect(2.12, 5.49, 1.82, 0.29, BLUE_PALE, BLUE, 0.8)
rect(3.99, 5.49, 1.36, 0.29, BLUE, None)
text(2.13, 5.50, 1.80, 0.27, "准备完整 E3", 11, NAVY, True)
text(4.00, 5.50, 1.34, 0.27, "计算 E3", 11, WHITE, True)

# Right: one x feeds two routers. Two vertically aligned rows avoid crossings.
node(7.04, 2.18, 0.78, 1.07, "x", WHITE, LINE, NAVY, 19)
node(8.27, 2.20, 1.25, 0.44, "路由 A", BLUE_PALE, BLUE, NAVY, 15)
node(8.27, 2.83, 1.25, 0.44, "路由 B", AMBER_PALE, AMBER, AMBER, 15)
node(10.10, 2.20, 1.50, 0.44, "选第一段参数", BLUE_PALE, BLUE, NAVY, 14)
node(10.10, 2.83, 1.50, 0.44, "选第二段参数", AMBER_PALE, AMBER, AMBER, 14)
path(7.85, 2.42, 8.24, 2.42, BLUE, 1.4, True)
path(7.85, 3.05, 8.24, 3.05, AMBER, 1.4, True)
path(9.55, 2.42, 10.07, 2.42, BLUE, 1.4, True)
path(9.55, 3.05, 10.07, 3.05, AMBER, 1.4, True)

# Sequential conditional computation and explicit fixed permutation.
text(7.00, 3.52, 5.48, 0.28, "新的专家计算路径", 15, NAVY, True)
node(7.02, 3.97, 0.83, 0.56, "输入变换", FAINT, LINE, INK, 12)
node(8.02, 3.97, 1.03, 0.56, "第一段 A", BLUE_PALE, BLUE, NAVY, 13)
node(9.22, 3.97, 0.63, 0.56, "Π", GREEN_PALE, GREEN, GREEN, 20)
node(10.02, 3.97, 1.03, 0.56, "第二段 B", AMBER_PALE, AMBER, AMBER, 13)
node(11.22, 3.97, 0.85, 0.56, "输出投影", FAINT, LINE, INK, 12)
node(12.24, 3.97, 0.31, 0.56, "y", FAINT, LINE, INK, 17)
for start, stop in ((7.88, 7.99), (9.08, 9.19), (9.88, 9.99), (11.08, 11.19), (12.10, 12.21)):
    path(start, 4.25, stop, 4.25, GREEN, 1.35, True)
text(9.10, 4.62, 0.89, 0.23, "通道置换", 11, GREEN)

# Equal-width aligned bars show a possible overlap without implying a measured gain.
text(7.01, 4.98, 5.45, 0.23, "交付与计算可以重叠", 12, MUTED, False, PP_ALIGN.LEFT)
rect(7.03, 5.27, 1.06, 0.29, BLUE_PALE, BLUE, 0.8)
rect(8.13, 5.27, 1.69, 0.29, BLUE, None)
rect(9.86, 5.27, 1.45, 0.29, AMBER, None)
rect(8.13, 5.59, 1.69, 0.29, AMBER_PALE, AMBER, 0.8)
text(7.04, 5.28, 1.04, 0.27, "准备 A", 11, NAVY, True)
text(8.14, 5.28, 1.67, 0.27, "计算 A", 11, WHITE, True)
text(9.87, 5.28, 1.43, 0.27, "计算 B", 11, WHITE, True)
text(8.14, 5.60, 1.67, 0.27, "准备 B 权重", 11, AMBER, True)

# Formula is a shorthand for the new model, not an exact factorization of E3.
rect(0.55, 6.20, 12.23, 1.08, FAINT, LINE, 0.9)
rect(0.55, 6.20, 0.055, 1.08, GREEN, None)
text(0.84, 6.40, 2.16, 0.35, "新专家计算", 16, NAVY, True, PP_ALIGN.LEFT)
text(3.05, 6.23, 8.30, 0.37, "h(x) = SwiGLU(W_gate(x), W_up(x))", 20,
     INK, False, PP_ALIGN.CENTER, "Cambria Math")
text(3.05, 6.59, 8.30, 0.37, "E_new(x) = W_out{B(x) Π A(x) h(x)}", 21,
     INK, False, PP_ALIGN.CENTER, "Cambria Math")
text(1.04, 7.02, 11.30, 0.20,
     "x：当前 token 在本层的隐藏向量     A(x)、B(x)：由 x 选出的参数     Π：固定通道置换",
     10, MUTED)

prs.save(OUT)
print(OUT)
