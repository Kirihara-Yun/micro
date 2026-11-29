"""Build an editable one-slide mechanism figure with native PowerPoint shapes."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "2026-11-29" / "fig1_moe_vs_composed_editable.pptx"
OUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = "183A60"
INK = "203448"
BLUE = "2F6DA4"
BLUE_PALE = "E8F1F8"
ORANGE = "BA7537"
ORANGE_PALE = "F7EBDD"
TEAL = "247F72"
TEAL_PALE = "E8F3EF"
GRAY = "8C9EAC"
LINE = "C4D0D9"
PALE = "F5F7F9"
WHITE = "FFFFFF"


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = rgb(WHITE)


def box(x, y, w, h, fill=WHITE, stroke=LINE, stroke_pt=1.1, rounded=False, dash=None):
    typ = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(typ, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if stroke is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(stroke)
        shape.line.width = Pt(stroke_pt)
        if dash is not None:
            shape.line.dash_style = dash
    if rounded:
        try:
            shape.adjustments[0] = 0.1
        except (IndexError, AttributeError):
            pass
    # The default Office shape style otherwise adds a theme shadow.
    for ref in shape._element.xpath("./p:style/a:effectRef"):
        ref.set("idx", "0")
    return shape


def label(x, y, w, h, value, size=15, color=INK, bold=False, align=PP_ALIGN.CENTER):
    sh = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = sh.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = value
    r.font.name = "Microsoft YaHei"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = rgb(color)
    return sh


def node(x, y, w, h, value, fill=BLUE_PALE, stroke=BLUE, color=NAVY, size=16):
    box(x, y, w, h, fill, stroke, 1.3, True)
    label(x+0.03, y+0.02, w-0.06, h-0.04, value, size, color, True)


def wire(x1, y1, x2, y2, color=BLUE, width=1.5, arrow=True):
    sh = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2),
    )
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(width)
    if arrow:
        # OOXML arrowheads stay editable as line formatting in PowerPoint.
        from pptx.oxml.xmlchemy import OxmlElement

        ln = sh._element.spPr.get_or_add_ln()
        head = OxmlElement("a:tailEnd")
        head.set("type", "none")
        end = OxmlElement("a:headEnd")
        end.set("type", "triangle")
        ln.append(head)
        ln.append(end)
    return sh


def full_expert(x, y, name, active=False):
    hue = BLUE if active else LINE
    fill = WHITE if active else PALE
    box(x, y, 0.9, 1.38, fill, hue, 2.0 if active else 1.1, True)
    label(x, y+0.08, 0.9, 0.32, name, 18, BLUE if active else GRAY, True)
    for j in range(3):
        box(x+0.15, y+0.49+j*0.23, 0.6, 0.15, BLUE if active else "E2E8EC", None)


# Title and template-style rule.
label(0.42, 0.12, 12.5, 0.53, "Fig. 1  从固定专家到可组合专家", 27, INK, True)
box(0, 0.75, 13.333, 0.027, NAVY, None)

# Equal panel geometry.
box(0.52, 1.02, 6.08, 6.10, WHITE, LINE, 1.15, True)
box(6.73, 1.02, 6.08, 6.10, WHITE, LINE, 1.15, True)
box(0.53, 1.03, 6.06, 0.61, PALE, None)
box(6.74, 1.03, 6.06, 0.61, PALE, None)
label(0.76, 1.14, 4.75, 0.34, "(a) 标准 MoE：选择完整专家", 19, NAVY, True, PP_ALIGN.LEFT)
label(6.98, 1.14, 5.4, 0.34, "(b) 新 MoE：两段参数组成专家", 19, NAVY, True, PP_ALIGN.LEFT)

# Left: a whole expert is selected from the original expert bank.
node(0.89, 2.02, 1.02, 0.51, "输入 x", WHITE, LINE, NAVY, 16)
node(2.30, 2.02, 1.23, 0.51, "路由器", BLUE_PALE, BLUE, NAVY, 16)
node(4.28, 2.02, 1.58, 0.51, "选中专家 E3", WHITE, BLUE, NAVY, 16)
wire(1.94, 2.275, 2.27, 2.275)
wire(3.56, 2.275, 4.25, 2.275)
label(1.15, 2.95, 4.82, 0.35, "完整专家库", 17, NAVY, True)
for x, name, on in ((1.08, "E1", False), (2.47, "E2", False), (3.86, "E3", True), (5.25, "E4", False)):
    full_expert(x, 3.42, name, on)
wire(5.06, 2.56, 4.30, 3.38, BLUE, 1.6)
wire(4.31, 4.83, 4.31, 5.26, BLUE, 1.7)
node(3.31, 5.30, 2.0, 0.57, "E3(x) → 输出", BLUE_PALE, BLUE, NAVY, 17)
box(0.87, 6.24, 5.38, 0.50, PALE, None)
label(1.04, 6.29, 5.05, 0.37, "一次计算调用一套完整专家权重", 16, NAVY, True)

# Right: replace the original expert bank with two parameter banks.
label(7.04, 1.65, 5.42, 0.26, "原专家库被两套新参数取代，模型需重新训练", 13, GRAY)
node(7.05, 2.13, 1.00, 0.50, "输入 x", WHITE, LINE, NAVY, 16)
node(8.47, 1.98, 1.20, 0.47, "路由 A", BLUE_PALE, BLUE, NAVY, 15)
node(8.47, 2.69, 1.20, 0.47, "路由 B", ORANGE_PALE, ORANGE, ORANGE, 15)
wire(8.07, 2.38, 8.44, 2.22, BLUE, 1.5)
wire(8.07, 2.38, 8.44, 2.92, ORANGE, 1.5)
node(10.16, 1.98, 2.26, 0.47, "选择第一段参数", BLUE_PALE, BLUE, NAVY, 15)
node(10.16, 2.69, 2.26, 0.47, "选择第二段参数", ORANGE_PALE, ORANGE, ORANGE, 15)
wire(9.69, 2.215, 10.13, 2.215, BLUE, 1.5)
wire(9.69, 2.925, 10.13, 2.925, ORANGE, 1.5)

# Large native-shape computation enclosure, with two groups to make exchange visible.
box(6.99, 3.44, 5.55, 2.08, WHITE, LINE, 1.35, True)
label(7.18, 3.53, 5.15, 0.32, "一次新的专家计算：两组示意", 16, NAVY, True)
label(7.18, 3.95, 1.38, 0.28, "第一段 A", 14, BLUE, True)
label(9.15, 3.95, 1.35, 0.28, "交换通道", 14, TEAL, True)
label(11.00, 3.95, 1.35, 0.28, "第二段 B", 14, ORANGE, True)
node(7.25, 4.31, 1.35, 0.41, "A2 · 组 1", BLUE_PALE, BLUE, NAVY, 14)
node(7.25, 4.91, 1.35, 0.41, "A5 · 组 2", BLUE_PALE, BLUE, NAVY, 14)
node(10.96, 4.31, 1.36, 0.41, "B3 · 组 1", ORANGE_PALE, ORANGE, ORANGE, 14)
node(10.96, 4.91, 1.36, 0.41, "B1 · 组 2", ORANGE_PALE, ORANGE, ORANGE, 14)
# Two straight and two crossing channel paths.
wire(8.63, 4.42, 10.91, 4.42, TEAL, 1.45)
wire(8.63, 4.58, 10.91, 5.17, TEAL, 1.45)
wire(8.63, 5.02, 10.91, 4.58, TEAL, 1.45)
wire(8.63, 5.18, 10.91, 5.18, TEAL, 1.45)

# Output and conceptual overlap; both components are original PPT shapes.
node(11.02, 5.75, 1.35, 0.47, "输出", PALE, NAVY, NAVY, 15)
wire(12.34, 4.52, 12.45, 4.52, NAVY, 1.4, False)
wire(12.34, 5.12, 12.45, 5.12, NAVY, 1.4, False)
wire(12.45, 4.52, 12.45, 5.55, NAVY, 1.4, False)
wire(12.45, 5.55, 11.69, 5.55, NAVY, 1.4, False)
wire(11.69, 5.55, 11.69, 5.72, NAVY, 1.5)
box(7.10, 6.28, 0.95, 0.34, BLUE_PALE, BLUE, 1.0)
box(8.09, 6.28, 1.92, 0.34, BLUE, None)
box(10.05, 6.28, 1.30, 0.34, ORANGE, None)
box(8.09, 6.68, 1.92, 0.34, ORANGE_PALE, ORANGE, 1.0)
label(7.11, 6.30, 0.93, 0.29, "准备 A", 13, NAVY, True)
label(8.11, 6.30, 1.88, 0.29, "计算 A", 14, WHITE, True)
label(10.07, 6.30, 1.26, 0.29, "计算 B", 14, WHITE, True)
label(8.11, 6.70, 1.88, 0.29, "准备 B 权重", 14, ORANGE, True)
label(10.23, 6.70, 1.98, 0.29, "两件事可同时进行", 13, TEAL, True)

prs.save(OUT)
print(OUT)
