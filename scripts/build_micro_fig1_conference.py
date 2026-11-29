"""One-slide, fully editable English mechanism figure for the micro proposal."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "2026-11-29" / "fig1_composable_expert_en.pptx"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = "15395D"
BLUE = "2B6CA3"
BLUE_LIGHT = "E8F1F7"
ORANGE = "B87435"
ORANGE_LIGHT = "F8EDE1"
TEAL = "247C71"
TEAL_LIGHT = "EAF4F0"
INK = "1F3041"
MUTED = "65798A"
LINE = "CBD5DD"
FAINT = "F5F7F9"
WHITE = "FFFFFF"


def color(value):
    return RGBColor.from_string(value)


deck = Presentation()
deck.slide_width = Inches(13.333)
deck.slide_height = Inches(7.5)
slide = deck.slides.add_slide(deck.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = color(WHITE)


def rect(x, y, w, h, fill=WHITE, outline=LINE, width=1.0, roundness=False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if roundness else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color(fill)
    if outline is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = color(outline)
        sh.line.width = Pt(width)
    if roundness:
        sh.adjustments[0] = 0.07
    for ref in sh._element.xpath("./p:style/a:effectRef"):
        ref.set("idx", "0")
    return sh


def text(x, y, w, h, value, size=15, hue=INK, bold=False, align=PP_ALIGN.CENTER, font="Arial"):
    sh = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = sh.text_frame
    frame.clear()
    frame.margin_left = frame.margin_right = Inches(0.02)
    frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = value
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(hue)
    return sh


def line(x1, y1, x2, y2, hue=BLUE, width=1.35, arrow=False):
    sh = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    sh.line.color.rgb = color(hue)
    sh.line.width = Pt(width)
    if arrow:
        ln = sh._element.spPr.get_or_add_ln()
        end = OxmlElement("a:tailEnd")
        end.set("type", "triangle")
        ln.append(end)
    return sh


def node(x, y, w, h, label, fill=WHITE, outline=LINE, hue=INK, size=16):
    rect(x, y, w, h, fill, outline, 1.25, True)
    text(x+0.02, y+0.02, w-0.04, h-0.04, label, size, hue, True)


def expert(x, y, title, selected=False):
    stroke = BLUE if selected else LINE
    rect(x, y, 0.97, 1.08, BLUE_LIGHT if selected else FAINT, stroke, 1.7 if selected else 0.9, True)
    text(x, y+0.08, 0.97, 0.28, title, 17, BLUE if selected else MUTED, True)
    for index in range(3):
        rect(x+0.16, y+0.42+index*0.18, 0.65, 0.10, BLUE if selected else "DCE4E9", None)


# Paper figure header.
text(0.53, 0.16, 12.3, 0.45,
     "Fig. 1. From monolithic MoE experts to a composable expert", 23, NAVY,
     True, PP_ALIGN.LEFT, "Arial")
rect(0.53, 0.74, 12.27, 0.02, NAVY, None)

# Two aligned, flat panels.
rect(0.53, 1.03, 6.10, 4.97, WHITE, LINE, 1.0)
rect(6.75, 1.03, 6.05, 4.97, WHITE, LINE, 1.0)
text(0.79, 1.18, 5.60, 0.33, "(a) Conventional MoE", 18, NAVY, True, PP_ALIGN.LEFT)
text(6.98, 1.18, 5.54, 0.33, "(b) Composable expert (ours)", 18, NAVY, True, PP_ALIGN.LEFT)
text(0.79, 1.56, 5.60, 0.26, "Select and load a complete expert", 12, MUTED, False, PP_ALIGN.LEFT)
text(6.98, 1.56, 5.54, 0.26, "A new architecture trained from scratch", 12, MUTED, False, PP_ALIGN.LEFT)
rect(0.78, 1.90, 5.62, 0.012, LINE, None)
rect(6.99, 1.90, 5.55, 0.012, LINE, None)

# Left: whole-expert routing and one complete expert bank.
node(0.82, 2.21, 0.83, 0.50, "Input x", WHITE, LINE, NAVY, 14)
node(2.04, 2.21, 1.14, 0.50, "Router", BLUE_LIGHT, BLUE, NAVY, 15)
node(3.70, 2.21, 1.40, 0.50, "Choose E3", WHITE, BLUE, NAVY, 15)
line(1.68, 2.46, 2.01, 2.46, BLUE, arrow=True)
line(3.21, 2.46, 3.67, 2.46, BLUE, arrow=True)
text(0.85, 3.00, 5.55, 0.28, "Expert bank", 15, NAVY, True)
for x, name, active in ((0.90, "E1", False), (2.20, "E2", False),
                        (3.50, "E3", True), (4.80, "E4", False)):
    expert(x, 3.40, name, active)
line(4.40, 2.72, 4.02, 3.36, BLUE, arrow=True)
line(3.98, 4.51, 3.98, 4.83, BLUE, arrow=True)
node(3.07, 4.86, 1.82, 0.48, "E3(x) → Output", BLUE_LIGHT, BLUE, NAVY, 15)
text(0.86, 5.57, 5.49, 0.27, "One selected expert, one complete set of weights", 13, MUTED)

# Right: both parameter addresses are available from the same input x.
node(7.02, 2.02, 0.75, 1.08, "x", WHITE, LINE, NAVY, 19)
node(8.24, 2.05, 1.25, 0.43, "Router A", BLUE_LIGHT, BLUE, NAVY, 14)
node(8.24, 2.67, 1.25, 0.43, "Router B", ORANGE_LIGHT, ORANGE, ORANGE, 14)
node(10.05, 2.05, 1.44, 0.43, "Select A(x)", BLUE_LIGHT, BLUE, NAVY, 14)
node(10.05, 2.67, 1.44, 0.43, "Select B(x)", ORANGE_LIGHT, ORANGE, ORANGE, 14)
line(7.80, 2.265, 8.21, 2.265, BLUE, arrow=True)
line(7.80, 2.885, 8.21, 2.885, ORANGE, arrow=True)
line(9.52, 2.265, 10.02, 2.265, BLUE, arrow=True)
line(9.52, 2.885, 10.02, 2.885, ORANGE, arrow=True)

# Computation is sequential even though both routes are known early.
text(7.00, 3.34, 5.54, 0.28, "New expert computation", 15, NAVY, True)
node(7.02, 3.86, 0.88, 0.54, "P(x)", FAINT, LINE, INK, 16)
node(8.27, 3.86, 1.02, 0.54, "Stage A", BLUE_LIGHT, BLUE, NAVY, 15)
node(9.66, 3.86, 0.83, 0.54, "Π", TEAL_LIGHT, TEAL, TEAL, 20)
node(10.83, 3.86, 1.02, 0.54, "Stage B", ORANGE_LIGHT, ORANGE, ORANGE, 15)
node(12.16, 3.86, 0.47, 0.54, "y", FAINT, LINE, INK, 18)
for x1, x2 in ((7.93, 8.24), (9.32, 9.63), (10.52, 10.80), (11.88, 12.13)):
    line(x1, 4.13, x2, 4.13, TEAL, arrow=True)
text(9.64, 4.55, 0.86, 0.25, "permutation", 11, TEAL)

# A clean two-row overlap illustration; widths do not encode timings.
text(7.01, 4.95, 5.49, 0.24, "Potential execution overlap", 13, MUTED, False, PP_ALIGN.LEFT)
rect(7.04, 5.26, 1.02, 0.30, BLUE_LIGHT, BLUE, 0.9)
rect(8.10, 5.26, 1.75, 0.30, BLUE, None)
rect(9.90, 5.26, 1.48, 0.30, ORANGE, None)
rect(8.10, 5.62, 1.75, 0.30, ORANGE_LIGHT, ORANGE, 0.9)
text(7.05, 5.27, 1.00, 0.27, "Fetch A", 11, NAVY, True)
text(8.11, 5.27, 1.73, 0.27, "Compute A", 11, WHITE, True)
text(9.91, 5.27, 1.46, 0.27, "Compute B", 11, WHITE, True)
text(8.11, 5.63, 1.73, 0.27, "Fetch B", 11, ORANGE, True)
text(10.03, 5.62, 2.23, 0.29, "same time window", 11, TEAL, True)

# Exact shorthand for the conditional computation. A and B absorb gate weights.
rect(0.53, 6.21, 12.27, 1.02, FAINT, LINE, 0.9)
rect(0.53, 6.21, 0.07, 1.02, TEAL, None)
text(0.79, 6.32, 2.18, 0.34, "New expert", 16, NAVY, True, PP_ALIGN.LEFT)
text(3.14, 6.28, 7.02, 0.43, "E(x) = Q B(x) Π A(x) P(x)", 25, INK, False,
     PP_ALIGN.CENTER, "Cambria Math")
text(2.85, 6.79, 8.31, 0.27,
     "A(x), B(x): selected parameters   •   Π: fixed channel permutation   •   P, Q: shared transforms",
     11, MUTED)

deck.save(OUTPUT)
print(OUTPUT)
