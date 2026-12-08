"""Build the Part B slide deck."""

import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures", "cost_calibration_pareto.png")
OUT = os.path.join(HERE, "B_slides.pptx")

NAVY = RGBColor(15, 42, 68)
BLUE = RGBColor(47, 109, 179)
ORANGE = RGBColor(197, 90, 17)
GRAY = RGBColor(90, 90, 90)
LIGHT = RGBColor(242, 245, 249)
WHITE = RGBColor(255, 255, 255)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def add_background(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()


def add_title(slide, text, subtitle=None):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.55))
    tf = box.text_frame
    tf.text = text
    p = tf.paragraphs[0]
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.font.name = "Arial"
    if subtitle:
        box2 = slide.shapes.add_textbox(Inches(0.62), Inches(0.95), Inches(12.0), Inches(0.4))
        tf2 = box2.text_frame
        tf2.text = subtitle
        p2 = tf2.paragraphs[0]
        p2.font.size = Pt(13)
        p2.font.color.rgb = GRAY
        p2.font.name = "Arial"


def add_footer(slide, idx):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12.1), Inches(0.25))
    tf = box.text_frame
    tf.text = f"ISA407 final project  |  Part B  |  {idx}"
    p = tf.paragraphs[0]
    p.font.size = Pt(9)
    p.font.color.rgb = GRAY


def add_bullets(slide, items, left, top, width, height, size=16):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(size)
        p.font.color.rgb = NAVY
        p.font.name = "Arial"
        p.space_after = Pt(8)
        p.level = 0


def add_table(slide, data, left, top, width, height, col_widths=None, font_size=13):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = str(data[r][c])
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_size)
                p.font.name = "Arial"
                p.font.bold = r == 0
                p.font.color.rgb = WHITE if r == 0 else NAVY
                p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
    return table


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# 1. Title
slide = prs.slides.add_slide(blank)
add_background(slide)
box = slide.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.7), Inches(1.0))
tf = box.text_frame
tf.text = "Part B: Ablations, Cascade, and Cost–Calibration"
tf.paragraphs[0].font.size = Pt(34)
tf.paragraphs[0].font.bold = True
tf.paragraphs[0].font.color.rgb = NAVY
tf.paragraphs[0].font.name = "Arial"
box = slide.shapes.add_textbox(Inches(0.82), Inches(3.1), Inches(11.5), Inches(0.8))
tf = box.text_frame
tf.text = "DiNCo on TriviaQA with Qwen3-4B-Instruct-2507\nA rigorous negative/neutral result"
tf.paragraphs[0].font.size = Pt(17)
tf.paragraphs[0].font.color.rgb = GRAY
tf.paragraphs[0].font.name = "Arial"
box = slide.shapes.add_textbox(Inches(0.82), Inches(6.45), Inches(11.5), Inches(0.4))
tf = box.text_frame
tf.text = "Part B presenter  |  ISA407 final project"
tf.paragraphs[0].font.size = Pt(11)
tf.paragraphs[0].font.color.rgb = GRAY
note(slide, "Part B covers component ablations, a confidence cascade, and cost–calibration analysis. The headline is a negative result: the cheap cascade does not preserve DiNCo's calibration on a held-out test.")

# 2. Questions and protocol
slide = prs.slides.add_slide(blank)
add_background(slide)
add_title(slide, "What Part B tests", "Two questions from the V2 proposal")
add_bullets(slide, [
    "1. Which DiNCo components matter?",
    "   • number of candidates k = 1 / 3 / 4 / 5",
    "   • NLI weighting on / off",
    "2. Can a cheap cascade keep most of DiNCo's calibration gain at lower cost?",
    "   • cheap gate → only uncertain questions go to full DiNCo",
], 0.8, 1.55, 5.9, 4.6, size=15)
add_bullets(slide, [
    "Protocol",
    "• dev: TriviaQA validation, 1000 questions",
    "• test: TriviaQA train split, 1000 disjoint questions",
    "• model: Qwen3-4B-Instruct-2507 (fp16)",
    "• judge: Llama-3.1-8B-Instruct",
    "• NLI: DeBERTa-v3-base-mnli-fever-anli",
    "• ECE 15 bins, Brier, AUROC, AUPRC, selective accuracy",
], 7.0, 1.55, 5.5, 4.6, size=14)
box = slide.shapes.add_shape(1, Inches(7.0), Inches(5.85), Inches(5.4), Inches(0.75))
box.fill.solid()
box.fill.fore_color.rgb = LIGHT
box.line.fill.background()
tf = box.text_frame
tf.text = "All feature and threshold choices are made on dev. Test is evaluated once."
tf.paragraphs[0].font.size = Pt(12)
tf.paragraphs[0].font.color.rgb = ORANGE
tf.paragraphs[0].font.name = "Arial"
add_footer(slide, 2)
note(slide, "The held-out test is a disjoint sample from the training split, not the validation questions used for development. This was fixed before the test run.")

# 3. Ablation
slide = prs.slides.add_slide(blank)
add_background(slide)
add_title(slide, "NLI is the component that matters", "Development set, 1000 questions")
add_table(slide, [
    ["Candidates k", "NLI off ECE", "NLI on ECE"],
    ["1 (main only)", "0.2673", "0.2673"],
    ["3", "0.2057", "0.1366"],
    ["4", "0.2295", "0.1281"],
    ["5", "0.2426", "0.1294"],
], 0.8, 1.55, 6.1, 2.6, col_widths=[2.1, 2.0, 2.0], font_size=14)
add_bullets(slide, [
    "NLI at k=4: 0.1281 vs 0.2295 without NLI",
    "k=4 is best; k=5 adds the weakest beam candidate and slightly hurts",
    "k=1 has no candidate pairs, so the NLI switch is a no-op",
    "Dev reference: DiNCo ECE 0.131; Verbalized 0.267; SC 0.276",
], 7.15, 1.7, 5.4, 4.2, size=14)
add_footer(slide, 3)
note(slide, "The ablation shows the NLI weighting is the important component. Four candidates are enough; adding the fifth candidate does not help.")

# 4. Held-out test
slide = prs.slides.add_slide(blank)
add_background(slide)
add_title(slide, "Cheap gate ties ranking, loses calibration", "Held-out test, 1000 disjoint questions")
add_table(slide, [
    ["Method", "ECE", "Brier", "AUROC"],
    ["DiNCo (calibrated)", "0.0275", "0.1658", "0.8343"],
    ["Cheap gate", "0.0473", "0.1649", "0.8382"],
    ["Token-prob (calibrated)", "0.0422", "0.1859", "0.7958"],
], 0.8, 1.55, 6.4, 2.1, col_widths=[3.0, 1.15, 1.15, 1.1], font_size=13)
add_bullets(slide, [
    "Paired bootstrap, gate − DiNCo:",
    "• ECE +0.0218  [0.0002, 0.0419], p=0.048 → worse",
    "• Brier −0.0008  [−0.0104, 0.0090], p=0.873 → tie",
    "• AUROC +0.0037  [−0.0138, 0.0210], p=0.670 → tie",
    "NLI/SC added to the gate improve Brier/AUROC, but ECE remains worse.",
], 7.4, 1.6, 5.2, 4.5, size=14)
add_footer(slide, 4)
note(slide, "On the held-out test the gate does not beat DiNCo. It matches Brier and AUROC, but its ECE is significantly worse. The earlier development-set advantage did not survive.")

# 5. Figure
slide = prs.slides.add_slide(blank)
add_background(slide)
add_title(slide, "Cost–calibration trade-off", "Cascade escalation from 0% to 100%")
slide.shapes.add_picture(FIG, Inches(1.0), Inches(1.45), width=Inches(11.3))
box = slide.shapes.add_textbox(Inches(1.0), Inches(6.3), Inches(11.3), Inches(0.6))
tf = box.text_frame
tf.text = "Calls count generation calls only; P(true) forwards and NLI calls are extra. Full DiNCo stays the best-calibrated option."
tf.paragraphs[0].font.size = Pt(11)
tf.paragraphs[0].font.color.rgb = GRAY
tf.paragraphs[0].font.name = "Arial"
add_footer(slide, 5)
note(slide, "Escalating more questions improves ECE, but the curve does not dominate full DiNCo. The cascade is not a free lunch; the best ECE still requires full DiNCo.")

# 6. Takeaways
slide = prs.slides.add_slide(blank)
add_background(slide)
add_title(slide, "What Part B contributes", "A negative/neutral result with a clear mechanism")
add_bullets(slide, [
    "• DiNCo's unique value is calibration, not ranking.",
    "• Cheap signals can match Brier/AUROC with enough dev labels, but not ECE.",
    "• NLI/SC add ranking information; they do not close the calibration gap.",
    "• The cascade hypothesis is rejected on the held-out test.",
    "• Limitations: one model, one dataset, one judge; calls are a proxy; no latency/token measurement.",
], 0.8, 1.55, 11.7, 4.6, size=17)
box = slide.shapes.add_shape(1, Inches(0.8), Inches(6.0), Inches(11.7), Inches(0.65))
box.fill.solid()
box.fill.fore_color.rgb = ORANGE
box.line.fill.background()
tf = box.text_frame
tf.text = "Report this as a negative result; do not claim that the cheap gate replaces DiNCo."
tf.paragraphs[0].font.size = Pt(14)
tf.paragraphs[0].font.color.rgb = WHITE
tf.paragraphs[0].font.bold = True
tf.paragraphs[0].font.name = "Arial"
add_footer(slide, 6)
note(slide, "The honest conclusion is that DiNCo's calibration advantage is real and not reproduced by cheap signals. This is a useful negative result, not a failed experiment.")

prs.save(OUT)
print("saved", OUT)
