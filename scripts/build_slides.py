"""Patch reports/presentation.pptx with the live app URL and bonus sections.

Idempotent: re-running updates the existing slides and rebuilds the two bonus
slides from the report figures in reports/figures/.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "reports" / "presentation.pptx"
FIG = ROOT / "reports" / "figures"

LIVE_URL = "https://movielens-recommender-aie323-kzngcjg4u2hngyotvxshzh.streamlit.app/"
REPO = "Yousif-jox/MovieLens-Recommender-AIE323"

NAVY = RGBColor(0x1F, 0x3B, 0x5C)
TERRA = RGBColor(0xC8, 0x55, 0x3D)
BODY = RGBColor(0x22, 0x22, 0x22)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xD7, 0xE1, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

SLIDE_W = 12191695
SLIDE_H = 6858000
LEFT = 594360
RIGHT_COL = 6309360
COL_W = 5394960
RIGHT_W = 5303520


def find_slide(prs, predicate):
    for slide in prs.slides:
        if predicate(slide):
            return slide
    return None


def shape_text(slide):
    for shape in slide.shapes:
        if shape.has_text_frame:
            yield shape, shape.text_frame.text


def find_shape(slide, predicate):
    for shape in slide.shapes:
        if shape.has_text_frame and predicate(shape.text_frame.text):
            return shape
    return None


def set_single_run(shape, text, size=None, bold=None, italic=None, color=None):
    tf = shape.text_frame
    p = tf.paragraphs[0]
    for extra in list(tf.paragraphs)[1:]:
        extra._p.getparent().remove(extra._p)
    runs = p.runs
    if runs:
        run = runs[0]
        for extra in runs[1:]:
            extra._r.getparent().remove(extra._r)
    else:
        run = p.add_run()
    run.text = text
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    run.font.name = FONT
    return shape


def replace_paragraphs(shape, texts, size, color, space_before=Pt(2), space_after=Pt(8),
                       italic=False, bold=False):
    tf = shape.text_frame
    for extra in list(tf.paragraphs)[1:]:
        extra._p.getparent().remove(extra._p)
    first = tf.paragraphs[0]
    for extra in list(first.runs):
        extra._r.getparent().remove(extra._r)
    for i, text in enumerate(texts):
        p = first if i == 0 else tf.add_paragraph()
        p.space_before = space_before
        p.space_after = space_after
        run = p.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return shape


def add_text(slide, l, t, w, h, paragraphs, margins=(0, 0, 0, 0)):
    box = slide.shapes.add_textbox(Emu(l), Emu(t), Emu(w), Emu(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.SHAPE_TO_FIT_TEXT
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = (
        Emu(margins[0]), Emu(margins[1]), Emu(margins[2]), Emu(margins[3])
    )
    if isinstance(paragraphs, (str, dict)):
        paragraphs = [paragraphs]
    for i, item in enumerate(paragraphs):
        if isinstance(item, str):
            item = {"text": item}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        runs = item.get("runs") or [item]
        for ri, rspec in enumerate(runs):
            merge = dict(item)
            merge.update(rspec)
            run = p.add_run()
            run.text = merge["text"]
            run.font.name = FONT
            run.font.size = Pt(merge.get("size", 12))
            run.font.bold = merge.get("bold", False)
            run.font.italic = merge.get("italic", False)
            run.font.color.rgb = merge.get("color", BODY)
        if "align" in item and item["align"] is not None:
            p.alignment = item["align"]
        if "space_before" in item:
            p.space_before = Pt(item["space_before"])
        if "space_after" in item:
            p.space_after = Pt(item["space_after"])
    return box


def add_bar(slide):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, 109728)
    bar.fill.solid()
    bar.fill.fore_color.rgb = TERRA
    bar.line.fill.background()
    bar.shadow.inherit = False
    return bar


def add_chrome(slide, kicker, title, page_no):
    add_bar(slide)
    add_text(slide, LEFT, 347472, 10972800, 274320, {
        "text": kicker, "size": 10.5, "bold": True, "color": TERRA,
        "align": PP_ALIGN.LEFT,
    })
    add_text(slide, LEFT, 603504, 10972800, 640080, {
        "text": title, "size": 26, "bold": True, "color": NAVY,
        "align": PP_ALIGN.LEFT,
    })
    add_text(slide, LEFT, 6510528, 8229600, 228600, {
        "text": "AIE323 Data Mining - MovieLens Recommender", "size": 9, "color": GRAY,
        "align": PP_ALIGN.LEFT,
    })
    add_text(slide, 11155680, 6510528, 457200, 228600, {
        "text": str(page_no), "size": 9, "color": GRAY, "align": PP_ALIGN.RIGHT,
    })


def add_picture(slide, path, l, t, w):
    pic = slide.shapes.add_picture(str(path), Emu(l), Emu(t), width=Emu(w))
    return pic


def add_caption(slide, l, t, w, text):
    return add_text(slide, l, t, w, 457200, {
        "text": text, "size": 9.5, "italic": True, "color": GRAY,
        "align": PP_ALIGN.LEFT,
    })


def clear_slide(slide):
    for shape in list(slide.shapes):
        shape._element.getparent().remove(shape._element)


def insert_before_takeaways(prs):
    takeaways_idx = next(i for i, s in enumerate(prs.slides) if is_slide(s, "TAKEAWAYS"))
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    sldIdLst = prs.slides._sldIdLst
    sldId = list(sldIdLst)[-1]
    sldIdLst.remove(sldId)
    sldIdLst.insert(takeaways_idx, sldId)
    return slide


def is_slide(slide, needle):
    return any(needle in t for _, t in shape_text(slide))


def update_cover(prs):
    slide = list(prs.slides)[0]
    sub = find_shape(slide, lambda t: t.startswith("100,836 ratings"))
    set_single_run(
        sub,
        "100,836 ratings  |  7 models compared  |  3 audience segments  |  live app + 2 bonus tabs",
    )


def update_deployment(prs):
    slide = find_slide(prs, lambda s: is_slide(s, "The model is deployed and interactive"))
    bullets = find_shape(slide, lambda t: t.startswith("• Streamlit app runs"))
    replace_paragraphs(bullets, [
        "• Streamlit app runs the real bundle - no mock answers.",
        "• Existing user or new user (cold start: pick and rate movies).",
        "• Five algorithms, list length 5-20, CSV download.",
        "• Reason strings for item-based picks; segments and insights tabs.",
        "• Bonus tabs: AI assistant with evidence and a What-if simulator.",
    ], 12.5, BODY)
    bullets.top = Emu(1463040)
    bullets.height = Emu(3000000)

    kicker = find_shape(slide, lambda t: "PUBLIC URL" in t)
    set_single_run(kicker, "PUBLIC URL (LIVE)")

    url = find_shape(slide, lambda t: t.startswith("https://"))
    set_single_run(url, LIVE_URL, size=10.5, bold=True, color=NAVY)
    url.top = Emu(4876800)
    url.height = Emu(320040)

    note = find_shape(slide, lambda t: t.startswith("Placeholder") or t.startswith("Deployed on Streamlit"))
    set_single_run(
        note,
        f"Deployed on Streamlit Community Cloud from github.com/{REPO} "
        "(branch main, entry app/streamlit_app.py). Python 3.14 pins; no secrets required.",
        size=10.5, italic=True, color=GRAY,
    )
    note.top = Emu(5260000)
    note.height = Emu(850000)

    old_pic = next(sh for sh in slide.shapes if sh.shape_type == 13)
    old_pic._element.getparent().remove(old_pic._element)
    new_pic = add_picture(slide, FIG / "26_deployed_home.png", LEFT, 1371600, 5253070)
    add_caption(
        slide, LEFT, 6100000, 5253070,
        "Live app home: five tabs, including AI assistant and What-if.",
    )


def update_takeaways(prs):
    slide = find_slide(prs, lambda s: is_slide(s, "TAKEAWAYS"))
    bullets = find_shape(slide, lambda t: t.startswith("• A tuned popularity blend"))
    replace_paragraphs(bullets, [
        "• A tuned popularity blend is hard to beat on 610 users - the hybrid leads every ranking metric.",
        "• Accuracy and catalogue coverage pull in opposite directions; the business goal should choose the model.",
        "• Segmentation and cold-start analysis explain where the model fails and what to build next.",
        "• Bonus AI assistant and What-if tabs make the same model inspectable in the live app.",
    ], 17, WHITE, space_before=Pt(2), space_after=Pt(12))
    footer = find_shape(slide, lambda t: t.startswith("Repo:"))
    set_single_run(
        footer,
        f"Repo: github.com/{REPO}     App: movielens-recommender-aie323-kzngcjg4u2hngyotvxshzh.streamlit.app",
        size=12, color=LIGHT,
    )


def build_assistant_slide(slide, page_no):
    add_chrome(slide, "12  BONUS - SMART ASSISTANT",
               "Ask the data: evidence-based answers, not guesses", page_no)
    add_text(slide, LEFT, 1463040, COL_W, 3000000, [
        {"text": "• One question box answers about the dataset, models, segments, cold start, tuning and any user.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Ten verified questions (report Table 6); every answer is computed from the saved project artifacts at request time.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Answers carry a table when useful and an evidence caption naming the source file or model call.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Out-of-scope questions are refused instead of guessed (e.g. 'Who directed Inception?').",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Verified automatically: scripts/verify_bonus.py 18/18 checks and deployed browser run 9/9.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
    ], margins=(0, 0, 45720, 45720))

    add_text(slide, LEFT, 4750000, COL_W, 900000, {
        "text": "Every answer is recomputed from the saved bundle and metrics at request time - "
                "no external model and no memory.",
        "size": 13.5, "bold": True, "color": NAVY, "align": PP_ALIGN.LEFT,
    })

    pic1 = add_picture(slide, FIG / "22_bonus_assistant.png", RIGHT_COL, 1417320, RIGHT_W)
    cap1_t = pic1.top + pic1.height + 91440
    add_caption(
        slide, RIGHT_COL, cap1_t, RIGHT_W,
        "Deployed AI assistant: model comparison answered with the full table and an evidence caption.",
    )
    pic2_t = cap1_t + 640080
    pic2 = add_picture(slide, FIG / "23_bonus_assistant_refusal.png", RIGHT_COL, pic2_t, RIGHT_W)
    add_caption(
        slide, RIGHT_COL, pic2.top + pic2.height + 91440, RIGHT_W,
        "Out-of-scope question ('Who directed Inception?'): the assistant refuses instead of guessing.",
    )


def build_whatif_slide(slide, page_no):
    add_chrome(slide, "13  BONUS - WHAT-IF ANALYSIS",
               "What-if simulator: change the scoring inputs live", page_no)
    add_text(slide, LEFT, 1463040, COL_W, 3300000, [
        {"text": "• Baseline z(SVD) + lambda * z(popularity); modified adds gamma * z(M @ e) from six genre sliders.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Controls: popularity weight lambda 0-6, genre strength gamma 0-3, six genre sliders -1..+1, list length 5-20.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Sci-Fi night (lambda 3.0, gamma 2.5, Sci-Fi +1, Horror -1): NDCG@10 0.249 -> 0.324, Sci-Fi share 10% -> 100%.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Ignore popularity (lambda 0): mean popularity 197 -> 79, NDCG@10 0.249 -> 0.069 - popularity is hard to beat.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
        {"text": "• Identity preset reproduces the deployed hybrid exactly (10/10 overlap); scripts/verify_bonus.py 18/18 checks.",
         "size": 12.5, "color": BODY, "space_before": 2, "space_after": 8},
    ], margins=(0, 0, 45720, 45720))

    box = slide.shapes.add_textbox(Emu(LEFT), Emu(5050000), Emu(COL_W), Emu(1100000))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.SHAPE_TO_FIT_TEXT
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = "Model predictions do not establish causation."
    r2 = p.add_run()
    r2.text = (" The simulator shows how the trained scoring function re-ranks the catalogue "
               "under changed inputs, not what a real user would do.")
    for r in (r1, r2):
        r.font.name = FONT
        r.font.size = Pt(11)
        r.font.italic = True
        r.font.color.rgb = GRAY
    r1.font.bold = True

    pic = add_picture(slide, FIG / "24_bonus_whatif.png", RIGHT_COL, 1417320, RIGHT_W)
    add_caption(
        slide, RIGHT_COL, pic.top + pic.height + 91440, RIGHT_W,
        "Deployed What-if tab after the Sci-Fi night preset: 9/10 picks changed, mean popularity "
        "197 -> 133, held-out NDCG@10 0.249 -> 0.324.",
    )


def main():
    prs = Presentation(str(DECK))
    update_cover(prs)
    update_deployment(prs)
    update_takeaways(prs)

    slide_a = find_slide(prs, lambda s: is_slide(s, "BONUS - SMART ASSISTANT"))
    if slide_a is None:
        slide_a = insert_before_takeaways(prs)
    else:
        clear_slide(slide_a)
    build_assistant_slide(slide_a, 15)

    slide_b = find_slide(prs, lambda s: is_slide(s, "BONUS - WHAT-IF ANALYSIS"))
    if slide_b is None:
        slide_b = insert_before_takeaways(prs)
    else:
        clear_slide(slide_b)
    build_whatif_slide(slide_b, 16)

    prs.save(str(DECK))
    print("saved", DECK, "slides", len(prs.slides))


if __name__ == "__main__":
    main()
