#!/usr/bin/env python3

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FONT_CN = "Microsoft YaHei"
FONT_EN = "Arial"

COLOR_BG = RGBColor(248, 250, 252)
COLOR_NAVY = RGBColor(28, 52, 84)
COLOR_BLUE = RGBColor(71, 117, 171)
COLOR_BLUE_LIGHT = RGBColor(234, 242, 251)
COLOR_ORANGE = RGBColor(231, 111, 81)
COLOR_ORANGE_LIGHT = RGBColor(253, 241, 236)
COLOR_GREEN = RGBColor(42, 157, 143)
COLOR_GREEN_LIGHT = RGBColor(234, 247, 244)
COLOR_GRAY = RGBColor(90, 99, 111)
COLOR_GRAY_LIGHT = RGBColor(241, 245, 249)
COLOR_WHITE = RGBColor(255, 255, 255)
COLOR_TEXT = RGBColor(34, 40, 49)
COLOR_BORDER = RGBColor(218, 225, 234)
COLOR_MASK = RGBColor(105, 109, 125)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "results" / "figures" / "method_figure_stage2_stage3_v1.pptx"

SAMPLE_ID = "hurricane-florence_00000029"
PRE_IMAGE = ROOT / "data_store" / "test" / "images" / f"{SAMPLE_ID}_pre_disaster.png"
POST_IMAGE = ROOT / "data_store" / "test" / "images" / f"{SAMPLE_ID}_post_disaster.png"
MASK_IMAGE = ROOT / "data_store" / "test" / "masks" / f"{SAMPLE_ID}_post_disaster_rgb.png"
STAGE2_PANEL = (
    ROOT
    / "results"
    / "stage2"
    / "stage2_multilevel_v1"
    / "vis_train_only_v2"
    / "minor_damage"
    / f"{SAMPLE_ID}_post_disaster_panel.png"
)


def style_run(run, size, bold=False, color=COLOR_TEXT, font_name=FONT_CN):
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def set_text(
    shape,
    text,
    size,
    bold=False,
    color=COLOR_TEXT,
    align=PP_ALIGN.LEFT,
    vertical=MSO_ANCHOR.MIDDLE,
    margin=0.08,
    font_name=FONT_CN,
):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = vertical
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    style_run(run, size=size, bold=bold, color=color, font_name=font_name)


def add_box(slide, x, y, w, h, fill, line=COLOR_BORDER, radius=True):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(1.0)
    return shp


def add_label_pill(slide, x, y, w, h, text, fill, color=COLOR_WHITE):
    shp = add_box(slide, x, y, w, h, fill, line=fill)
    set_text(shp, text, 12, bold=True, color=color, align=PP_ALIGN.CENTER)
    return shp


def add_panel_title(slide, x, y, w, title, subtitle, accent):
    badge = add_label_pill(slide, x, y, Inches(0.34), Inches(0.28), title.split(".")[0], accent)
    title_box = slide.shapes.add_textbox(x + Inches(0.42), y - Inches(0.01), w - Inches(0.42), Inches(0.24))
    set_text(title_box, title[3:], 18, bold=True, color=COLOR_NAVY)
    sub_box = slide.shapes.add_textbox(x + Inches(0.42), y + Inches(0.24), w - Inches(0.42), Inches(0.24))
    set_text(sub_box, subtitle, 9.5, color=COLOR_GRAY, font_name=FONT_EN)
    return badge, title_box, sub_box


def add_picture_fit(slide, path, x, y, w, h, border=True):
    frame = add_box(slide, x, y, w, h, COLOR_WHITE, line=COLOR_BORDER, radius=False)
    img = Image.open(path)
    img_w, img_h = img.size
    box_ratio = w / h
    img_ratio = img_w / img_h
    if img_ratio >= box_ratio:
        draw_w = w
        draw_h = int(w / img_ratio)
        draw_x = x
        draw_y = y + int((h - draw_h) / 2)
    else:
        draw_h = h
        draw_w = int(h * img_ratio)
        draw_x = x + int((w - draw_w) / 2)
        draw_y = y
    slide.shapes.add_picture(str(path), draw_x, draw_y, width=draw_w, height=draw_h)
    if not border:
        frame.line.fill.background()
    return frame


def add_arrow(slide, x, y, w, h):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = COLOR_NAVY
    shp.line.color.rgb = COLOR_NAVY
    shp.line.width = Pt(0.5)
    return shp


def add_bullet_box(slide, x, y, w, h, lines, fill):
    shp = add_box(slide, x, y, w, h, fill, line=fill)
    tf = shp.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.09)
    tf.margin_bottom = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        run = p.add_run()
        run.text = line
        style_run(run, 10.5, color=COLOR_TEXT)
    return shp


def ensure_assets():
    missing = [p for p in [PRE_IMAGE, POST_IMAGE, MASK_IMAGE, STAGE2_PANEL] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing assets: {missing}")


def build_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_BG
    bg.line.fill.background()

    title = slide.shapes.add_textbox(Inches(0.42), Inches(0.22), Inches(7.0), Inches(0.42))
    set_text(title, "方法概览 / Method Overview", 24, bold=True, color=COLOR_NAVY)
    subtitle = slide.shapes.add_textbox(Inches(0.42), Inches(0.62), Inches(10.5), Inches(0.28))
    set_text(
        subtitle,
        "xBD few-shot subset  ->  damage-conditioned inpainting  ->  real-only vs real+synth ChangeOS validation",
        10.5,
        color=COLOR_GRAY,
        font_name=FONT_EN,
    )

    panel_y = Inches(1.05)
    panel_h = Inches(5.95)
    panel_a_x = Inches(0.38)
    panel_a_w = Inches(3.55)
    panel_b_x = Inches(4.12)
    panel_b_w = Inches(4.75)
    panel_c_x = Inches(9.06)
    panel_c_w = Inches(3.89)

    add_box(slide, panel_a_x, panel_y, panel_a_w, panel_h, COLOR_WHITE)
    add_box(slide, panel_b_x, panel_y, panel_b_w, panel_h, COLOR_WHITE)
    add_box(slide, panel_c_x, panel_y, panel_c_w, panel_h, COLOR_WHITE)

    add_panel_title(
        slide,
        panel_a_x + Inches(0.18),
        panel_y + Inches(0.18),
        panel_a_w - Inches(0.36),
        "A. 少样本真实数据构建",
        "xBD few-shot subset, prompt, and hold-out split",
        COLOR_BLUE,
    )
    add_panel_title(
        slide,
        panel_b_x + Inches(0.18),
        panel_y + Inches(0.18),
        panel_b_w - Inches(0.36),
        "B. 损毁条件 Inpainting 生成",
        "building crop + mask + prompt -> synthetic pair",
        COLOR_ORANGE,
    )
    add_panel_title(
        slide,
        panel_c_x + Inches(0.18),
        panel_y + Inches(0.18),
        panel_c_w - Inches(0.36),
        "C. Stage3 训练与评估",
        "real-only vs real+synth on real xBD test",
        COLOR_GREEN,
    )

    add_arrow(slide, Inches(3.93), Inches(3.53), Inches(0.18), Inches(0.36))
    add_arrow(slide, Inches(8.86), Inches(3.53), Inches(0.18), Inches(0.36))

    img_y = panel_y + Inches(0.92)
    img_w = Inches(0.96)
    img_h = Inches(1.28)
    gap = Inches(0.12)

    add_picture_fit(slide, PRE_IMAGE, panel_a_x + Inches(0.18), img_y, img_w, img_h)
    add_picture_fit(slide, POST_IMAGE, panel_a_x + Inches(1.26), img_y, img_w, img_h)
    add_picture_fit(slide, MASK_IMAGE, panel_a_x + Inches(2.34), img_y, img_w, img_h)

    add_label_pill(slide, panel_a_x + Inches(0.22), img_y + img_h + Inches(0.04), Inches(0.88), Inches(0.24), "pre-disaster", COLOR_BLUE)
    add_label_pill(slide, panel_a_x + Inches(1.30), img_y + img_h + Inches(0.04), Inches(0.88), Inches(0.24), "post-disaster", COLOR_BLUE)
    add_label_pill(slide, panel_a_x + Inches(2.38), img_y + img_h + Inches(0.04), Inches(0.88), Inches(0.24), "damage mask", COLOR_MASK)

    step_box = add_box(slide, panel_a_x + Inches(0.18), panel_y + Inches(2.72), panel_a_w - Inches(0.36), Inches(0.52), COLOR_BLUE_LIGHT, line=COLOR_BLUE_LIGHT)
    set_text(
        step_box,
        "xBD -> 事件分层切分 -> few-shot 采样 (1% / 5% / 10%)",
        11.5,
        bold=True,
        color=COLOR_NAVY,
        align=PP_ALIGN.CENTER,
    )

    add_bullet_box(
        slide,
        panel_a_x + Inches(0.18),
        panel_y + Inches(3.42),
        panel_a_w - Inches(0.36),
        Inches(1.58),
        [
            "训练集只保留少量真实 scene pairs: 1% / 5% / 10%",
            "验证与测试保持真实 xBD 数据不变",
            "Prompt 主干固定为 disaster_type + damage_desc",
            "这一块放进方法图, 但作为输入准备而非核心创新",
        ],
        COLOR_GRAY_LIGHT,
    )

    chip_y = panel_y + Inches(5.18)
    add_label_pill(slide, panel_a_x + Inches(0.18), chip_y, Inches(0.86), Inches(0.26), "1% = 25", COLOR_BLUE)
    add_label_pill(slide, panel_a_x + Inches(1.11), chip_y, Inches(0.92), Inches(0.26), "5% = 126", COLOR_BLUE)
    add_label_pill(slide, panel_a_x + Inches(2.10), chip_y, Inches(1.02), Inches(0.26), "10% = 252", COLOR_BLUE)

    add_picture_fit(slide, STAGE2_PANEL, panel_b_x + Inches(0.18), panel_y + Inches(0.92), panel_b_w - Inches(0.36), Inches(1.56))

    prompt_box = add_box(slide, panel_b_x + Inches(0.18), panel_y + Inches(2.68), panel_b_w - Inches(0.36), Inches(0.70), COLOR_ORANGE_LIGHT, line=COLOR_ORANGE_LIGHT)
    set_text(
        prompt_box,
        "Prompt example: high-resolution satellite image of building, after hurricane florence, minor roof damage, light debris, top-down nadir view",
        10.5,
        color=COLOR_TEXT,
        font_name=FONT_EN,
    )

    w_small = Inches(1.26)
    y_flow = panel_y + Inches(3.66)
    x1 = panel_b_x + Inches(0.26)
    x2 = x1 + w_small + Inches(0.22)
    x3 = x2 + w_small + Inches(0.22)

    b1 = add_box(slide, x1, y_flow, w_small, Inches(0.74), COLOR_GRAY_LIGHT)
    set_text(b1, "pre crop\n+ building mask", 12, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER)
    b2 = add_box(slide, x2, y_flow, w_small, Inches(0.74), COLOR_ORANGE_LIGHT)
    set_text(b2, "Stage2\ninpainting", 12, bold=True, color=COLOR_ORANGE, align=PP_ALIGN.CENTER)
    b3 = add_box(slide, x3, y_flow, w_small, Inches(0.74), COLOR_GRAY_LIGHT)
    set_text(b3, "synthetic\npost crop", 12, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER)

    add_arrow(slide, x1 + w_small + Inches(0.05), y_flow + Inches(0.20), Inches(0.14), Inches(0.28))
    add_arrow(slide, x2 + w_small + Inches(0.05), y_flow + Inches(0.20), Inches(0.14), Inches(0.28))

    out_box = add_box(slide, panel_b_x + Inches(0.26), panel_y + Inches(4.68), panel_b_w - Inches(0.52), Inches(0.78), COLOR_GREEN_LIGHT, line=COLOR_GREEN_LIGHT)
    set_text(
        out_box,
        "paste back to scene  ->  synthetic pre/post pair  ->  controllable Stage3 augmentation source",
        12,
        bold=True,
        color=COLOR_GREEN,
        align=PP_ALIGN.CENTER,
    )

    note_box = add_box(slide, panel_b_x + Inches(0.26), panel_y + Inches(5.58), panel_b_w - Inches(0.52), Inches(0.22), COLOR_WHITE, line=COLOR_WHITE)
    set_text(note_box, "核心方法块: synthetic pair generation", 10.5, bold=True, color=COLOR_ORANGE, align=PP_ALIGN.CENTER)

    set_box = add_box(slide, panel_c_x + Inches(0.18), panel_y + Inches(0.92), panel_c_w - Inches(0.36), Inches(0.74), COLOR_GRAY_LIGHT)
    set_text(set_box, "Stage3 training packs", 14, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER)

    real_box = add_box(slide, panel_c_x + Inches(0.18), panel_y + Inches(1.84), Inches(1.52), Inches(1.14), COLOR_BLUE_LIGHT)
    set_text(real_box, "real-only\nfew-shot pack", 14, bold=True, color=COLOR_BLUE, align=PP_ALIGN.CENTER)
    mix_box = add_box(slide, panel_c_x + Inches(2.02), panel_y + Inches(1.84), Inches(1.52), Inches(1.14), COLOR_ORANGE_LIGHT)
    set_text(mix_box, "real + synthetic\nmixed pack", 14, bold=True, color=COLOR_ORANGE, align=PP_ALIGN.CENTER)

    add_arrow(slide, panel_c_x + Inches(1.27), panel_y + Inches(3.06), Inches(0.18), Inches(0.30))
    add_arrow(slide, panel_c_x + Inches(3.11), panel_y + Inches(3.06), Inches(0.18), Inches(0.30))

    model_box = add_box(slide, panel_c_x + Inches(0.86), panel_y + Inches(3.38), Inches(2.18), Inches(0.92), COLOR_GREEN_LIGHT)
    set_text(model_box, "ChangeOS\n(localization + damage)", 15, bold=True, color=COLOR_GREEN, align=PP_ALIGN.CENTER)

    out1 = add_box(slide, panel_c_x + Inches(0.22), panel_y + Inches(4.52), Inches(1.46), Inches(0.82), COLOR_GRAY_LIGHT)
    set_text(out1, "localization map", 12.5, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER, font_name=FONT_EN)
    out2 = add_box(slide, panel_c_x + Inches(2.06), panel_y + Inches(4.52), Inches(1.46), Inches(0.82), COLOR_GRAY_LIGHT)
    set_text(out2, "damage map", 12.5, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER, font_name=FONT_EN)

    eval_box = add_box(slide, panel_c_x + Inches(0.18), panel_y + Inches(5.54), panel_c_w - Inches(0.36), Inches(0.28), COLOR_WHITE, line=COLOR_WHITE)
    set_text(eval_box, "evaluate on real xBD test: F1(change) / final_f1", 10.5, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER, font_name=FONT_EN)

    return slide


def main():
    ensure_assets()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    build_slide(prs)
    prs.save(str(OUTPUT_PATH))
    print(f"saved pptx: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
