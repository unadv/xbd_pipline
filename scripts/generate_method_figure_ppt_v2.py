#!/usr/bin/env python3

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "figures"
ASSET_DIR = OUT_DIR / "method_v2_assets"
PPT_PATH = OUT_DIR / "method_figure_stage2_stage3_v2.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FONT = "Arial"
FONT_CN = "Microsoft YaHei"

COLOR_BG = RGBColor(255, 255, 255)
COLOR_NAVY = RGBColor(24, 45, 79)
COLOR_BLUE = RGBColor(72, 112, 187)
COLOR_BLUE_LIGHT = RGBColor(236, 242, 251)
COLOR_ORANGE = RGBColor(230, 111, 81)
COLOR_ORANGE_LIGHT = RGBColor(252, 241, 237)
COLOR_GREEN = RGBColor(44, 149, 126)
COLOR_GREEN_LIGHT = RGBColor(236, 247, 244)
COLOR_TEXT = RGBColor(35, 43, 54)
COLOR_MUTED = RGBColor(107, 114, 128)
COLOR_BORDER = RGBColor(215, 223, 233)
COLOR_WHITE = RGBColor(255, 255, 255)
COLOR_MASK_DARK = RGBColor(48, 54, 64)

SAMPLES = {
    "santa": {
        "pre": ROOT / "data_store" / "test" / "images" / "santa-rosa-wildfire_00000089_pre_disaster.png",
        "post": ROOT / "data_store" / "test" / "images" / "santa-rosa-wildfire_00000089_post_disaster.png",
        "mask": ROOT / "data_store" / "test" / "masks" / "santa-rosa-wildfire_00000089_post_disaster_rgb.png",
        "synthetic": ROOT / "data_store" / "full" / "stage2" / "test" / "target_composite" / "santa-rosa-wildfire_00000089_post_disaster_composite.png",
        "panel": ROOT / "results" / "stage2" / "full_4000" / "base_to_full_panels" / "santa-rosa-wildfire_00000089_post_disaster_panel.png",
    },
    "michael": {
        "pre": ROOT / "data_store" / "test" / "images" / "hurricane-michael_00000197_pre_disaster.png",
        "post": ROOT / "data_store" / "test" / "images" / "hurricane-michael_00000197_post_disaster.png",
    },
    "harvey": {
        "pre": ROOT / "data_store" / "test" / "images" / "hurricane-harvey_00000096_pre_disaster.png",
        "post": ROOT / "data_store" / "test" / "images" / "hurricane-harvey_00000096_post_disaster.png",
    },
}


def ensure_inputs():
    missing = []
    for info in SAMPLES.values():
        for path in info.values():
            if not path.exists():
                missing.append(path)
    if missing:
        raise FileNotFoundError(f"missing files: {missing}")


def load_rgb(path):
    return Image.open(path).convert("RGB")


def add_border(img, border=8, color=(255, 255, 255)):
    return ImageOps.expand(img, border=border, fill=color)


def fit_image(img, size):
    canvas = Image.new("RGB", size, (255, 255, 255))
    im = img.copy()
    im.thumbnail(size, Image.Resampling.LANCZOS)
    x = (size[0] - im.size[0]) // 2
    y = (size[1] - im.size[1]) // 2
    canvas.paste(im, (x, y))
    return canvas


def make_pair_card(left_path, right_path, out_path, title=None, size=(860, 420)):
    left = fit_image(load_rgb(left_path), (size[0] // 2 - 10, size[1] - 56))
    right = fit_image(load_rgb(right_path), (size[0] // 2 - 10, size[1] - 56))
    card = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(card)
    card.paste(left, (0, 56))
    card.paste(right, (size[0] // 2 + 10, 56))
    draw.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=(220, 226, 235), width=2)
    draw.rectangle((size[0] // 2 - 5, 56, size[0] // 2 + 5, size[1]), fill=(245, 247, 250))
    if title:
        draw.text((20, 16), title, fill=(36, 52, 79))
    card.save(out_path)


def make_binary_loc(mask_path, out_path):
    arr = np.array(load_rgb(mask_path))
    damage_colors = [(12, 185, 193), (244, 137, 36), (248, 90, 64)]
    mask = np.zeros(arr.shape[:2], dtype=bool)
    for c in damage_colors:
        mask |= np.all(arr == np.array(c, dtype=np.uint8), axis=2)
    out = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    out[:, :, :] = (24, 30, 38)
    out[mask] = (255, 255, 255)
    Image.fromarray(out).save(out_path)


def make_damage_map(mask_path, out_path):
    img = load_rgb(mask_path)
    img.save(out_path)


def prepare_assets():
    ensure_inputs()
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    make_pair_card(SAMPLES["santa"]["pre"], SAMPLES["santa"]["post"], ASSET_DIR / "real_pair_santa.png")
    make_pair_card(SAMPLES["michael"]["pre"], SAMPLES["michael"]["post"], ASSET_DIR / "real_pair_michael.png")
    make_pair_card(SAMPLES["harvey"]["pre"], SAMPLES["harvey"]["post"], ASSET_DIR / "real_pair_harvey.png")
    make_pair_card(SAMPLES["santa"]["pre"], SAMPLES["santa"]["synthetic"], ASSET_DIR / "synthetic_pair_santa.png")
    make_binary_loc(SAMPLES["santa"]["mask"], ASSET_DIR / "loc_map_santa.png")
    make_damage_map(SAMPLES["santa"]["mask"], ASSET_DIR / "damage_map_santa.png")


def add_textbox(slide, x, y, w, h, text, size, bold=False, color=COLOR_TEXT, align=PP_ALIGN.LEFT, font=FONT):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_round_box(slide, x, y, w, h, fill, line=None, radius=True):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.0)
    return shp


def add_label(slide, x, y, w, h, text, fill, text_color=COLOR_WHITE):
    shp = add_round_box(slide, x, y, w, h, fill, line=fill)
    add_textbox(slide, x, y, w, h, text, 11, bold=True, color=text_color, align=PP_ALIGN.CENTER)
    return shp


def add_picture(slide, path, x, y, w, h, with_frame=True):
    if with_frame:
        add_round_box(slide, x, y, w, h, COLOR_WHITE, line=COLOR_BORDER, radius=False)
    slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def add_arrow(slide, x, y, w, h, color=COLOR_NAVY):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.color.rgb = color
    return shp


def build(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_BG
    bg.line.fill.background()

    add_textbox(
        slide,
        Inches(0.35),
        Inches(0.16),
        Inches(6.9),
        Inches(0.26),
        "Synthetic Augmentation Framework",
        19,
        bold=True,
        color=COLOR_NAVY,
    )

    add_textbox(
        slide,
        Inches(0.36),
        Inches(0.46),
        Inches(7.7),
        Inches(0.18),
        "Few-shot xBD  ->  inpainting-based synthetic pairs  ->  ChangeOS on real xBD test",
        9.6,
        color=COLOR_MUTED,
    )

    # Left: few-shot real pairs
    add_textbox(slide, Inches(0.45), Inches(0.92), Inches(2.1), Inches(0.24), "Few-shot real pairs", 14.5, bold=True, color=COLOR_NAVY)
    add_textbox(slide, Inches(0.45), Inches(1.14), Inches(2.2), Inches(0.18), "sampled from a limited xBD training pool", 9.2, color=COLOR_MUTED)

    add_picture(slide, ASSET_DIR / "real_pair_harvey.png", Inches(0.82), Inches(1.78), Inches(1.65), Inches(0.86))
    add_picture(slide, ASSET_DIR / "real_pair_michael.png", Inches(0.66), Inches(1.60), Inches(1.65), Inches(0.86))
    add_picture(slide, ASSET_DIR / "real_pair_santa.png", Inches(0.50), Inches(1.42), Inches(1.65), Inches(0.86))

    add_label(slide, Inches(0.50), Inches(2.55), Inches(0.60), Inches(0.24), "1%", COLOR_BLUE)
    add_label(slide, Inches(1.18), Inches(2.55), Inches(0.60), Inches(0.24), "5%", COLOR_BLUE)
    add_label(slide, Inches(1.86), Inches(2.55), Inches(0.68), Inches(0.24), "10%", COLOR_BLUE)

    add_textbox(slide, Inches(0.48), Inches(3.00), Inches(2.25), Inches(0.62), "Data construction is included here as an input module, not the main innovation.", 10.5, color=COLOR_TEXT, font=FONT_CN)

    add_arrow(slide, Inches(2.58), Inches(2.15), Inches(0.26), Inches(0.34))

    # Center: generation module
    add_textbox(slide, Inches(3.05), Inches(0.92), Inches(4.0), Inches(0.24), "Damage-conditioned inpainting", 14.5, bold=True, color=COLOR_NAVY)
    add_textbox(slide, Inches(3.05), Inches(1.14), Inches(3.8), Inches(0.18), "synthetic pair generation", 9.2, color=COLOR_ORANGE)

    add_picture(slide, SAMPLES["santa"]["pre"], Inches(3.06), Inches(1.55), Inches(1.42), Inches(1.42))
    add_picture(slide, SAMPLES["santa"]["mask"], Inches(4.95), Inches(1.55), Inches(1.42), Inches(1.42))
    add_picture(slide, SAMPLES["santa"]["synthetic"], Inches(6.84), Inches(1.55), Inches(1.42), Inches(1.42))
    add_label(slide, Inches(3.30), Inches(2.92), Inches(0.92), Inches(0.22), "pre-disaster", COLOR_BLUE)
    add_label(slide, Inches(5.29), Inches(2.92), Inches(0.74), Inches(0.22), "mask", RGBColor(88, 96, 105))
    add_label(slide, Inches(7.00), Inches(2.92), Inches(1.10), Inches(0.22), "synthetic post", COLOR_ORANGE)

    add_arrow(slide, Inches(4.55), Inches(2.06), Inches(0.18), Inches(0.28), color=COLOR_ORANGE)
    add_arrow(slide, Inches(6.45), Inches(2.06), Inches(0.18), Inches(0.28), color=COLOR_ORANGE)

    bubble = add_round_box(slide, Inches(4.28), Inches(1.00), Inches(3.05), Inches(0.42), COLOR_ORANGE_LIGHT, line=COLOR_ORANGE_LIGHT)
    add_textbox(
        slide,
        Inches(4.35),
        Inches(1.02),
        Inches(2.92),
        Inches(0.36),
        'Prompt: "after wildfire" + "destroyed buildings"',
        10,
        color=COLOR_TEXT,
    )

    add_picture(slide, SAMPLES["santa"]["panel"], Inches(3.18), Inches(3.42), Inches(5.02), Inches(1.25))
    add_textbox(slide, Inches(3.18), Inches(4.73), Inches(5.0), Inches(0.24), "building-level editing and scene-level paste-back", 10.5, color=COLOR_MUTED, align=PP_ALIGN.CENTER)

    add_arrow(slide, Inches(8.36), Inches(2.15), Inches(0.26), Inches(0.34))

    # Right: stage3
    add_textbox(slide, Inches(8.80), Inches(0.92), Inches(3.9), Inches(0.24), "Stage3 validation", 14.5, bold=True, color=COLOR_NAVY)
    add_textbox(slide, Inches(8.80), Inches(1.14), Inches(3.2), Inches(0.18), "real-only vs real+synth", 9.2, color=COLOR_GREEN)

    add_round_box(slide, Inches(8.82), Inches(1.54), Inches(1.72), Inches(1.65), COLOR_BLUE_LIGHT, line=COLOR_BLUE_LIGHT)
    add_round_box(slide, Inches(10.74), Inches(1.54), Inches(1.92), Inches(1.65), COLOR_ORANGE_LIGHT, line=COLOR_ORANGE_LIGHT)
    add_textbox(slide, Inches(9.18), Inches(1.62), Inches(1.0), Inches(0.20), "Real-only", 12.5, bold=True, color=COLOR_BLUE, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(11.05), Inches(1.62), Inches(1.3), Inches(0.20), "Real + Synthetic", 12.5, bold=True, color=COLOR_ORANGE, align=PP_ALIGN.CENTER)

    add_picture(slide, ASSET_DIR / "real_pair_santa.png", Inches(9.05), Inches(1.95), Inches(1.28), Inches(0.64))
    add_picture(slide, ASSET_DIR / "real_pair_santa.png", Inches(10.93), Inches(1.90), Inches(1.10), Inches(0.55))
    add_picture(slide, ASSET_DIR / "synthetic_pair_santa.png", Inches(11.20), Inches(2.24), Inches(1.10), Inches(0.55))

    add_arrow(slide, Inches(9.58), Inches(3.32), Inches(0.16), Inches(0.28), color=COLOR_GREEN)
    add_arrow(slide, Inches(11.58), Inches(3.32), Inches(0.16), Inches(0.28), color=COLOR_GREEN)

    model = add_round_box(slide, Inches(9.64), Inches(3.62), Inches(2.20), Inches(0.88), COLOR_GREEN_LIGHT, line=COLOR_GREEN_LIGHT)
    add_textbox(slide, Inches(9.72), Inches(3.72), Inches(2.05), Inches(0.18), "ChangeOS", 18, bold=True, color=COLOR_GREEN, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(9.78), Inches(4.02), Inches(1.95), Inches(0.16), "bitemporal localization + damage prediction", 9.2, color=COLOR_MUTED, align=PP_ALIGN.CENTER)

    add_picture(slide, ASSET_DIR / "loc_map_santa.png", Inches(8.96), Inches(5.14), Inches(1.45), Inches(1.45))
    add_picture(slide, ASSET_DIR / "damage_map_santa.png", Inches(10.90), Inches(5.14), Inches(1.45), Inches(1.45))
    add_textbox(slide, Inches(9.18), Inches(6.60), Inches(1.0), Inches(0.18), "Localization map", 10.5, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(11.17), Inches(6.60), Inches(0.95), Inches(0.18), "Damage map", 10.5, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(8.86), Inches(6.92), Inches(3.6), Inches(0.18), "Evaluate on real xBD test", 10, color=COLOR_MUTED, align=PP_ALIGN.CENTER)

    # Small legend
    add_textbox(slide, Inches(11.04), Inches(4.70), Inches(1.1), Inches(0.16), "minor / major / destroyed", 8.8, color=COLOR_MUTED, align=PP_ALIGN.CENTER)


def main():
    prepare_assets()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    build(prs)
    prs.save(str(PPT_PATH))
    print(f"saved pptx: {PPT_PATH}")


if __name__ == "__main__":
    main()
