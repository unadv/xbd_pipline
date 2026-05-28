import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "presentations"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "group_meeting_stage1_stage2_stage3_20260527_v2.pptx"
ANNOT_DIR = ROOT / "docs" / "assets" / "ppt_group_meeting_20260527"
ANNOT_DIR.mkdir(parents=True, exist_ok=True)


W, H = Inches(13.333), Inches(7.5)
BG = RGBColor(248, 250, 252)
NAVY = RGBColor(20, 45, 75)
BLUE = RGBColor(37, 99, 235)
RED = RGBColor(220, 38, 38)
GREEN = RGBColor(22, 163, 74)
GRAY = RGBColor(71, 85, 105)
LIGHT = RGBColor(226, 232, 240)
WHITE = RGBColor(255, 255, 255)


def set_font(run, size=18, bold=False, color=RGBColor(15, 23, 42)):
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_bg(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG


def add_title(slide, title, subtitle=None):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.55))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    set_font(r, 23, True, NAVY)
    if subtitle:
        box2 = slide.shapes.add_textbox(Inches(0.58), Inches(0.86), Inches(12.0), Inches(0.28))
        tf2 = box2.text_frame
        tf2.clear()
        p2 = tf2.paragraphs[0]
        r2 = p2.add_run()
        r2.text = subtitle
        set_font(r2, 10.5, False, GRAY)
    line = slide.shapes.add_shape(1, Inches(0.55), Inches(1.14), Inches(12.2), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = LIGHT
    line.line.color.rgb = LIGHT


def add_footer(slide, page):
    box = slide.shapes.add_textbox(Inches(11.7), Inches(7.03), Inches(1.0), Inches(0.25))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(page)
    set_font(r, 9, False, GRAY)


def add_bullets(slide, items, x, y, w, h, font_size=16, color=RGBColor(15, 23, 42)):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.space_after = Pt(7)
        p.font.name = "Microsoft YaHei"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
    return box


def add_label(slide, text, x, y, w, h, size=13, bold=True, color=NAVY):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    set_font(r, size, bold, color)
    return box


def add_table(slide, rows, cols, data, x, y, w, h, header=True, font_size=10.5):
    table = slide.shapes.add_table(rows, cols, x, y, w, h).table
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = str(data[r][c])
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            fill = NAVY if (header and r == 0) else WHITE
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for run in p.runs:
                    set_font(run, font_size, header and r == 0, WHITE if (header and r == 0) else RGBColor(15, 23, 42))
    return table


def add_image(slide, rel_path, x, y, w=None, h=None):
    path = ROOT / rel_path
    if not path.exists():
        add_label(slide, f"缺少图片：{rel_path}", x, y, w or Inches(5), h or Inches(1), 11, False, RED)
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    if w is None and h is None:
        w = Inches(5)
    if w is None:
        w = h * iw / ih
    if h is None:
        h = w * ih / iw
    # fit into box while preserving aspect
    bw, bh = w, h
    scale = min(bw / iw, bh / ih)
    nw, nh = iw * scale, ih * scale
    px = x + (bw - nw) / 2
    py = y + (bh - nh) / 2
    return slide.shapes.add_picture(str(path), px, py, nw, nh)


def make_visual_crop(src_rel, out_name, columns=5, generated_cols=(3,), generated_labels=None, rows=4, row_h=None):
    """Create a larger top-k-sample crop and mark generated columns.

    Contact sheets in this project are tall 8-sample panels. Cropping to 4 rows
    makes the result readable on slides while preserving the original columns.
    generated_cols are 1-based column indices.
    """
    src = ROOT / src_rel
    out = ANNOT_DIR / out_name
    if not src.exists():
        return src_rel
    im = Image.open(src).convert("RGB")
    w, h = im.size
    col_w = w / columns
    if row_h is None:
        row_h = 256 if w <= 1350 else 320
    header_h = max(110, min(180, h - row_h * 8))
    crop_h = min(h, int(header_h + rows * row_h + 40))
    canvas = im.crop((0, 0, w, crop_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 30)
        font_small = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = None
        font_small = None

    colors = [(220, 38, 38), (37, 99, 235)]
    if generated_labels is None:
        generated_labels = ["generated" if len(generated_cols) == 1 else f"generated {i + 1}" for i in range(len(generated_cols))]
    for i, col in enumerate(generated_cols):
        x0 = int((col - 1) * col_w) + 8
        x1 = int(col * col_w) - 8
        y0 = max(6, int(header_h * 0.35))
        y1 = crop_h - 8
        color = colors[i % len(colors)]
        for t in range(8):
            draw.rectangle((x0 - t, y0 - t, x1 + t, y1 + t), outline=color)
        label = generated_labels[i]
        tw = draw.textlength(label, font=font_small)
        draw.rectangle((x0, y0, x0 + int(tw) + 18, y0 + 34), fill=color)
        draw.text((x0 + 9, y0 + 5), label, fill=(255, 255, 255), font=font_small)

    canvas.save(out)
    return str(out.relative_to(ROOT))


def prepare_annotated_visuals():
    return {
        "stage1_spacenet2": make_visual_crop(
            "docs/assets/stage1_lora_rank32_vs_rank64_val1000/visuals_checkpoint20000/spacenet2_rank32_rank64_8samples.png",
            "stage1_spacenet2_rank32_rank64_generated_marked_4samples.png",
            columns=5,
            generated_cols=(3, 4),
            generated_labels=("rank32 generated", "rank64 generated"),
            rows=4,
            row_h=256,
        ),
        "stage1_inria": make_visual_crop(
            "docs/assets/stage1_lora_rank32_vs_rank64_val1000/visuals_checkpoint20000/inria_rank32_rank64_8samples.png",
            "stage1_inria_rank32_rank64_generated_marked_4samples.png",
            columns=5,
            generated_cols=(3, 4),
            generated_labels=("rank32 generated", "rank64 generated"),
            rows=4,
            row_h=256,
        ),
        "stage1_whu": make_visual_crop(
            "docs/assets/stage1_lora_rank32_vs_rank64_val1000/visuals_checkpoint20000/whu_rank32_rank64_8samples.png",
            "stage1_whu_rank32_rank64_generated_marked_4samples.png",
            columns=5,
            generated_cols=(3, 4),
            generated_labels=("rank32 generated", "rank64 generated"),
            rows=4,
            row_h=256,
        ),
        "stage2_minor": make_visual_crop(
            "docs/assets/stage2_lora32_xbd_ebd_final_val1000_fullmetrics/minor_8samples_contact_sheet.png",
            "stage2_minor_generated_marked_4samples.png",
            columns=5,
            generated_cols=(4,),
            generated_labels=("generated",),
            rows=4,
            row_h=320,
        ),
        "stage2_major": make_visual_crop(
            "docs/assets/stage2_lora32_xbd_ebd_final_val1000_fullmetrics/major_8samples_contact_sheet.png",
            "stage2_major_generated_marked_4samples.png",
            columns=5,
            generated_cols=(4,),
            generated_labels=("generated",),
            rows=4,
            row_h=320,
        ),
        "stage2_destroyed": make_visual_crop(
            "docs/assets/stage2_lora32_xbd_ebd_final_val1000_fullmetrics/destroyed_8samples_contact_sheet.png",
            "stage2_destroyed_generated_marked_4samples.png",
            columns=5,
            generated_cols=(4,),
            generated_labels=("generated",),
            rows=4,
            row_h=320,
        ),
    }


def _load_font(size, bold=False):
    names = ["msyhbd.ttc", "msyh.ttc", "arialbd.ttf" if bold else "arial.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return None


def _mask_bbox(mask, pad=90):
    w, h = mask.size
    binary = mask.point(lambda v: 255 if v > 0 else 0)
    raw_box = binary.getbbox()
    hist = binary.histogram()
    pixels = hist[255]
    if raw_box is None:
        return (0, 0, w, h), 0
    rx0, ry0, rx1, ry1 = raw_box
    x0, x1 = max(0, rx0 - pad), min(w, rx1 + pad)
    y0, y1 = max(0, ry0 - pad), min(h, ry1 + pad)
    side = max(x1 - x0, y1 - y0, 220)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = max(0, min(h - side, cy - side // 2))
    return (int(x0), int(y0), int(x0 + side), int(y0 + side)), pixels


def _fit_square(im, size=420):
    return im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def _mask_overlay(base, mask, alpha=0.45):
    base = base.convert("RGB")
    red = Image.new("RGB", base.size, (255, 50, 50))
    m = mask.convert("L").point(lambda v: int(v * alpha))
    return Image.composite(red, base, m)


def _masked_image(base, mask):
    base = base.convert("RGB")
    # Make the inpainted region visually unambiguous in presentation panels.
    blocked = Image.new("RGB", base.size, (35, 35, 35))
    return Image.composite(blocked, base, mask.convert("L"))


def _draw_mask_box(draw, box, scale, offset_x, offset_y, color=(250, 204, 21), width=6):
    x0, y0, x1, y1 = box
    rect = (
        offset_x + int(x0 * scale),
        offset_y + int(y0 * scale),
        offset_x + int(x1 * scale),
        offset_y + int(y1 * scale),
    )
    for t in range(width):
        draw.rectangle((rect[0] - t, rect[1] - t, rect[2] + t, rect[3] + t), outline=color)


def make_stage2_large_mask_panels(max_per_level=3):
    """Create readable one-sample Stage2 panels selected by largest mask area."""
    idx = ROOT / "results/evaluation/xbd_ebd_balanced_min256_damage_prompt_stage1_lora_rank32_lr6e-7_12000steps_final_val1000_fullmetrics/eval_index.jsonl"
    if not idx.exists():
        return []
    rows = []
    for line in idx.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mask_path = ROOT / row["mask"]
        if not mask_path.exists():
            continue
        mask = Image.open(mask_path).convert("L")
        bbox, pixels = _mask_bbox(mask, pad=90)
        row["_mask_pixels"] = pixels
        row["_bbox"] = bbox
        rows.append(row)

    selected = []
    for level in ["minor", "major", "destroyed"]:
        items = [r for r in rows if r.get("damage_level") == level]
        items.sort(key=lambda r: r["_mask_pixels"], reverse=True)
        selected.extend(items[:max_per_level])

    out_paths = []
    tile = 390
    margin = 42
    label_h = 48
    gap = 20
    cols = ["pre", "masked input", "generated", "target"]
    font_title = _load_font(34, True)
    font = _load_font(24, False)
    font_small = _load_font(20, False)
    for i, row in enumerate(selected, 1):
        level = row.get("damage_level", "unknown")
        sample_id = row.get("sample_id", "sample")
        stem = f"{i:02d}_{level}_{sample_id}".replace("/", "_").replace("\\", "_")
        out = ANNOT_DIR / f"stage2_large_mask_{stem}.png"

        pre = Image.open(ROOT / row["condition_image"]).convert("RGB")
        target = Image.open(ROOT / row["target_image"]).convert("RGB")
        mask = Image.open(ROOT / row["mask"]).convert("L")
        gen = Image.open(ROOT / row["generated_image"]).convert("RGB").resize(pre.size, Image.Resampling.LANCZOS)
        masked = _masked_image(pre, mask)
        full_imgs = [pre, masked, gen, target]

        bbox = tuple(row["_bbox"])
        crop_imgs = []
        for im in full_imgs:
            crop_imgs.append(im.crop(bbox))

        width = margin * 2 + len(cols) * tile + (len(cols) - 1) * gap
        height = 2 * tile + 2 * label_h + margin * 2 + 86
        canvas = Image.new("RGB", (width, height), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        title = f"{level.upper()}  |  {sample_id}  |  mask pixels: {row['_mask_pixels']}"
        draw.text((margin, 18), title, fill=(15, 23, 42), font=font_title)
        draw.text((margin, 58), "Top: full image with mask box    Bottom: zoomed mask region    Red frame: generated result", fill=(71, 85, 105), font=font_small)

        y_label1 = 100
        y_full = y_label1 + label_h
        y_label2 = y_full + tile + 30
        y_zoom = y_label2 + label_h
        for c, name in enumerate(cols):
            x = margin + c * (tile + gap)
            draw.text((x, y_label1 + 8), name, fill=(20, 45, 75), font=font)
            img = _fit_square(full_imgs[c], tile)
            canvas.paste(img, (x, y_full))
            _draw_mask_box(draw, bbox, tile / pre.size[0], x, y_full)

            draw.text((x, y_label2 + 8), f"{name} zoom", fill=(20, 45, 75), font=font)
            z = _fit_square(crop_imgs[c], tile)
            canvas.paste(z, (x, y_zoom))
            if name == "generated":
                for t in range(9):
                    draw.rectangle((x - t, y_full - t, x + tile + t, y_full + tile + t), outline=(220, 38, 38))
                    draw.rectangle((x - t, y_zoom - t, x + tile + t, y_zoom + tile + t), outline=(220, 38, 38))

        canvas.save(out)
        out_paths.append((level, sample_id, str(out.relative_to(ROOT))))
    return out_paths


def add_card(slide, x, y, w, h, title, body, accent=BLUE):
    shape = slide.shapes.add_shape(1, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = LIGHT
    bar = slide.shapes.add_shape(1, x, y, Inches(0.08), h)
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.color.rgb = accent
    add_label(slide, title, x + Inches(0.18), y + Inches(0.12), w - Inches(0.28), Inches(0.28), 13, True, NAVY)
    add_bullets(slide, body, x + Inches(0.18), y + Inches(0.48), w - Inches(0.28), h - Inches(0.55), 11.5, GRAY)


def main():
    visuals = prepare_annotated_visuals()
    stage2_large_panels = make_stage2_large_mask_panels(max_per_level=3)
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    blank = prs.slide_layouts[6]
    page = 1

    def slide(title=None, subtitle=None):
        nonlocal page
        s = prs.slides.add_slide(blank)
        add_bg(s)
        if title:
            add_title(s, title, subtitle)
        add_footer(s, page)
        page += 1
        return s

    # 1
    s = slide()
    add_label(s, "面向灾害损毁评估的遥感图像生成增强实验", Inches(0.75), Inches(1.0), Inches(11.8), Inches(0.75), 30, True, NAVY)
    add_label(s, "Stage1 建筑补全预训练 · Stage2 损毁生成微调 · Stage3 下游验证", Inches(0.78), Inches(1.85), Inches(11.8), Inches(0.35), 16, False, GRAY)
    add_card(s, Inches(0.9), Inches(3.0), Inches(3.6), Inches(1.55), "Stage1", ["多源建筑 inpainting", "学习遥感建筑补全先验"], BLUE)
    add_card(s, Inches(4.85), Inches(3.0), Inches(3.6), Inches(1.55), "Stage2", ["xBD + EBD 损毁生成", "按 damage prompt 控制等级"], RED)
    add_card(s, Inches(8.8), Inches(3.0), Inches(3.6), Inches(1.55), "Stage3", ["ChangeOS 小样本微调", "验证合成样本是否有效"], GREEN)
    add_label(s, "组会汇报 · 2026-05-27", Inches(0.82), Inches(6.45), Inches(5), Inches(0.35), 12, False, GRAY)

    # 2
    s = slide("研究路线", "从生成模型预训练到下游损毁评估验证")
    add_table(s, 4, 5, [
        ["阶段", "输入", "监督信号", "模型/训练", "输出"],
        ["Stage1", "遥感 RGB + 建筑 mask", "原图建筑区域", "SD Inpainting + LoRA", "建筑补全先验"],
        ["Stage2", "灾前图 + 损毁 mask + prompt", "灾后图建筑区域", "Stage1 LoRA 继续微调", "可控损毁生成"],
        ["Stage3", "灾前/灾后图", "xBD 损毁标签", "ChangeOS R50 微调", "定位 F1 / 损毁 F1"],
    ], Inches(0.65), Inches(1.65), Inches(12.0), Inches(2.0), font_size=11)
    add_bullets(s, [
        "核心问题：合成灾后图像是否能作为小样本损毁评估的数据增强？",
        "当前验证方式：真实 600 张 vs 真实 600 张 + 合成 600 张，在同一 test300 上比较。",
        "阶段性发现：生成模型能学习一定视觉补全，但直接加入下游训练尚未带来收益。"
    ], Inches(0.9), Inches(4.25), Inches(11.8), Inches(1.5), 17)

    # 3
    s = slide("数据集整理", "data_store 已按阶段组织，避免原始数据、处理数据和预览混放")
    add_table(s, 7, 5, [
        ["阶段", "数据集", "用途", "处理样本", "当前状态"],
        ["Stage1", "SpaceNet2", "建筑补全", "8518", "available"],
        ["Stage1", "INRIA", "建筑补全", "10678", "available"],
        ["Stage1", "WHU Building", "建筑补全", "约 5560", "in mix"],
        ["Stage2", "xBD", "灾损生成", "6533", "available"],
        ["Stage2", "EBD", "灾损生成", "8854", "available"],
        ["Stage3", "xBD/xView2", "下游评估", "600/300/300", "few-shot pack"],
    ], Inches(0.65), Inches(1.55), Inches(12.0), Inches(3.3), font_size=10.8)
    add_bullets(s, [
        "Stage1 主训练使用 SpaceNet2 + INRIA + WHU 的 balanced2500：总 7500 张。",
        "Stage2 使用 xBD + EBD，按 minor / major / destroyed 均衡抽样并筛掉过小 mask。",
        "Stage3 使用 ChangeOS 所需 xView2 目录格式，真实样本与合成样本分开打包。"
    ], Inches(0.8), Inches(5.25), Inches(11.9), Inches(1.05), 14)

    # 4
    s = slide("Stage1：建筑补全预训练设置", "目标是学习遥感建筑区域的 inpainting 先验")
    add_table(s, 8, 2, [
        ["项目", "设置"],
        ["base model", "Stable Diffusion Inpainting"],
        ["训练模式", "LoRA rank32 / rank64 对比"],
        ["训练数据", "SpaceNet2 + INRIA + WHU balanced2500，共 7500 张"],
        ["分辨率", "512"],
        ["batch / grad accum", "1 / 4，等效 batch = 4"],
        ["训练步数", "24000 steps，约 12.8 epoch-equivalent"],
        ["主评估", "val1000，补齐 LPIPS / FID / KID / CMMD"],
    ], Inches(0.75), Inches(1.45), Inches(5.7), Inches(4.2), font_size=12)
    add_image(s, "docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/visuals_checkpoint20000/spacenet2_8samples_contact_sheet.png", Inches(6.75), Inches(1.4), Inches(5.8), Inches(4.6))
    add_label(s, "可视化列：condition / mask / generated / target", Inches(6.8), Inches(6.1), Inches(5.6), Inches(0.3), 10.5, False, GRAY)

    # 5
    s = slide("Stage1：指标收敛曲线", "rank32 val1000 full metrics")
    add_image(s, "docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/metric_convergence_curves.png", Inches(0.65), Inches(1.35), Inches(12.0), Inches(5.45))

    # 6
    s = slide("Stage1：Rank32 vs Rank64 对比", "两者主指标接近，rank64 未形成稳定优势")
    add_image(s, "docs/assets/stage1_lora_rank32_vs_rank64_val1000/rank32_rank64_metric_overlay.png", Inches(0.65), Inches(1.35), Inches(6.2), Inches(4.7))
    add_table(s, 7, 4, [
        ["指标", "趋势", "Rank32", "Rank64"],
        ["mask PSNR", "高好", "15.6388", "15.6351"],
        ["mask SSIM", "高好", "0.8346", "0.8338"],
        ["crop LPIPS", "低好", "0.1383", "0.1378"],
        ["crop FID", "低好", "25.5169", "25.1690"],
        ["crop KID", "低好", "0.000925", "0.001060"],
        ["crop CMMD", "低好", "0.001540", "0.001702"],
    ], Inches(7.05), Inches(1.55), Inches(5.65), Inches(2.85), font_size=10.5)
    add_bullets(s, [
        "两组综合最优点均在 checkpoint-20000。",
        "rank64 在 LPIPS/FID 上略好，但 PSNR/SSIM/KID/CMMD 没有优势。",
        "当前推荐 Stage1 主模型：LoRA rank32 checkpoint-20000。"
    ], Inches(7.18), Inches(4.75), Inches(5.25), Inches(1.45), 13)

    # 7
    s = slide("Stage1：SpaceNet2 可视化", "红/蓝框为 rank32 / rank64 生成结果列")
    add_image(s, visuals["stage1_spacenet2"], Inches(0.65), Inches(1.25), Inches(12.0), Inches(5.65))

    # 8
    s = slide("Stage1：INRIA 可视化", "红/蓝框为 rank32 / rank64 生成结果列")
    add_image(s, visuals["stage1_inria"], Inches(0.65), Inches(1.25), Inches(12.0), Inches(5.65))

    # 9
    s = slide("Stage1：WHU Building 可视化", "红/蓝框为 rank32 / rank64 生成结果列")
    add_image(s, visuals["stage1_whu"], Inches(0.65), Inches(1.25), Inches(12.0), Inches(5.65))

    # 10
    s = slide("Stage2：损毁生成训练设置", "在 Stage1 LoRA32 基础上继续学习灾后建筑状态")
    add_table(s, 9, 2, [
        ["项目", "设置"],
        ["初始化", "Stage1 rank32 checkpoint-20000"],
        ["数据", "xBD + EBD balanced"],
        ["等级", "minor / major / destroyed"],
        ["训练样本", "5044：xBD 2494，EBD 2550"],
        ["等级分布", "minor 1700，major 1665，destroyed 1679"],
        ["prompt", "damage prompt 控制损毁等级"],
        ["学习率", "6e-7，约为 Stage1 的 1/100"],
        ["训练步数", "12000 steps，约 9.5 epoch-equivalent"],
    ], Inches(0.75), Inches(1.35), Inches(6.1), Inches(4.65), font_size=11.3)
    add_bullets(s, [
        "输入：灾前图 + 损毁建筑 mask + 等级 prompt。",
        "目标：生成与指定损毁等级一致的灾后建筑区域。",
        "mask 面积筛选：min_mask_pixels >= 256，减少过小目标带来的噪声。"
    ], Inches(7.15), Inches(1.55), Inches(5.35), Inches(2.0), 15)
    add_card(s, Inches(7.15), Inches(4.05), Inches(5.15), Inches(1.35), "关键观察", ["小学习率训练稳定，但后期指标回落。", "checkpoint-4000 附近是较好的阶段性点。"], RED)

    # 11
    s = slide("Stage2：边训边评估曲线", "hold180：每 1000 step 一个评估点")
    add_image(s, "docs/assets/stage2_lora32_xbd_ebd_hold180_from1000/metric_convergence_curves_fullmetrics.png", Inches(0.65), Inches(1.25), Inches(12.0), Inches(5.5))
    add_label(s, "4000 step 后像素指标和分布指标均没有继续稳定提升，说明后期可能过拟合或学习到偏差。", Inches(0.85), Inches(6.78), Inches(11.8), Inches(0.3), 11.5, False, GRAY)

    # 12
    s = slide("Stage2：val1000 指标结果", "最终权重在正式 val1000 上补齐 full metrics")
    add_table(s, 8, 4, [
        ["指标", "数值", "趋势", "说明"],
        ["mask PSNR", "13.6065", "高好", "mask 区域像素相似"],
        ["mask SSIM", "0.7830", "高好", "结构相似"],
        ["mask LPIPS", "0.0318", "低好", "mask 感知差异"],
        ["crop LPIPS", "0.4327", "低好", "建筑局部感知质量"],
        ["crop FID", "75.7796", "低好", "局部分布质量"],
        ["crop CMMD", "0.0113", "低好", "局部分布距离"],
        ["global FID", "84.5151", "低好", "整图分布质量"],
    ], Inches(0.7), Inches(1.35), Inches(6.1), Inches(4.25), font_size=10.4)
    add_table(s, 5, 6, [
        ["level", "n", "mask PSNR", "mask SSIM", "mask L1", "crop LPIPS"],
        ["destroyed", "334", "14.2442", "0.7807", "0.1724", "0.4288"],
        ["major", "333", "13.2090", "0.7896", "0.1891", "0.4383"],
        ["minor", "333", "13.3644", "0.7788", "0.1883", "0.4311"],
        ["overall", "1000", "13.6065", "0.7830", "0.1833", "0.4327"],
    ], Inches(7.05), Inches(1.35), Inches(5.55), Inches(2.55), font_size=10.0)
    add_bullets(s, [
        "crop FID/CMMD 没有超过 condition baseline，说明模型还未稳定学会灾损分布迁移。",
        "destroyed 的像素重建指标相对好，但 minor/major 的等级边界仍不够清晰。"
    ], Inches(7.2), Inches(4.35), Inches(5.2), Inches(1.3), 13)

    # 13+
    for level, sample_id, rel in stage2_large_panels:
        s = slide(f"Stage2：{level} 大掩码生成示例", sample_id)
        add_image(s, rel, Inches(0.28), Inches(1.22), Inches(12.78), Inches(5.78))

    # 16+
    s = slide("Stage3：下游小样本验证", "用 ChangeOS 检验合成样本是否真正提升损毁评估")
    add_table(s, 7, 2, [
        ["项目", "设置"],
        ["模型", "ChangeOS R50"],
        ["初始化", "官方 xBD/xView2 pretrained checkpoint"],
        ["训练对比", "real-only vs real+synth 1:1"],
        ["训练样本", "600 真实；合成组额外 600 合成"],
        ["验证/测试", "val300 / test300"],
        ["训练步数", "2000 steps，500 step 间隔评估"],
    ], Inches(0.75), Inches(1.45), Inches(5.7), Inches(3.55), font_size=11.7)
    add_image(s, "results/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527/figures/stage3_changeos_600_val_curves.png", Inches(6.75), Inches(1.35), Inches(5.8), Inches(4.4))
    add_label(s, "两组在 2000 step 均取得当前验证集最优，但 real+synth 低于 real-only。", Inches(6.9), Inches(6.0), Inches(5.5), Inches(0.45), 11.5, False, GRAY)

    # 17
    s = slide("Stage3：真实数据 vs 合成增强结果", "合成样本 1:1 加入后未提升下游损毁评估")
    add_table(s, 4, 7, [
        ["训练设置", "真实样本", "合成样本", "LocF1", "DamF1", "FinalF1", "相对变化"],
        ["real-only", "600", "0", "0.8547", "0.5942", "0.6724", "baseline"],
        ["real+synth 1:1", "600", "600", "0.8445", "0.4983", "0.6022", "-0.0702"],
        ["差值", "-", "-", "-0.0102", "-0.0959", "-0.0702", "下降"],
    ], Inches(0.7), Inches(1.35), Inches(12.0), Inches(1.75), font_size=11.2)
    add_table(s, 3, 5, [
        ["训练设置", "non F1", "minor F1", "major F1", "destroyed F1"],
        ["real-only", "0.9039", "0.3479", "0.7120", "0.7430"],
        ["real+synth 1:1", "0.9048", "0.2448", "0.6908", "0.7194"],
    ], Inches(1.25), Inches(3.55), Inches(10.9), Inches(1.35), font_size=11.5)
    add_bullets(s, [
        "定位性能变化较小，主要问题在损毁等级分类。",
        "minor 类下降最明显，说明合成样本可能模糊了轻微损毁的判别边界。",
        "当前不能直接证明 Stage2 合成图可作为有效增强，需要先筛选质量与做比例消融。"
    ], Inches(1.0), Inches(5.35), Inches(11.3), Inches(1.1), 14)

    # 18
    s = slide("阶段性结论", "目前最重要的判断")
    add_card(s, Inches(0.75), Inches(1.4), Inches(3.85), Inches(2.0), "Stage1", [
        "rank32 与 rank64 主指标接近。",
        "rank32 更稳定，推荐 checkpoint-20000。"
    ], BLUE)
    add_card(s, Inches(4.75), Inches(1.4), Inches(3.85), Inches(2.0), "Stage2", [
        "damage prompt 训练可跑通。",
        "4000 step 附近较好，继续到 12000 未带来稳定收益。"
    ], RED)
    add_card(s, Inches(8.75), Inches(1.4), Inches(3.85), Inches(2.0), "Stage3", [
        "真实 600 张优于真实+合成 1:1。",
        "合成数据主要拉低损毁等级分类。"
    ], GREEN)
    add_bullets(s, [
        "当前论文主线可以写成：构建阶段式生成增强框架，并通过下游实验发现合成数据质量和比例是关键瓶颈。",
        "负结果有价值：直接扩大合成样本并不一定提升小样本损毁评估，需要质量筛选与类别约束。"
    ], Inches(1.0), Inches(4.25), Inches(11.2), Inches(1.25), 16)

    # 19
    s = slide("下一步计划", "优先解决“合成样本为什么没有帮上忙”")
    add_table(s, 5, 4, [
        ["方向", "具体实验", "目的", "优先级"],
        ["合成比例消融", "real:synth = 1:0.25 / 1:0.5", "确认是否 1:1 噪声过强", "高"],
        ["样本质量筛选", "去掉小 mask / 弱变化 / prompt 不匹配", "降低标签噪声", "高"],
        ["Stage2 checkpoint 选择", "用 checkpoint-4000 作为主生成器", "避免 12000 后期退化", "高"],
        ["下游训练延长", "real-only 与筛选 synth 训练到 4000 step", "确认是否未收敛", "中"],
    ], Inches(0.7), Inches(1.45), Inches(12.0), Inches(2.8), font_size=11.2)
    add_bullets(s, [
        "组会建议讨论点：Stage2 的评价指标是否足够反映“损毁等级可控性”？",
        "后续可以加入 damage classifier 或 ChangeOS 反馈评分，对生成样本进行自动筛选。",
        "论文实验表达：保留 Stage1/Stage2 完整训练，Stage3 作为生成增强有效性的下游检验。"
    ], Inches(0.9), Inches(4.85), Inches(11.7), Inches(1.25), 15)

    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
