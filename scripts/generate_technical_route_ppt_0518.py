#!/usr/bin/env python3
"""Generate a longer technical-route report deck for the 2026-05-18 meeting."""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


ROOT = Path(__file__).resolve().parents[1]
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT = "Microsoft YaHei"

NAVY = RGBColor(30, 52, 78)
BLUE = RGBColor(47, 103, 151)
TEAL = RGBColor(35, 137, 132)
ORANGE = RGBColor(221, 132, 54)
RED = RGBColor(190, 72, 72)
GRAY = RGBColor(96, 103, 112)
TEXT = RGBColor(34, 39, 46)
MUTED = RGBColor(245, 247, 249)
BLUE_L = RGBColor(232, 241, 249)
TEAL_L = RGBColor(229, 245, 243)
ORANGE_L = RGBColor(252, 241, 230)
RED_L = RGBColor(250, 235, 235)
WHITE = RGBColor(255, 255, 255)


def rel(path: str) -> Path:
    return ROOT / path


def style_run(run, size=14, bold=False, color=TEXT):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def set_text(tf, lines, size=14, bold=False, color=TEXT, align=PP_ALIGN.LEFT, line_spacing=1.0):
    tf.clear()
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.line_spacing = line_spacing
        for run in p.runs:
            style_run(run, size=size, bold=bold, color=color)


def add_footer(slide, idx):
    box = slide.shapes.add_textbox(Inches(11.72), Inches(7.08), Inches(1.1), Inches(0.24))
    set_text(box.text_frame, [f"{idx:02d}"], size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def add_title(slide, title, subtitle=None):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(10.8), Inches(0.48))
    set_text(box.text_frame, [title], size=22, bold=True, color=NAVY)
    line = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0.55),
        Inches(0.88),
        Inches(2.25),
        Inches(0.055),
    )
    line.fill.solid()
    line.fill.fore_color.rgb = ORANGE
    line.line.fill.background()
    if subtitle:
        sbox = slide.shapes.add_textbox(Inches(8.8), Inches(0.34), Inches(3.9), Inches(0.28))
        set_text(sbox.text_frame, [subtitle], size=10, color=GRAY, align=PP_ALIGN.RIGHT)


def add_text(slide, left, top, width, height, lines, size=14, bold=False, color=TEXT, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.margin_left = Pt(3)
    tf.margin_right = Pt(3)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    set_text(tf, lines, size=size, bold=bold, color=color, align=align, line_spacing=1.08)
    return box


def add_bullets(slide, left, top, width, height, items, size=14, color=TEXT):
    lines = [f"• {item}" for item in items]
    return add_text(slide, left, top, width, height, lines, size=size, color=color)


def add_card(slide, left, top, width, height, title, body, fill=MUTED, border=BLUE):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = border
    shape.line.width = Pt(1.1)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Pt(10)
    tf.margin_right = Pt(10)
    tf.margin_top = Pt(8)
    tf.margin_bottom = Pt(6)
    tf.clear()
    p = tf.paragraphs[0]
    p.text = title
    p.alignment = PP_ALIGN.LEFT
    for run in p.runs:
        style_run(run, size=14, bold=True, color=border)
    p2 = tf.add_paragraph()
    p2.text = body
    p2.alignment = PP_ALIGN.LEFT
    for run in p2.runs:
        style_run(run, size=11.2, color=TEXT)
    return shape


def set_cell(cell, text, size=10.5, bold=False, color=TEXT, fill=None, align=PP_ALIGN.LEFT):
    cell.text = text
    tf = cell.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    for p in tf.paragraphs:
        p.alignment = align
        for run in p.runs:
            style_run(run, size=size, bold=bold, color=color)
    if fill:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, body_size=10.4):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), left, top, width, height)
    table = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)
    for c, h in enumerate(headers):
        set_cell(table.cell(0, c), h, size=11, bold=True, color=WHITE, fill=NAVY)
    for r, row in enumerate(rows, start=1):
        fill = WHITE if r % 2 else MUTED
        for c, value in enumerate(row):
            set_cell(table.cell(r, c), str(value), size=body_size, fill=fill)
    return table


def add_image_fit(slide, path: Path, left, top, width, height, label=None):
    path = Path(path)
    if not path.exists() or Image is None:
        ph = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, left, top, width, height)
        ph.fill.solid()
        ph.fill.fore_color.rgb = MUTED
        ph.line.color.rgb = GRAY
        msg = label or f"Missing image:\n{path}"
        set_text(ph.text_frame, [msg], size=11, color=GRAY, align=PP_ALIGN.CENTER)
        return ph
    with Image.open(path) as img:
        iw, ih = img.size
    box_ratio = width / height
    img_ratio = iw / ih
    if img_ratio >= box_ratio:
        draw_w = width
        draw_h = width / img_ratio
        draw_l = left
        draw_t = top + (height - draw_h) / 2
    else:
        draw_h = height
        draw_w = height * img_ratio
        draw_l = left + (width - draw_w) / 2
        draw_t = top
    return slide.shapes.add_picture(str(path), draw_l, draw_t, width=draw_w, height=draw_h)


def add_process(slide, x, y, labels, fills):
    w = Inches(2.45)
    h = Inches(0.94)
    gap = Inches(0.35)
    for i, label in enumerate(labels):
        left = x + i * (w + gap)
        shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, left, y, w, h)
        shape.fill.solid()
        shape.fill.fore_color.rgb = fills[i]
        shape.line.color.rgb = NAVY
        shape.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_text(shape.text_frame, label.split("\n"), size=11.4, bold=False, color=TEXT, align=PP_ALIGN.CENTER)
        if i < len(labels) - 1:
            arrow = slide.shapes.add_shape(
                MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW,
                left + w + Inches(0.07),
                y + Inches(0.27),
                Inches(0.22),
                Inches(0.32),
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = GRAY
            arrow.line.fill.background()


def add_checklist(slide, left, top, items, done_until):
    y = top
    for i, text in enumerate(items):
        fill = TEAL_L if i < done_until else MUTED
        border = TEAL if i < done_until else GRAY
        mark = "已完成" if i < done_until else "待完成"
        add_card(slide, left, y, Inches(5.7), Inches(0.54), mark, text, fill=fill, border=border)
        y += Inches(0.66)


def title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(250, 251, 252)
    add_text(slide, Inches(0.78), Inches(0.9), Inches(11.6), Inches(0.55), ["遥感建筑损毁 Inpainting 技术路线汇报"], size=28, bold=True, color=NAVY)
    add_text(slide, Inches(0.82), Inches(1.65), Inches(8.8), Inches(0.35), ["张秋爽 | 2026-05-18"], size=15, color=GRAY)
    add_card(
        slide,
        Inches(0.82),
        Inches(2.35),
        Inches(3.6),
        Inches(1.32),
        "核心任务",
        "给定灾前遥感图像和建筑区域 mask，生成灾后对应区域的合理外观。",
        fill=BLUE_L,
        border=BLUE,
    )
    add_card(
        slide,
        Inches(4.78),
        Inches(2.35),
        Inches(3.6),
        Inches(1.32),
        "当前路线",
        "先做遥感建筑域预训练，再在 xBD/EBD/BRIGHT 上做灾损修复微调。",
        fill=TEAL_L,
        border=TEAL,
    )
    add_card(
        slide,
        Inches(8.74),
        Inches(2.35),
        Inches(3.6),
        Inches(1.32),
        "本次汇报",
        "讲清楚技术路线、已完成实验、当前问题和下一阶段工作量。",
        fill=ORANGE_L,
        border=ORANGE,
    )
    add_process(
        slide,
        Inches(1.0),
        Inches(4.75),
        [
            "数据\nbuilding masks",
            "一阶段\n遥感建筑域",
            "二阶段\n灾损微调",
            "评价\nmask/crop/global",
        ],
        [BLUE_L, TEAL_L, ORANGE_L, RED_L],
    )
    return slide


def build_presentation(output: Path):
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    title_slide(prs)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "1. 本次汇报想讲清楚什么", "技术路线总览")
    add_bullets(
        slide,
        Inches(0.8),
        Inches(1.25),
        Inches(5.8),
        Inches(3.7),
        [
            "这个课题不是开放文本生成，而是遥感建筑区域的条件 inpainting。",
            "为什么需要先做遥感建筑域预训练，再做灾损修复微调。",
            "目前已经跑通哪些实验，结果说明了什么，哪些结论还不能下。",
            "接下来要把哪些数据集接入，如何形成足够工作量和论文贡献。",
        ],
        size=15,
    )
    add_card(slide, Inches(7.0), Inches(1.28), Inches(5.15), Inches(1.0), "给老师的主信息", "当前已完成 baseline 和评价系统，但结论还不够强；下一步重点是多源建筑数据预训练和灾损条件控制。", fill=BLUE_L, border=BLUE)
    add_card(slide, Inches(7.0), Inches(2.55), Inches(5.15), Inches(1.0), "不要误解的点", "自然语言 prompt 不是核心变量；核心条件是 condition image、mask 和有限 damage/category id。", fill=ORANGE_L, border=ORANGE)
    add_card(slide, Inches(7.0), Inches(3.82), Inches(5.15), Inches(1.0), "目前最缺的证据", "更大规模、更充分训练后的遥感域适配曲线，以及灾损微调是否真正优于 pre/base baseline。", fill=RED_L, border=RED)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "2. 任务定义：输入、输出和约束", "不是普通 text-to-image")
    add_table(
        slide,
        Inches(0.7),
        Inches(1.2),
        Inches(12.0),
        Inches(2.45),
        ["组成", "当前定义", "为什么重要"],
        [
            ["condition image", "灾前图像或同一张遥感图像", "保留道路、植被、邻近建筑、光照和地理上下文"],
            ["mask", "建筑 footprint / roof / 损毁建筑区域", "指定模型真正需要生成的空间区域"],
            ["target image", "原图或灾后图像", "训练监督信号"],
            ["condition id", "minor / major / destroyed 或类别编号", "比自由文本更符合本任务的有限条件控制"],
            ["prompt text", "空文本或固定模板", "可做消融，不作为主控制方式"],
        ],
        col_widths=[1.65, 4.15, 6.2],
        body_size=10.5,
    )
    add_text(slide, Inches(0.85), Inches(4.35), Inches(11.7), Inches(1.1), ["形式化描述：给定 condition image + mask + finite id，生成 target 中 mask 区域的合理外观，并尽量保持 mask 外上下文不变。"], size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "3. 为什么不能直接用通用 inpainting 权重", "问题来源")
    add_card(slide, Inches(0.75), Inches(1.25), Inches(3.75), Inches(1.35), "域差异", "通用 inpainting 多来自自然图像，遥感图像是俯视视角，纹理、尺度、边界和阴影分布都不同。", fill=BLUE_L, border=BLUE)
    add_card(slide, Inches(4.85), Inches(1.25), Inches(3.75), Inches(1.35), "监督信号弱", "xBD 中损毁建筑 mask 往往只占 1024 图像很小区域，全图训练容易被背景稀释。", fill=ORANGE_L, border=ORANGE)
    add_card(slide, Inches(8.95), Inches(1.25), Inches(3.75), Inches(1.35), "条件不足", "空文本无法表达损毁等级。只靠 pre 图和 mask，很难学习 minor/major/destroyed 的差异。", fill=RED_L, border=RED)
    add_bullets(
        slide,
        Inches(1.0),
        Inches(3.3),
        Inches(11.4),
        Inches(2.4),
        [
            "因此当前路线不是直接堆 xBD 步数，而是先扩充建筑 mask 数据做遥感建筑域适配。",
            "第二阶段再用灾损配对数据学习灾后外观，并逐步加入有限损毁等级条件。",
            "评价也不能只看全图 FID/CMMD，要重点看 mask 和 mask-centered crop。",
        ],
        size=16,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "4. 总体技术路线", "两阶段 + 分层评价")
    add_process(
        slide,
        Inches(0.72),
        Inches(1.25),
        [
            "多源建筑数据\nSpaceNet2/WHU/INRIA/Zanzibar/AIRS",
            "第一阶段\n遥感建筑域预训练",
            "灾损配对数据\nxBD/EBD/BRIGHT",
            "第二阶段\n灾损修复微调",
        ],
        [BLUE_L, TEAL_L, ORANGE_L, RED_L],
    )
    add_card(slide, Inches(0.9), Inches(3.1), Inches(3.75), Inches(1.18), "第一阶段学习什么", "屋顶纹理、建筑边界、阴影、道路和周边上下文；不学习灾损等级。", fill=TEAL_L, border=TEAL)
    add_card(slide, Inches(4.95), Inches(3.1), Inches(3.75), Inches(1.18), "第二阶段学习什么", "pre 到 post 的局部外观变化，尤其是损毁建筑区域的生成。", fill=ORANGE_L, border=ORANGE)
    add_card(slide, Inches(9.0), Inches(3.1), Inches(3.75), Inches(1.18), "如何判断有效", "固定验证集、10 个以上 checkpoint、mask/crop/global 指标和可视化共同判断。", fill=BLUE_L, border=BLUE)
    add_text(slide, Inches(0.85), Inches(5.15), Inches(11.8), Inches(0.9), ["论文贡献可以围绕：多源遥感建筑 inpainting 预训练、灾损条件修复、面向 inpainting 的分层评价体系。"], size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "当前思路：先验、工作量和条件控制", "汇报主线修订")
    add_card(
        slide,
        Inches(0.75),
        Inches(1.15),
        Inches(3.75),
        Inches(1.45),
        "为什么加第一阶段",
        "已有相关工作证明先验信息重要。通用 inpainting 权重不是遥感域，直接做 xBD 灾损微调容易信号弱、纹理学不充分。",
        fill=BLUE_L,
        border=BLUE,
    )
    add_card(
        slide,
        Inches(4.85),
        Inches(1.15),
        Inches(3.75),
        Inches(1.45),
        "如何形成工作量",
        "参考相关论文搜集建筑物数据集，按来源、城市、分辨率、mask 面积分组抽样，组合一阶段训练样本。",
        fill=TEAL_L,
        border=TEAL,
    )
    add_card(
        slide,
        Inches(8.95),
        Inches(1.15),
        Inches(3.75),
        Inches(1.45),
        "xBD 如何微调",
        "空文本控制太弱；但 VLM 式长描述可能干扰 inpainting。更合理的是空文本 baseline + 固定类别控制。",
        fill=ORANGE_L,
        border=ORANGE,
    )
    add_table(
        slide,
        Inches(0.8),
        Inches(3.25),
        Inches(11.85),
        Inches(2.6),
        ["问题", "当前判断", "对应实验"],
        [
            ["遥感纹理先验不足", "先用多源建筑 mask 数据做遥感建筑域 full UNet 微调", "SpaceNet2 baseline -> 多源 mix"],
            ["训练轮数还不够", "不只看 3000/9000，要按 epoch 继续跑到指标平台期", "5/10/20 epoch，至少 10 个评价点"],
            ["灾损条件表达弱", "不做开放文本描述，先做 minor/major/destroyed 类别控制", "empty prompt vs fixed template vs category id"],
        ],
        col_widths=[2.8, 5.0, 4.05],
        body_size=10.2,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "5. 条件控制设计", "当前不把自然语言作为主线")
    add_table(
        slide,
        Inches(0.75),
        Inches(1.18),
        Inches(12.0),
        Inches(3.3),
        ["路线", "作用", "当前态度"],
        [
            ["空文本", "建立最小 baseline，排除 prompt 干扰", "已用于 xBD full UNet baseline"],
            ["一句损毁类别文本", "例如 only minor/major/destroyed damage", "可做对照，但要警惕干扰 inpainting"],
            ["VLM 式长描述", "描述画面和损毁细节", "暂不作为主线，容易引入不可控语义噪声"],
            ["damage/category id", "把 minor/major/destroyed 变成结构化条件", "后续主线"],
            ["多类别 mask id", "建筑、道路、植被等多类别可控修复", "样本量实验和扩展方向"],
        ],
        col_widths=[2.1, 5.3, 4.6],
    )
    add_bullets(slide, Inches(0.9), Inches(5.0), Inches(11.4), Inches(1.25), [
        "目前最对齐任务背景的是有限编号条件，而不是让模型理解复杂文本。",
        "文本条件最多作为简短类别模板消融，不做 VLM 生成描述式训练。",
    ], size=16)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "6. 数据体系：第一阶段和第二阶段分工", "数据不是混在一起用")
    add_table(
        slide,
        Inches(0.65),
        Inches(1.1),
        Inches(12.25),
        Inches(4.2),
        ["阶段", "数据类型", "样本格式", "目标"],
        [
            ["Stage 1", "单时相建筑 mask 数据", "condition=原图，target=原图，mask=建筑", "让模型先学遥感建筑域纹理"],
            ["Stage 2", "灾前/灾后配对数据", "condition=pre，target=post，mask=损毁建筑", "学习灾损修复和等级差异"],
            ["Evaluation", "固定验证集/hold 集", "同一批样本跨 checkpoint 生成", "判断是否收敛、是否优于 baseline"],
            ["Future", "多类别语义 mask", "category_id=1..N", "探索多类别条件控制和样本量贡献"],
        ],
        col_widths=[1.4, 3.2, 4.0, 3.65],
        body_size=10.2,
    )
    add_text(slide, Inches(0.85), Inches(5.7), Inches(11.6), Inches(0.62), ["第一阶段不是灾损任务，但它决定了模型是否具备遥感建筑纹理和空间结构的基础能力。"], size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "7. B3-CDG 给本项目的参考", "可借鉴，但不能照搬")
    add_table(
        slide,
        Inches(0.7),
        Inches(1.15),
        Inches(12.0),
        Inches(4.1),
        ["B3-CDG 做法", "对本项目的启发", "差异"],
        [
            ["WHU/Zanzibar/INRIA/xBD 各取 2500 张", "多源建筑数据混合有价值", "它是二值建筑变化生成，不是多等级灾损修复"],
            ["4000 张训练生成器，200 epoch", "样本数不是唯一变量，每张图也要充分学习", "4000 张不是灾损配对样本"],
            ["LoRA 适配，mask dilation", "可做 LoRA/full UNet 和 dilation 消融", "当前目标要建立 full UNet 上限 baseline"],
            ["生成伪变化样本做下游", "后续可用下游灾损/变化识别验证", "目前先证明 inpainting 修复质量"],
        ],
        col_widths=[3.8, 4.2, 4.0],
        body_size=9.8,
    )
    add_text(slide, Inches(0.9), Inches(5.72), Inches(11.4), Inches(0.55), ["可借鉴的是“多源建筑数据 + 充分训练 + 下游验证”的思路；不能把它的文本 prompt 和二值变化目标直接当成本项目主线。"], size=15.2, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "8. 当前数据状态", "已接入 + 下载中")
    add_table(
        slide,
        Inches(0.65),
        Inches(1.1),
        Inches(12.2),
        Inches(4.8),
        ["数据集", "当前状态", "用途", "下一步"],
        [
            ["SpaceNet2", "已接入，8518 有效样本", "第一阶段 baseline", "作为多源 mix 的一部分"],
            ["WHU Building", "后台续传中，约 2.2G，已有 preview 样本", "高优先级建筑 mask", "完成下载后全量转换"],
            ["INRIA Aerial", "已下约 5.5G，当前 HF 429 限流", "大幅面航拍裁 patch", "等限流解除后续传，再裁 512 patch"],
            ["Zanzibar/Open Cities", "后台续传中，约 6.6G，已可低分辨率预览", "补充区域和建筑形态", "用 rasterio/GDAL 做正式切片"],
            ["xBD", "已接入 by-damage", "第二阶段灾损微调", "接入 id 条件和 v2 评价"],
            ["EBD/BRIGHT/AIRS", "待下载/接入", "扩大灾损和建筑域样本", "确定源、许可和转换脚本"],
        ],
        col_widths=[2.0, 3.0, 3.0, 4.2],
        body_size=9.7,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "9. 统一 metadata 格式", "以后训练都从 configs 走")
    add_table(
        slide,
        Inches(0.72),
        Inches(1.1),
        Inches(12.0),
        Inches(3.9),
        ["字段", "Stage 1", "Stage 2"],
        [
            ["condition_image", "原始遥感图像", "pre-disaster 图像"],
            ["target_image", "同一张原图", "post-disaster 图像"],
            ["mask", "建筑 footprint / roof mask", "损毁建筑 mask"],
            ["prompt", "固定模板或空文本", "空文本/固定模板/消融"],
            ["dataset/split", "保留来源和 split", "保留灾害、split、damage level"],
            ["condition_id", "可为空或类别 id", "minor/major/destroyed 编号"],
        ],
        col_widths=[2.4, 4.8, 4.8],
        body_size=10.5,
    )
    add_text(slide, Inches(0.9), Inches(5.55), Inches(11.3), Inches(0.65), ["核心原则：所有数据源先转换成同一 contract，再由 config 指定训练、评价和可视化，避免脚本各跑各的。"], size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "10. 第一阶段 preview：WHU 已跑通转换", "image / mask / overlay / masked")
    add_image_fit(slide, rel("results/dataset_visualization/stage1_multisource_preview/contact_sheet.png"), Inches(0.7), Inches(1.08), Inches(8.0), Inches(5.9))
    add_bullets(slide, Inches(9.0), Inches(1.35), Inches(3.7), Inches(3.7), [
        "当前 preview 生成 64 条 metadata。",
        "来自 WHU 已下载的 image/mask 配对。",
        "可视化确认 image、mask、overlay 基本对齐。",
        "说明多源 metadata 框架已经能跑通最小闭环。",
    ], size=12.8)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "11. INRIA / Zanzibar 原始数据检查", "下载中数据的可用性预览")
    add_image_fit(slide, rel("results/dataset_visualization/stage1_raw_partial/inria_test_images_contact_sheet.png"), Inches(0.65), Inches(1.1), Inches(5.95), Inches(5.6), "INRIA preview")
    add_image_fit(slide, rel("results/dataset_visualization/stage1_raw_partial/zanzibar_overview_contact_sheet.png"), Inches(6.9), Inches(1.1), Inches(5.95), Inches(5.6), "Zanzibar preview")
    add_text(slide, Inches(0.9), Inches(6.78), Inches(11.6), Inches(0.35), ["INRIA 需要等 train masks 下载；Zanzibar 需要按 COG + GeoJSON 做精确 window extraction。"], size=11.5, color=GRAY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "12. 已完成实验 A：SpaceNet2 第一阶段", "遥感建筑域 full UNet baseline")
    add_table(
        slide,
        Inches(0.75),
        Inches(1.12),
        Inches(5.1),
        Inches(3.2),
        ["项目", "设置"],
        [
            ["有效样本", "8518，train/val=8104/414"],
            ["训练模式", "Stable Diffusion Inpainting full UNet"],
            ["resolution", "512"],
            ["effective batch", "4"],
            ["learning rate", "1e-5"],
            ["prompt", "satellite image of buildings"],
            ["checkpoint", "base + 1000..9000"],
        ],
        col_widths=[1.9, 3.2],
        body_size=10.2,
    )
    add_card(slide, Inches(6.25), Inches(1.15), Inches(5.95), Inches(1.05), "样本构造", "condition=原图，target=原图，mask=建筑区域。训练目标是让模型补全建筑，不涉及灾损。", fill=TEAL_L, border=TEAL)
    add_card(slide, Inches(6.25), Inches(2.45), Inches(5.95), Inches(1.05), "为什么先跑这个", "验证单卡 3090 能否 full UNet 训练，并建立遥感域适配 baseline。", fill=BLUE_L, border=BLUE)
    add_card(slide, Inches(6.25), Inches(3.75), Inches(5.95), Inches(1.05), "当前结论", "SpaceNet2 确实优于 base，但单一数据集上继续加步数的收益有限。", fill=ORANGE_L, border=ORANGE)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "13. SpaceNet2 指标结果", "val414，10 个 checkpoint 点")
    add_table(
        slide,
        Inches(0.58),
        Inches(1.05),
        Inches(6.05),
        Inches(4.0),
        ["ckpt", "mask PSNR", "mask SSIM", "crop FID", "crop CMMD"],
        [
            ["base", "20.3194", "0.8653", "61.5986", "0.0113"],
            ["3000", "21.2793", "0.8819", "50.5290", "0.0060"],
            ["6000", "22.2451", "0.8895", "47.1818", "0.0069"],
            ["7000", "22.3315", "0.8926", "46.6568", "0.0056"],
            ["9000", "21.9267", "0.8884", "47.7132", "0.0050"],
        ],
        col_widths=[1.0, 1.25, 1.25, 1.25, 1.3],
        body_size=9.5,
    )
    add_image_fit(slide, rel("docs/assets/spacenet2_stage1/convergence_val414.png"), Inches(6.9), Inches(1.0), Inches(5.75), Inches(4.5))
    add_text(slide, Inches(0.75), Inches(5.65), Inches(11.8), Inches(0.75), ["7000 step 在多数 mask/crop 指标上最好；9000 step 没有整体继续提升，说明需要扩数据，而不是只在 SpaceNet2 上无限加步数。"], size=14.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "14. SpaceNet2 训练曲线和生成效果", "loss + fixed validation panels")
    add_image_fit(slide, rel("docs/assets/spacenet2_stage1/train_loss_9000.png"), Inches(0.65), Inches(1.08), Inches(5.75), Inches(4.85))
    add_image_fit(slide, rel("docs/assets/spacenet2_stage1/panels_7000_val414_4_no_target.png"), Inches(6.75), Inches(1.08), Inches(5.9), Inches(4.85))
    add_text(slide, Inches(0.85), Inches(6.22), Inches(11.6), Inches(0.55), ["loss 只能说明训练稳定，是否有效必须结合固定验证图和 mask/crop 指标。"], size=13.5, color=GRAY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "SpaceNet2 大图对比：已有改善，但纹理仍缺失", "局部裁剪，围绕建筑 mask")
    add_image_fit(slide, rel("docs/assets/ppt_0518/spacenet2_large_comparison_01.png"), Inches(0.55), Inches(1.02), Inches(12.25), Inches(4.15))
    add_bullets(slide, Inches(0.9), Inches(5.55), Inches(11.5), Inches(0.9), [
        "Step 7000 相比 base 更倾向生成建筑块和屋顶结构，但屋顶材质、阴影和细节纹理仍不稳定。",
        "这说明第一阶段方向是有效的，但 SpaceNet2 单源和当前训练轮数还不足以让曲线进入稳定平台期。",
    ], size=13.8)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "SpaceNet2 大图对比：不同样本的共同问题", "局部裁剪，围绕建筑 mask")
    add_image_fit(slide, rel("docs/assets/ppt_0518/spacenet2_large_comparison_02.png"), Inches(0.55), Inches(0.98), Inches(12.25), Inches(2.8))
    add_image_fit(slide, rel("docs/assets/ppt_0518/spacenet2_large_comparison_03.png"), Inches(0.55), Inches(3.95), Inches(12.25), Inches(2.8))
    add_text(slide, Inches(0.85), Inches(6.86), Inches(11.6), Inches(0.28), ["可视化结论：模型开始补出建筑形态，但纹理真实性、边界一致性和屋顶细节还需要更多数据和更充分训练。"], size=11.3, color=GRAY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "15. 已完成实验 B：xBD 空文本灾损微调", "从 SpaceNet2-7000 初始化")
    add_table(
        slide,
        Inches(0.72),
        Inches(1.1),
        Inches(12.0),
        Inches(3.15),
        ["项目", "设置"],
        [
            ["初始化", "SpaceNet2 checkpoint-7000"],
            ["数据", "xBD by-damage：train=2670，hold=928，tier3=2935，总计 6533"],
            ["样本格式", "condition=pre，target=post，mask=minor/major/destroyed 独立损毁 mask"],
            ["prompt", "空文本"],
            ["训练", "full UNet，lr=5e-6，effective batch=4，10000 steps"],
            ["评价", "hold300，1000..10000 十个 checkpoint"],
        ],
        col_widths=[2.0, 10.0],
        body_size=10.4,
    )
    add_card(slide, Inches(0.9), Inches(4.75), Inches(5.6), Inches(1.0), "这个实验回答什么", "空文本、只有 pre+mask 条件时，模型能不能从 xBD 学到灾后局部外观。", fill=ORANGE_L, border=ORANGE)
    add_card(slide, Inches(6.9), Inches(4.75), Inches(5.2), Inches(1.0), "当前定位", "历史 baseline 和流程验证，不作为最终主实验结论。", fill=BLUE_L, border=BLUE)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "16. xBD 空文本微调结果", "hold300")
    add_table(
        slide,
        Inches(0.58),
        Inches(1.05),
        Inches(6.1),
        Inches(3.6),
        ["ckpt", "mask PSNR", "mask SSIM", "mask L1", "crop FID", "crop CMMD"],
        [
            ["1000", "14.5850", "0.8860", "0.1615", "114.6650", "0.009827"],
            ["5000", "15.0872", "0.8889", "0.1516", "115.0383", "0.009568"],
            ["8000", "15.3150", "0.8899", "0.1471", "114.6525", "0.009534"],
            ["10000", "15.1575", "0.8895", "0.1497", "114.7189", "0.009458"],
        ],
        col_widths=[0.85, 1.05, 1.05, 1.0, 1.05, 1.1],
        body_size=8.8,
    )
    add_image_fit(slide, rel("docs/assets/xbd_empty_prompt_finetune/convergence_hold300.png"), Inches(6.95), Inches(0.95), Inches(5.6), Inches(4.45))
    add_text(slide, Inches(0.85), Inches(5.65), Inches(11.7), Inches(0.75), ["像素指标在 8000 附近略好，但 FID/CMMD 基本没有明显改善。说明训练没有发散，但空文本 + 小样本 + 小 mask 的生成信号仍然弱。"], size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "17. xBD 可视化对比", "生成效果仍然偏弱")
    add_image_fit(slide, rel("docs/assets/xbd_empty_prompt_finetune/visual_8000_hold300_group1.png"), Inches(0.65), Inches(1.05), Inches(5.85), Inches(5.4))
    add_image_fit(slide, rel("docs/assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group1.png"), Inches(6.8), Inches(1.05), Inches(5.85), Inches(5.4))
    add_text(slide, Inches(0.9), Inches(6.72), Inches(11.5), Inches(0.32), ["可视化需要配合 mask/crop 指标看；当前不能证明已经稳定学到损毁等级差异。"], size=11.5, color=GRAY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "18. 评价体系：为什么不能只看全图 FID/CMMD", "inpainting 特殊性")
    add_table(
        slide,
        Inches(0.72),
        Inches(1.1),
        Inches(12.0),
        Inches(4.0),
        ["评价区域", "是否主看", "原因"],
        [
            ["mask", "主指标", "只评价模型真正生成的区域"],
            ["mask-centered crop", "主指标", "兼顾建筑局部和周围上下文，避免背景稀释"],
            ["global full image", "辅助", "1024 全图背景太多，FID/CMMD 对小 mask 变化不敏感"],
            ["outside mask", "检查项", "composite 后应基本不变，用于发现异常改动"],
            ["pre baseline", "必须有", "判断模型是否优于直接使用灾前图"],
        ],
        col_widths=[2.5, 2.0, 7.5],
        body_size=10.5,
    )
    add_bullets(slide, Inches(0.95), Inches(5.55), Inches(11.4), Inches(0.95), [
        "指标组合：PSNR/SSIM/L1/LPIPS + crop FID/CMMD + 固定样本可视化。",
        "后续可以尝试遥感域 encoder 替换通用 CLIP，但当前先保证评价协议稳定。",
    ], size=14.5)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "19. 当前项目做到哪一步了", "状态看板")
    add_checklist(
        slide,
        Inches(0.75),
        Inches(1.05),
        [
            "xBD by-damage 数据构建和 rank8 LoRA baseline 跑通",
            "SpaceNet2 第一阶段 full UNet baseline 跑到 9000 step",
            "mask/crop/global 评价框架和 CMMD 跑通",
            "xBD 空文本 full UNet 微调跑到 10000 step",
            "第一阶段多源 metadata preview 框架完成",
            "WHU/INRIA/Zanzibar 下载和全量转换",
            "多源建筑数据混合预训练",
            "damage/category id 条件控制实验",
        ],
        done_until=5,
    )
    add_card(slide, Inches(7.05), Inches(1.35), Inches(5.25), Inches(1.25), "当前可以汇报的结论", "流程、训练和评价已经闭环；SpaceNet2 证明遥感域预训练有收益；xBD 空文本说明灾损阶段还需要更强条件和更多数据。", fill=BLUE_L, border=BLUE)
    add_card(slide, Inches(7.05), Inches(3.05), Inches(5.25), Inches(1.25), "当前不能下的结论", "不能说模型已经学会多等级灾损生成，也不能只用全图 FID/CMMD 否定或肯定生成质量。", fill=RED_L, border=RED)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "20. 当前主要问题", "需要转化为后续工作")
    add_card(slide, Inches(0.78), Inches(1.15), Inches(3.7), Inches(1.18), "一阶段数据不足", "只用 SpaceNet2 不够，需要 WHU、INRIA、Zanzibar、AIRS 等多源建筑数据。", fill=BLUE_L, border=BLUE)
    add_card(slide, Inches(4.85), Inches(1.15), Inches(3.7), Inches(1.18), "训练充分性不足", "已有收敛趋势，但还没有足够平滑的平台期，要按 epoch 继续训练。", fill=ORANGE_L, border=ORANGE)
    add_card(slide, Inches(8.92), Inches(1.15), Inches(3.7), Inches(1.18), "xBD 条件弱", "空文本不能表达损毁等级，需要 finite id 或类别条件。", fill=RED_L, border=RED)
    add_card(slide, Inches(0.78), Inches(3.0), Inches(3.7), Inches(1.18), "建筑纹理缺失", "可视化能看到建筑形态改善，但屋顶材质、阴影和边界纹理仍不够。", fill=TEAL_L, border=TEAL)
    add_card(slide, Inches(4.85), Inches(3.0), Inches(3.7), Inches(1.18), "LoRA 容量未知", "rank8 历史实验不能说明 LoRA 不行，需要同数据同评价下比较 rank32/64/128/full。", fill=BLUE_L, border=BLUE)
    add_card(slide, Inches(8.92), Inches(3.0), Inches(3.7), Inches(1.18), "指标有效性", "FID/CMMD 要以 crop/mask-centered 为主，并结合可视化和 baseline。", fill=TEAL_L, border=TEAL)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "21. 下一阶段实验计划", "P0/P1/P2")
    add_table(
        slide,
        Inches(0.65),
        Inches(1.05),
        Inches(12.25),
        Inches(5.25),
        ["优先级", "任务", "产物", "判断标准"],
        [
            ["P0", "完成 WHU/INRIA/Zanzibar 下载与转换", "stage1_building_mix metadata", "每源样本统计 + 可视化 mask 对齐"],
            ["P0", "多源建筑 full UNet 预训练", "5/10/20 epoch checkpoints", "mask/crop 指标连续多点无提升才算趋稳"],
            ["P0", "重跑固定验证可视化", "每 checkpoint 固定样本 panels", "纹理、边界、上下文是否改善"],
            ["P1", "接入 EBD/BRIGHT", "灾损 metadata 和样本统计", "扩大灾损样本，减少 xBD 单源偏差"],
            ["P1", "damage id 条件控制", "空文本 vs template vs id 对照", "不同损毁等级分组指标和可视化差异"],
            ["P2", "LoRA/full 消融", "rank8/32/64/128/full 表格", "容量、耗时和指标收益对比"],
        ],
        col_widths=[1.05, 3.3, 3.1, 4.8],
        body_size=9.3,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "22. 训练充分性怎么判断", "不是简单看 train loss")
    add_table(
        slide,
        Inches(0.72),
        Inches(1.1),
        Inches(12.0),
        Inches(4.5),
        ["证据", "判断方式"],
        [
            ["train loss", "不发散，长期趋势稳定，但 diffusion loss 不一定会完全平滑"],
            ["val mask/crop 指标", "多个 checkpoint 连续无提升，且不只是单个指标偶然变好"],
            ["base/pre baseline", "必须优于 base inpainting 或直接使用 pre 图"],
            ["固定样本可视化", "屋顶纹理、边界、阴影、灾损外观是否合理"],
            ["分组指标", "按数据源、damage level、mask 面积桶检查，不只看平均值"],
            ["下游验证", "如果生成数据用于增强，最终还要看灾损识别/变化检测是否受益"],
        ],
        col_widths=[2.5, 9.5],
        body_size=10.5,
    )
    add_text(slide, Inches(0.9), Inches(6.05), Inches(11.4), Inches(0.48), ["后续正式实验至少保留 10 个 checkpoint 指标点和固定可视化样本。"], size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "23. 样本量和训练步数如何换算", "用 epoch 解释工作量")
    add_table(
        slide,
        Inches(0.82),
        Inches(1.25),
        Inches(11.7),
        Inches(3.4),
        ["训练样本数", "5 epoch", "10 epoch", "20 epoch"],
        [
            ["10,000", "12,500 steps", "25,000 steps", "50,000 steps"],
            ["30,000", "37,500 steps", "75,000 steps", "150,000 steps"],
            ["80,000", "100,000 steps", "200,000 steps", "400,000 steps"],
        ],
        col_widths=[2.9, 2.9, 2.9, 3.0],
        body_size=12,
    )
    add_text(slide, Inches(0.9), Inches(5.1), Inches(11.5), Inches(0.9), ["换算公式：steps = train_samples × epochs / effective_batch。当前 effective batch 约为 4。"], size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_text(slide, Inches(0.9), Inches(6.1), Inches(11.5), Inches(0.45), ["因此 10 万步是否合理取决于扩充后的训练样本量；不能脱离数据规模单独讨论步数。"], size=14, color=GRAY, align=PP_ALIGN.CENTER)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "24. 论文工作量可以如何组织", "从实验到贡献")
    add_table(
        slide,
        Inches(0.7),
        Inches(1.05),
        Inches(12.0),
        Inches(4.95),
        ["模块", "论文中可以表达的贡献", "需要补齐的证据"],
        [
            ["数据", "多源遥感建筑 mask 数据统一为 inpainting 预训练格式", "数据统计、mask 分布、可视化检查"],
            ["模型", "两阶段遥感建筑损毁 inpainting 框架", "多源预训练优于 base/单源，灾损微调优于 pre baseline"],
            ["条件", "从空文本过渡到有限 damage/category id 控制", "不同条件方式的对照实验"],
            ["评价", "mask/crop/global 分层评价体系", "指标有效性分析和可视化一致性"],
            ["应用", "生成数据是否服务下游灾损识别/变化检测", "下游模型增益或失败分析"],
        ],
        col_widths=[1.35, 5.1, 5.55],
        body_size=9.8,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "25. 下午汇报时可以重点问老师的问题", "需要决策的点")
    add_bullets(
        slide,
        Inches(0.9),
        Inches(1.25),
        Inches(11.6),
        Inches(4.8),
        [
            "第一阶段是否认可“多源建筑 mask 预训练”作为主要工作量之一。",
            "第二阶段是否优先做 xBD/EBD/BRIGHT 的灾损修复，而不是另做普通建筑变化生成。",
            "有限 damage/category id 条件是否比自然语言 prompt 更符合课题定位。",
            "评价是否接受以 mask-centered crop 指标为主，全图 FID/CMMD 只作为辅助。",
            "是否需要把下游灾损识别/变化检测作为最终验证，而不是只停留在生成指标。",
        ],
        size=16,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "26. 一句话总结", "当前结论")
    add_text(
        slide,
        Inches(1.0),
        Inches(1.55),
        Inches(11.3),
        Inches(1.2),
        ["当前已经完成训练、评价和可视化闭环，但 xBD 空文本微调还不能证明模型学会多等级灾损生成。"],
        size=22,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
    )
    add_text(
        slide,
        Inches(1.05),
        Inches(3.15),
        Inches(11.2),
        Inches(1.35),
        ["下一步最合理的主线是：扩充多源建筑 mask 数据，做充分的遥感建筑域预训练，再用 xBD/EBD/BRIGHT 做带有限损毁等级条件的灾损修复微调。"],
        size=18,
        bold=True,
        color=TEAL,
        align=PP_ALIGN.CENTER,
    )
    add_text(
        slide,
        Inches(1.0),
        Inches(5.2),
        Inches(11.3),
        Inches(0.8),
        ["这条路线更容易形成论文贡献：数据统一、两阶段训练、条件控制、分层评价和下游验证。"],
        size=16,
        color=GRAY,
        align=PP_ALIGN.CENTER,
    )

    for idx, slide in enumerate(prs.slides, start=1):
        add_footer(slide, idx)

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/csudxy504/下载/遥感建筑损毁Inpainting技术路线汇报_0518.pptx"),
    )
    args = parser.parse_args()
    build_presentation(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
