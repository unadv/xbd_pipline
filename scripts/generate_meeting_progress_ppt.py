#!/usr/bin/env python3

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FONT = "Microsoft YaHei"
COLOR_NAVY = RGBColor(29, 53, 87)
COLOR_BLUE = RGBColor(69, 123, 157)
COLOR_BLUE_LIGHT = RGBColor(233, 242, 248)
COLOR_GREEN = RGBColor(42, 157, 143)
COLOR_GREEN_LIGHT = RGBColor(232, 246, 243)
COLOR_ORANGE = RGBColor(244, 162, 97)
COLOR_ORANGE_LIGHT = RGBColor(253, 243, 234)
COLOR_RED = RGBColor(230, 57, 70)
COLOR_RED_LIGHT = RGBColor(253, 237, 238)
COLOR_GRAY = RGBColor(105, 105, 105)
COLOR_GRAY_LIGHT = RGBColor(245, 247, 250)
COLOR_TEXT = RGBColor(33, 37, 41)
COLOR_WHITE = RGBColor(255, 255, 255)


def style_paragraph(paragraph, size, bold=False, color=COLOR_TEXT, align=PP_ALIGN.LEFT):
    paragraph.alignment = align
    for run in paragraph.runs:
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def fill_text_frame(text_frame, lines, size, bold=False, color=COLOR_TEXT, align=PP_ALIGN.LEFT):
    text_frame.clear()
    text_frame.word_wrap = True
    for idx, line in enumerate(lines):
        paragraph = text_frame.paragraphs[0] if idx == 0 else text_frame.add_paragraph()
        paragraph.text = line
        style_paragraph(paragraph, size=size, bold=bold, color=color, align=align)


def add_title(slide, title, subtitle=None):
    title_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(9.8), Inches(0.5))
    title_tf = title_box.text_frame
    fill_text_frame(title_tf, [title], size=24, bold=True, color=COLOR_NAVY)

    accent = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0.55),
        Inches(0.92),
        Inches(2.0),
        Inches(0.06),
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = COLOR_ORANGE
    accent.line.fill.background()

    if subtitle:
        subtitle_box = slide.shapes.add_textbox(Inches(8.8), Inches(0.32), Inches(3.9), Inches(0.3))
        subtitle_tf = subtitle_box.text_frame
        fill_text_frame(subtitle_tf, [subtitle], size=10.5, color=COLOR_GRAY, align=PP_ALIGN.RIGHT)


def add_box(slide, left, top, width, height, title, body, fill_color, title_color=COLOR_NAVY):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        left,
        top,
        width,
        height,
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = title_color
    shape.line.width = Pt(1.2)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Pt(8)
    tf.margin_right = Pt(8)
    tf.margin_top = Pt(6)
    tf.margin_bottom = Pt(6)
    tf.clear()

    p1 = tf.paragraphs[0]
    p1.text = title
    style_paragraph(p1, size=15, bold=True, color=title_color)

    p2 = tf.add_paragraph()
    p2.text = body
    style_paragraph(p2, size=12, color=COLOR_TEXT)


def add_text_block(slide, left, top, width, height, lines, size=16, bold=False, color=COLOR_TEXT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    fill_text_frame(tf, lines, size=size, bold=bold, color=color)
    return box


def set_cell(cell, text, size=11.5, bold=False, font_color=COLOR_TEXT, fill=None):
    cell.text = text
    tf = cell.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(3)
    tf.margin_bottom = Pt(3)
    for paragraph in tf.paragraphs:
        style_paragraph(paragraph, size=size, bold=bold, color=font_color)
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill


def add_table(slide, left, top, width, height, headers, rows, col_widths, body_size=11.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), left, top, width, height)
    table = shape.table
    for idx, col_width in enumerate(col_widths):
        table.columns[idx].width = Inches(col_width)

    for col_idx, header in enumerate(headers):
        set_cell(
            table.cell(0, col_idx),
            header,
            size=13,
            bold=True,
            font_color=COLOR_WHITE,
            fill=COLOR_NAVY,
        )

    for row_idx, row in enumerate(rows, start=1):
        row_fill = COLOR_WHITE if row_idx % 2 else COLOR_GRAY_LIGHT
        for col_idx, value in enumerate(row):
            set_cell(
                table.cell(row_idx, col_idx),
                value,
                size=body_size,
                fill=row_fill,
            )
    return table


def add_arrow(slide, left, top, width, height):
    arrow = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW,
        left,
        top,
        width,
        height,
    )
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = COLOR_GRAY
    arrow.line.fill.background()
    return arrow


def add_flow_shape(slide, left, top, width, height, text, fill, line_color):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        left,
        top,
        width,
        height,
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line_color
    shape.line.width = Pt(1.5)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Pt(8)
    tf.margin_right = Pt(8)
    tf.clear()
    lines = text.split("\n")
    fill_text_frame(tf, lines, size=12.5, bold=False, color=COLOR_TEXT, align=PP_ALIGN.CENTER)
    style_paragraph(tf.paragraphs[0], size=12.5, bold=True, color=COLOR_NAVY, align=PP_ALIGN.CENTER)
    return shape


def build_presentation(output_path: Path):
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    blank = prs.slide_layouts[6]
    title_layout = prs.slide_layouts[0]

    slide = prs.slides.add_slide(title_layout)
    slide.shapes.title.text = "xBD 三阶段实验主线进展汇报"
    subtitle = slide.placeholders[1]
    subtitle.text = "数据构建 -> Stage2 生成 -> Stage3 验证\n2026-03-23"
    for shape in [slide.shapes.title, subtitle]:
        tf = shape.text_frame
        for paragraph in tf.paragraphs:
            for run in paragraph.runs:
                run.font.name = FONT
                if shape == slide.shapes.title:
                    run.font.size = Pt(26)
                    run.font.bold = True
                    run.font.color.rgb = COLOR_NAVY
                else:
                    run.font.size = Pt(15)
                    run.font.color.rgb = COLOR_GRAY

    slide = prs.slides.add_slide(blank)
    add_title(slide, "这项工作到底要回答什么问题", "截至 2026-03-23")
    add_box(
        slide,
        Inches(0.7),
        Inches(1.35),
        Inches(5.5),
        Inches(2.0),
        "主目标",
        "不是做图像生成本身，而是用 Stage2 inpainting 生成对 Stage3 有帮助的 synthetic building pairs。",
        COLOR_BLUE_LIGHT,
        COLOR_BLUE,
    )
    add_box(
        slide,
        Inches(6.55),
        Inches(1.35),
        Inches(5.95),
        Inches(1.0),
        "最终指标",
        "真实 xBD test 上的 F1(change)。",
        COLOR_ORANGE_LIGHT,
        COLOR_ORANGE,
    )
    add_box(
        slide,
        Inches(6.55),
        Inches(2.55),
        Inches(5.95),
        Inches(1.35),
        "当前主线",
        "xBD -> 数据构建/Prompt -> Stage2 Inpainting -> Stage3 ChangeOS。",
        COLOR_GREEN_LIGHT,
        COLOR_GREEN,
    )
    add_box(
        slide,
        Inches(0.7),
        Inches(4.3),
        Inches(11.8),
        Inches(1.55),
        "当前判断",
        "synthetic augmentation 有潜力，但目前增益还不稳定。下一步优先补正式过滤脚本，并先跑 Baseline-A。",
        COLOR_RED_LIGHT,
        COLOR_RED,
    )
    add_text_block(
        slide,
        Inches(0.85),
        Inches(6.15),
        Inches(12.0),
        Inches(0.45),
        ["前面的筛选、prompt 和生成都只是手段，最后只回答一个问题：synthetic 数据能不能提升真实变化检测任务。"],
        size=11.5,
        color=COLOR_GRAY,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "三阶段实验流程框架", "主线闭环")
    add_flow_shape(
        slide,
        Inches(0.35),
        Inches(1.7),
        Inches(2.25),
        Inches(1.25),
        "xBD 原始数据\npre/post + JSON\n+ damage mask",
        COLOR_GRAY_LIGHT,
        COLOR_GRAY,
    )
    add_arrow(slide, Inches(2.75), Inches(2.0), Inches(0.45), Inches(0.35))
    add_flow_shape(
        slide,
        Inches(3.25),
        Inches(1.55),
        Inches(2.75),
        Inches(1.55),
        "阶段1\n数据构建与 Prompt 组装\n样本统计 / 过滤 / 裁剪\n固定 prompt 主干",
        COLOR_BLUE_LIGHT,
        COLOR_BLUE,
    )
    add_arrow(slide, Inches(6.15), Inches(2.0), Inches(0.45), Inches(0.35))
    add_flow_shape(
        slide,
        Inches(6.65),
        Inches(1.55),
        Inches(2.75),
        Inches(1.55),
        "阶段2\nStage2 Inpainting\n输入 pre + mask + prompt\n输出 synthetic pairs",
        COLOR_ORANGE_LIGHT,
        COLOR_ORANGE,
    )
    add_arrow(slide, Inches(9.55), Inches(2.0), Inches(0.45), Inches(0.35))
    add_flow_shape(
        slide,
        Inches(10.05),
        Inches(1.55),
        Inches(2.85),
        Inches(1.55),
        "阶段3\nStage3 ChangeOS\nreal-only vs real+synth\n真实 xBD test 评估",
        COLOR_GREEN_LIGHT,
        COLOR_GREEN,
    )
    add_flow_shape(
        slide,
        Inches(10.45),
        Inches(3.55),
        Inches(2.05),
        Inches(0.9),
        "最终结论\nF1(change)",
        COLOR_RED_LIGHT,
        COLOR_RED,
    )
    down_arrow = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.DOWN_ARROW,
        Inches(11.1),
        Inches(3.1),
        Inches(0.7),
        Inches(0.35),
    )
    down_arrow.fill.solid()
    down_arrow.fill.fore_color.rgb = COLOR_GRAY
    down_arrow.line.fill.background()

    add_flow_shape(
        slide,
        Inches(3.55),
        Inches(4.0),
        Inches(2.15),
        Inches(1.0),
        "A/B/C 数据线\nA=31,847\nB=42,387\nC=79,544",
        COLOR_GRAY_LIGHT,
        COLOR_GRAY,
    )
    add_flow_shape(
        slide,
        Inches(6.95),
        Inches(4.0),
        Inches(2.35),
        Inches(1.0),
        "可选增强\nVLM building_type\n仅对 HQ-VLM 使用",
        COLOR_GRAY_LIGHT,
        COLOR_GRAY,
    )
    add_text_block(
        slide,
        Inches(0.65),
        Inches(5.65),
        Inches(12.0),
        Inches(0.7),
        [
            "阶段1解决：哪些样本进入训练、给模型什么条件。",
            "阶段2解决：如何局部生成对下游有用的灾后变化。",
            "阶段3解决：这些 synthetic 数据到底有没有用。",
        ],
        size=12,
    )

    stage1_rows = [
        ("阶段目标", "把 xBD 原始数据整理成可用于 Stage2 的高质量样本，并固定 prompt 口径。"),
        ("主要输入", "pre/post 图像；JSON polygon；damage mask；事件名；损毁等级。"),
        ("当前进展", "主线标准已冻结；Stage2 metadata / prompt 脚本可用；A/B/C 数据线已整理。"),
        ("关键数字", "A=31,847；B=42,387；C=79,544。"),
        ("当前阻塞", "census / Filtered-main / HQ-VLM 脚本未补齐；building_type 还没有批量 VLM 结果。"),
        ("阶段输出", "census.jsonl；Filtered-main subset；HQ-VLM subset；metadata_prompt.jsonl。"),
        ("一句话汇报", "先把哪些样本进入训练、给模型什么 prompt 说清楚。"),
    ]
    slide = prs.slides.add_slide(blank)
    add_title(slide, "阶段1：数据构建与 Prompt 组装", "当前重点")
    add_table(
        slide,
        Inches(0.55),
        Inches(1.28),
        Inches(12.15),
        Inches(5.55),
        ["维度", "内容"],
        stage1_rows,
        [2.1, 10.05],
        body_size=12,
    )

    stage2_rows = [
        ("阶段目标", "用 inpainting 在建筑区域内局部生成灾后变化，形成 synthetic pairs。"),
        ("主要输入", "condition_image(pre)；mask；prompt。"),
        ("当前进展", "metadata / multilevel / building crops / prompt 组装 / 训练与推理脚本均已具备。"),
        ("当前重点", "按统一规范先跑 Baseline-A；路线优先固定为 base->full。"),
        ("当前问题", "标准版 Stage2 baseline 还没有按最新规范统一开跑。"),
        ("阶段输出", "Stage2 权重；推理面板；synthetic pre/post pairs；质量评估指标。"),
        ("一句话汇报", "先把标准 baseline 跑通，再讨论更强 prompt 或更复杂初始化。"),
    ]
    slide = prs.slides.add_slide(blank)
    add_title(slide, "阶段2：Stage2 Inpainting 生成", "主线核心")
    add_table(
        slide,
        Inches(0.55),
        Inches(1.28),
        Inches(12.15),
        Inches(5.55),
        ["维度", "内容"],
        stage2_rows,
        [2.1, 10.05],
        body_size=12,
    )

    stage3_rows = [
        ("阶段目标", "用真实 xBD test 验证 synthetic augmentation 是否提升 F1(change)。"),
        ("主要输入", "real data；Stage2 synthetic pairs；ChangeOS few-shot 配置。"),
        ("已完成", "ablation_v1/v2、70% real-only、比例消融已完成；训练/评估/汇总脚本可用。"),
        ("关键观察1", "v2 明显优于 v1，说明实验口径与数据组织调整有效。"),
        ("关键观察2", "5% few-shot：real-only 0.2607 -> real+synth 0.2956。"),
        ("关键观察3", "1% 与 10% 下增益不稳定；2.0x synth ratio 明显劣化。"),
        ("参考上界", "70% real-only（seed 42）F1(change)=0.3692。"),
        ("一句话汇报", "现在能说明 synthetic 有潜力，但还不能说它稳定有效。"),
    ]
    slide = prs.slides.add_slide(blank)
    add_title(slide, "阶段3：Stage3 ChangeOS 验证", "真实测试集结论")
    add_table(
        slide,
        Inches(0.55),
        Inches(1.18),
        Inches(12.15),
        Inches(5.75),
        ["维度", "内容"],
        stage3_rows,
        [2.1, 10.05],
        body_size=11.3,
    )

    findings_rows = [
        ("ablation_v2 明显优于 v1", "数据组织和实验口径统一是有效的。", "继续规范流程是正确方向。"),
        ("5% few-shot 下 real+synth 更好", "synthetic 在中低资源场景下有增益潜力。", "值得继续推进主线。"),
        ("1% / 10% 下增益不稳定", "当前 synthetic 质量和使用比例还不稳定。", "不能直接下强结论。"),
        ("2.0x synth ratio 变差", "synthetic 占比过高会偏离真实分布。", "后续优先关注 0.5x~1.0x。"),
        ("大规模真实数据仍更强", "synthetic 是增强，不是替代真实数据。", "需要把 synthetic 定位成补充。"),
    ]
    slide = prs.slides.add_slide(blank)
    add_title(slide, "截至 2026-03-23，已有实验说明了什么", "基于 v1 / v2 / 70pct")
    add_table(
        slide,
        Inches(0.55),
        Inches(1.35),
        Inches(12.15),
        Inches(4.8),
        ["已有现象", "当前解释", "对后续决策的影响"],
        findings_rows,
        [3.3, 4.15, 4.7],
        body_size=11.1,
    )
    add_text_block(
        slide,
        Inches(0.7),
        Inches(6.35),
        Inches(11.9),
        Inches(0.4),
        ["当前最合理的策略不是继续发散新想法，而是先把正式筛选流程和 Baseline-A 跑扎实。"],
        size=11.5,
        color=COLOR_GRAY,
    )

    roadmap_rows = [
        ("1", "补正式数据筛选脚本", "build_building_census.py\nbuild_stage2_filtered_subset.py\nbuild_stage2_hq_vlm_subset.py", "census.jsonl\nFiltered-main subset\nHQ-VLM subset", "样本统计可复现；阈值固定；目录结构统一。"),
        ("2", "统一 A/B/C 三组训练入口", "stage2_multilevel 数据线\nStage2 metadata 构建入口", "三组可比较训练入口", "A/B/C 样本数和路径全部固定。"),
        ("3", "先跑 Baseline-A", "build_stage2_metadata.py\nstage2_inpaint_train_base_full.sh", "Stage2 baseline 权重\n推理面板", "有标准权重；可视化结果；可进入 Stage3。"),
        ("4", "生成 synth pairs 并重跑 Stage3", "generate_stage2_synth_pair_for_stage3.py\nrun_stage3_ablation.sh", "real-only vs real+synth 正式对比", "在真实 xBD test 上比较 F1(change)。"),
        ("5", "再决定是否推进增强项", "augment_stage2_prompts.py\nstage1->stage2 路线", "Baseline-B 或 Ablation-S1", "必须在 Baseline-A 有清晰参照后再扩展。"),
    ]
    slide = prs.slides.add_slide(blank)
    add_title(slide, "接下来按什么顺序执行", "执行顺序")
    add_table(
        slide,
        Inches(0.38),
        Inches(1.25),
        Inches(12.55),
        Inches(5.8),
        ["顺序", "要做什么", "关键脚本/入口", "预期输出", "验收标准"],
        roadmap_rows,
        [0.7, 2.1, 3.15, 2.25, 4.35],
        body_size=10.2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate the 2026-03-23 three-stage meeting PPT.")
    parser.add_argument(
        "--output",
        default="docs/meeting_progress_2026-03-23_three_stage.pptx",
        help="Output PPTX path.",
    )
    args = parser.parse_args()
    build_presentation(Path(args.output))


if __name__ == "__main__":
    main()
