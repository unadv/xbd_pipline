from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v3")
OUT = Path("/home/csudxy504/下载/周报—张秋爽——0516.docx")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_run_font(run, size=11, bold=False) -> None:
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold


def add_para(doc: Document, text: str = "", size=11, bold=False, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def add_heading(doc: Document, text: str, level=1):
    p = add_para(doc, text, size=12 if level <= 2 else 11, bold=True)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    return p


def add_bullets(doc: Document, items):
    for item in items:
        p = doc.add_paragraph(style=None)
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.first_line_indent = Pt(-12)
        run = p.add_run(f"• {item}")
        set_run_font(run, size=11)


def add_table(doc: Document, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        set_cell_shading(cell, "D9EAF7")
        for para in cell.paragraphs:
            for run in para.runs:
                set_run_font(run, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for para in cells[i].paragraphs:
                for run in para.runs:
                    set_run_font(run)
    return table


def add_image(doc: Document, rel_path: str, caption: str, width=6.1):
    path = ROOT / rel_path
    if not path.exists():
        add_para(doc, f"[缺失图片] {rel_path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))
    cap = add_para(doc, caption, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    cap.paragraph_format.space_after = Pt(6)


def main() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.7)
    sec.bottom_margin = Inches(0.7)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)

    title = add_para(doc, "周报—张秋爽——0516", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    title.paragraph_format.space_after = Pt(10)

    add_para(doc, "、时间：2026年05月12日—2026年05月16日", bold=True)

    add_heading(doc, "1、本周工作焦聚：")
    add_heading(doc, "1.1 上周问题解决情况", level=2)
    add_para(
        doc,
        "本周围绕上周提出的“通用 SD inpainting 缺少遥感域先验、xBD 样本与训练方式不足、评估指标需要适配 inpainting 任务”三个问题展开。"
        "核心工作是先用 SpaceNet2 完成第一阶段遥感建筑域 full UNet 预训练，再以 xBD by-damage 数据做无文本灾损微调，并搭建 mask/crop/global 多层级评价体系。"
    )

    add_heading(doc, "1.2 一句话总结本周进展", level=2)
    add_para(
        doc,
        "完成 SpaceNet2 遥感建筑域预训练与 xBD 空文本 full UNet 微调的首轮闭环：第一阶段 7000step 在多数建筑 inpainting 指标上最优；"
        "第二阶段 xBD 空文本微调在 8000step 达到当前 mask 指标峰值；同时跑通 PSNR、SSIM、LPIPS、FID、CMMD 的 inpainting 评价系统，并明确后续主指标应聚焦建筑损毁 mask 与 mask-centered crop。"
    )

    add_heading(doc, "2、问题凝练与解决过程：")
    add_heading(doc, "2.1 项目")
    add_heading(doc, "2.1.1问题描述:", level=3)
    add_heading(doc, "2.1.2问题分析:", level=3)
    add_heading(doc, "2.1.3解决思路:", level=3)
    add_heading(doc, "2.1.4解决方案:", level=3)
    add_heading(doc, "2.1.5结果与反思:", level=3)

    add_heading(doc, "2.2 研究")
    add_heading(doc, "2.2.1问题描述:", level=3)
    add_para(
        doc,
        "当前任务是构建面向遥感建筑损毁修复的 inpainting 生成模型。直接使用通用 SD1.5 inpainting 存在遥感域不匹配问题；"
        "xBD 灾损样本量有限，且建筑损毁区域在整幅图中占比小，容易造成训练信号和评价指标被背景稀释。"
        "因此本周将实验拆成两个阶段：第一阶段用 SpaceNet2 学习遥感建筑区域补全，第二阶段用 xBD by-damage 数据进行灾损修复微调。"
    )

    add_heading(doc, "2.2.2问题分析:", level=3)
    add_bullets(
        doc,
        [
            "SpaceNet2 有遥感 RGB 影像和建筑 footprint，但没有灾前/灾后配对，也没有 damage level，适合作为遥感建筑域预训练数据。",
            "xBD by-damage 数据包含 pre/post 图像和 minor/major/destroyed 分等级 mask，适合作为灾损修复微调数据。",
            "inpainting 的全图指标容易被未变化背景稀释，尤其是 FID/CMMD；因此需要同时报告 mask 区域、局部 crop 和全图指标。",
            "当前无文本微调没有显式 damage prompt，模型只从图像和 mask 中学习损毁模式，训练信号相对较弱。",
        ],
    )

    add_heading(doc, "2.2.3解决思路:", level=3)
    add_bullets(
        doc,
        [
            "第一阶段：使用 SpaceNet2 构建自监督 building inpainting 数据，condition 和 target 为同一张遥感图，mask 为建筑 footprint。",
            "第二阶段：使用 xBD by-damage full-image 数据，condition 为灾前图，target 为灾后图，mask 为单一损毁等级建筑区域，prompt 置为空文本。",
            "评价体系：固定验证集，按 checkpoint 生成图像，分别计算 mask、crop、global 三个层级的 PSNR/SSIM/L1/LPIPS/FID/CMMD，并绘制收敛曲线。",
        ],
    )

    add_heading(doc, "2.2.4解决方案:", level=3)
    add_para(doc, "（1）第一阶段 SpaceNet2 遥感建筑域预训练")
    add_table(
        doc,
        ["项目", "设置/结果"],
        [
            ["数据", "SpaceNet2 Building Detection v2，转换后 8518 个有效样本，train/val=8104/414"],
            ["训练方式", "Stable Diffusion Inpainting full UNet 微调，resolution=512，batch=1，gradient accumulation=4，lr=1e-5"],
            ["训练步数", "从 0 续训到 9000step，每 1000step 保存 checkpoint"],
            ["当前结论", "7000step 在 mask PSNR、mask SSIM、mask L1、crop LPIPS、crop FID 上最优；6000step 也较稳定"],
        ],
    )
    add_image(doc, "docs/assets/spacenet2_stage1/train_loss_9000.png", "图1  SpaceNet2 第一阶段 0-9000step 训练 loss 曲线", width=5.8)
    add_image(doc, "docs/assets/spacenet2_stage1/convergence_val414.png", "图2  SpaceNet2 val414 不同 checkpoint 生成质量收敛曲线", width=6.2)
    add_image(doc, "docs/assets/spacenet2_stage1/panels_7000_val414_4_no_target.png", "图3  SpaceNet2-7000 建筑区域 inpainting 可视化示例", width=6.2)

    add_para(doc, "SpaceNet2 val414 主指标结果：")
    add_table(
        doc,
        ["checkpoint", "mask PSNR", "mask SSIM", "mask L1", "crop LPIPS", "crop FID", "crop CMMD"],
        [
            ["base", "20.3194", "0.8653", "0.0802", "0.1369", "61.5986", "0.0113"],
            ["3000", "21.2793", "0.8819", "0.0733", "0.1124", "50.5290", "0.0060"],
            ["6000", "22.2451", "0.8895", "0.0655", "0.1036", "47.1818", "0.0069"],
            ["7000", "22.3315", "0.8926", "0.0643", "0.1030", "46.6568", "0.0056"],
            ["9000", "21.9267", "0.8884", "0.0674", "0.1062", "47.7132", "0.0050"],
        ],
    )

    add_para(doc, "（2）第二阶段 xBD by-damage 空文本微调")
    add_table(
        doc,
        ["项目", "设置/结果"],
        [
            ["数据", "xBD by-damage full-image，train=2670，hold=928，minor/major/destroyed 分开成样本"],
            ["训练方式", "从 SpaceNet2-7000 初始化，full UNet 微调，prompt 为空文本，resolution=512，batch=1，accum=4，lr=5e-6"],
            ["训练步数", "已跑到 10000step，固定 hold300 每 1000step 评估一次"],
            ["当前结论", "8000step 在 mask PSNR、mask SSIM、mask L1 和 crop FID 上最优；10000step 未继续改善 mask 像素指标"],
        ],
    )
    add_image(doc, "docs/assets/xbd_empty_prompt_finetune/train_loss_10000.png", "图4  xBD 空文本 full UNet 微调 0-10000step 训练 loss 曲线", width=5.8)
    add_image(doc, "docs/assets/xbd_empty_prompt_finetune/convergence_hold300.png", "图5  xBD hold300 不同 checkpoint 生成质量收敛曲线", width=6.2)
    add_image(doc, "docs/assets/xbd_empty_prompt_finetune/visual_8000_hold300_group1.png", "图6  xBD-8000 hold 样本可视化示例：condition / mask / masked input / generated / target", width=6.2)
    add_image(doc, "docs/assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group1.png", "图7  同一批样本对比：SpaceNet2-7000 与 xBD-1000/8000/10000", width=6.2)

    add_para(doc, "xBD hold300 主指标结果：")
    add_table(
        doc,
        ["checkpoint", "mask PSNR", "mask SSIM", "mask L1", "crop LPIPS", "crop FID", "crop CMMD"],
        [
            ["1000", "14.5850", "0.8860", "0.1615", "0.4065", "114.6650", "0.009827"],
            ["3000", "14.8418", "0.8870", "0.1561", "0.4057", "114.7949", "0.009602"],
            ["6000", "15.2034", "0.8896", "0.1488", "0.4049", "114.9296", "0.009526"],
            ["8000", "15.3150", "0.8899", "0.1471", "0.4047", "114.6525", "0.009534"],
            ["10000", "15.1575", "0.8895", "0.1497", "0.4046", "114.7189", "0.009458"],
        ],
    )

    add_para(doc, "（3）inpainting 评价体系搭建")
    add_bullets(
        doc,
        [
            "已跑通 PSNR、SSIM、L1、LPIPS、FID、KID、CMMD，其中 CMMD 当前使用 CLIP ViT-B/32 特征。",
            "评价区域分为 mask、crop、global、outside。mask 区域最贴近生成区域，crop 用于考察建筑和周边上下文一致性，global 只作辅助。",
            "当前判断：FID/CMMD 没有明显改善，不应直接解释为模型未训练；更可能是全图/大 crop 被背景稀释，以及自然图像特征模型对遥感灾损细节不够敏感。",
            "后续需要把 crop 改为更严格的 mask-centered crop，并增加 damage level 分组、mask 面积分桶、pre baseline 对照。",
        ],
    )

    add_heading(doc, "2.2.5结果与反思:", level=3)
    add_bullets(
        doc,
        [
            "第一阶段训练有效：SpaceNet2 7000step 相比 base 在 mask PSNR、SSIM、L1、crop LPIPS、crop FID 上均明显改善，说明 full UNet 遥感域适配有收益。",
            "第二阶段空文本微调形成了可用 baseline，但提升幅度有限。8000step 是当前主候选，继续到 10000step 没有带来 mask 像素指标收益。",
            "无文本训练信号偏弱：模型不知道 minor/major/destroyed 的显式语义，只通过图像和 mask 间接学习损毁模式，后续需要对比 damage prompt 或类别控制。",
            "评价体系需要继续细化：后续结论应主要基于建筑损毁 mask 与 mask-centered crop，而不是全图 FID/CMMD。",
        ],
    )

    add_heading(doc, "3、下一步计划：（明确下周工作重点、设置此重点的原因以及预期目标）")
    add_heading(doc, "3.1 组会讨论情况", level=2)
    add_para(doc, "（待填写）")
    add_heading(doc, "3.2 根据组会制定的下一步计划", level=2)
    add_bullets(
        doc,
        [
            "完善评估框架：加入 mask-centered crop、damage level 分组、mask 面积分桶和 pre baseline 对照，明确哪些指标能真实反映 inpainting 质量。",
            "在 xBD hold928 全量验证集上复核 8000step 与 10000step，确认 hold300 快速评估结论是否稳定。",
            "保留空文本 baseline，新增带损毁等级 prompt 或类别编码的条件控制实验，对比 minor/major/destroyed 的可控性是否改善。",
            "探索更适合遥感域的感知特征，如 RemoteCLIP、DINOv2 或 SatMAE；当前 CLIP-CMMD 先作为连续 baseline 保留。",
        ],
    )

    add_heading(doc, "4、其他（可选）")
    add_heading(doc, "4.1 对课题组工作或其他方面的建议", level=2)
    add_heading(doc, "4.2 Paper Reading", level=2)
    add_heading(doc, "4.2.1 论文名字", level=3)
    add_para(doc, "1、论文基本信息：包括题目，发表期刊，时间，作者单位，特别关注作者中是否有本领域知名学者。")
    add_para(doc, "2、这篇论文主要关注什么问题（摘录原文回答）？这个问题在你读这篇论文之前是什么认识？读完之后又是什么认识？")
    add_para(doc, "3、这篇论文是如何分析这个问题的（摘录原文回答）？是试图在前人基础上开展进行修补工作，还是完全从一个新的视角审视这个问题？")
    add_para(doc, "4、这篇论文解决论文采用的是什么技术框架？论文中的图是否清晰描述了他的方法（好的图可以保留）？创新性或者独到之处你认为体现在哪里？")
    add_para(doc, "5、论文如何采用实验论证提出方法有效性？在实验讨论环节关注了哪些问题？这些问题和他在 introduction 部分的描述是否有承接关系？是否对论文本身有提升意义？")
    add_para(doc, "6、摘录论文中你认为写的好的句子或者描述或者图表。")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
