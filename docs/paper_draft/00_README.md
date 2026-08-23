---
title: 论文初稿框架 - 入口
tags: [paper-draft, index]
created: 2026-06-04
---

# 论文初稿框架

## 工作标题（候选）

1. **面向小样本与类别不平衡的反事实条件扩散合成方法及其在灾后建筑损毁评估中的应用**
2. Counterfactual Conditional Diffusion Inpainting for Sample-Efficient and Class-Balanced Building Damage Assessment from Bi-temporal Remote Sensing Images
3. **反事实建筑损毁合成：面向灾后变化检测的小样本增强方法**

## 投稿目标（按相关度）

| 期刊 | 影响因子 | 相关度 | 主要审稿口味 |
| --- | ---:| --- | --- |
| ISPRS J. Photogramm. RS | 12+ | ★★★ | 偏重方法贡献 + 充分实验 |
| IEEE TGRS | 8+ | ★★★ | 严谨方法 + 公开数据集 SOTA |
| Remote Sensing of Environment | 11+ | ★★ | 应用驱动，对方法泛化要求高 |
| IEEE JSTARS | 5+ | ★★ | 兜底投稿 |

## 篇章结构（按 ISPRS J. 模板）

| 章节 | 文件 | 状态 |
| --- | --- | --- |
| Abstract + Highlights | [[01_摘要]] | 框架 |
| 1. Introduction | [[02_引言]] | 框架 |
| 2. Related Work | [[03_相关工作]] | 框架 |
| 3. Methodology | [[04_方法]] | 框架 |
| 4. Experiments | [[05_实验]] | 框架（含已有实验数据）|
| 5. Discussion | [[06_讨论]] | 框架 |
| 6. Conclusion | [[07_结论]] | 框架 |

## 三大核心 contribution（写作时反复强调）

| ID | Contribution | 实验证据 |
| --- | --- | --- |
| **C1** | 多源遥感建筑域 inpainting 预训练 + xBD 灾损条件微调的两阶段路线，复用预训练 SD inpainting 权重 | Stage1 mask PSNR +9.6% (15.53→17.03); Stage2 destroyed 类 mask PSNR 超 pre baseline |
| **C2** | 面向 xBD 协议矛盾的工程修复：composite target + mask-aware crop + damage prompt 三件套 | Stage2 训练协议正确，模型学到 destroyed 真实损毁外观 |
| **C3 ★** | **反事实合成增强**：把 no_damage 建筑直接"画成"损毁建筑，针对性扩充少数类样本 | **E3 final_f1 0.4839→0.6663 (+37.7%)；F1_minor +177%；F1_major +35%** |
| **C4** | mask / crop / global 分层 + 像素/感知/分布三类指标 + 按 damage_level 分组的评价框架 | Stage1 9 指标曲线 + Stage2 destroyed 类对比 pre baseline |
| **C5** | 小样本场景下合成数据的边际增益曲线 | G1'/G2'/G3' 1%/5%/10% real + synth 待补 |

## 实验数据库（持续更新）

### Stage1 主结果
- 训练数据：**29408** 张 1024 patch（SpaceNet2 7923 + INRIA 10678 + WHU 6155 + xBD-pre 4652）
- 训练：Full UNet, 70000 steps, batch=4, lr=1e-5, fp16
- 最优 checkpoint：**ckpt-55000** (epoch 8)
- mask PSNR: 17.03（baseline 15.53）; crop FID: 66.11→62.32（epoch 9 最优）

### Stage2 主结果
- 训练数据：xBD train+tier3 by_damage = **5605** 样本，composite target + damage prompt
- 训练：Full UNet, 10000 steps, lr=5e-6, mask-aware crop 1024→512
- 最优 checkpoint：**ckpt-7000**
- destroyed 类 mask PSNR 16.04 > pre baseline 15.28
- minor / major 上 pre baseline 强（数据特性，论文中坦白说明）

### Stage3 主结果（持续更新）
- **E1 (real-only)**：xView2 final_f1 **0.4839**
- **E3 (real + synth) ★**：xView2 final_f1 **0.6663** (**+37.7%**)
  - F1_minor 0.1398 → 0.3881 (+177%)
  - F1_major 0.4492 → 0.6061 (+35%)
  - F1_destroyed 0.7545 → 0.7558 (持平，real 已饱和)
- G1' / G2' / G3' (1/5/10% real + synth): 待补
- E2 / G1 / G2 / G3 baselines: 待补

## 关键文献（论文中必引）

详见 `docs/paper_library/01_必引核心.md`

| 类别 | 文献 |
| --- | --- |
| 数据集 | xBD (Gupta 2019), BRIGHT |
| 下游 baseline | ChangeOS (Zheng 2021 RSE) |
| 直接对照 | B3-CDG, DisasterGAN, ChangeAnywhere, ChangeDiff, Sun 2025 MCFWGAN, HySCDG, ChangeBridge, Changen2 |
| 基础模型 | LDM (Rombach 2022), DDPM (Ho 2020), SD Inpainting, SmartBrush, PowerPaint |
| 评价指标 | LPIPS, FID, KID, CMMD |

## 写作约定

1. **统一术语**：reference image / target image / mask / damage level / counterfactual synthesis
2. **数学符号**：x_pre, x_post, m (mask), c (condition), y (label)
3. **方法命名**：暂用 "CFDS-BDA"（Counterfactual Diffusion Synthesis for Building Damage Assessment）作占位名
4. **图表风格**：mask PSNR、F1 等带 95% 置信区间；FID 标注样本数
5. **章节编号**：ISPRS 风格，二级编号 1.1 / 2.1 / 3.1
