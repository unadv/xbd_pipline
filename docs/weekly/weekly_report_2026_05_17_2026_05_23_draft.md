# 周报_张秋爽_0523 草稿

时间：2026年05月17日-2026年05月23日

## 1、本周工作聚焦

### 1.1 上周问题解决情况

上周已经完成 SpaceNet2 遥感建筑域预训练和 xBD 空文本 full UNet 微调的首轮闭环，并初步跑通 mask、crop、global 三个层级的 inpainting 评价体系。但实验仍存在三个问题：第一，Stage1 只使用 SpaceNet2，遥感建筑域来源偏单一；第二，xBD 空文本微调缺少显式 damage 条件，模型难以区分 minor、major、destroyed 等损毁等级；第三，首轮实验缺少 LoRA rank 对比和 checkpoint 级指标收敛曲线，不足以支撑论文中的参数选择。

本周围绕这些问题，将 Stage1 从 SpaceNet2 单源预训练扩展为 SpaceNet2、INRIA、WHU Building 三源建筑 inpainting 预训练，并将训练方式从 full UNet 调整为 LoRA 训练，以适应本机 RTX 4080 SUPER 16GB 显存限制。同时重新设计了 checkpoint 保存和固定验证集评估流程，为后续 rank32、rank64、rank16 对比实验提供统一评估协议。

### 1.2 一句话总结本周进展

完成 Stage1 多源建筑域 LoRA 预训练数据构建与 rank32 首轮实验，确认 LoRA 在 4080 单卡上可稳定训练，并补齐了轻量 LoRA checkpoint、val300 固定评估、指标收敛曲线和可视化文档的实验流程。

## 2、问题凝练与解决过程

### 2.1 研究

#### 2.1.1 问题描述

当前课题目标是构建面向 xBD 建筑损毁生成与下游变化检测增强的 inpainting 模型。直接在 xBD 上训练存在两个主要困难：一是 xBD 损毁样本数量有限，且不同灾损等级分布不均；二是建筑损毁区域在整幅遥感图像中占比小，全图指标容易被未变化背景稀释。因此，本周将实验路线进一步拆分为三个阶段：

1. Stage1：多源遥感建筑区域 inpainting 预训练，学习建筑屋顶、边界、阴影和周边上下文先验。
2. Stage2：基于 xBD pre/post 图像和损毁等级 mask，进行 damage prompt 条件微调。
3. Stage3：将生成的 synthetic pre/post pairs 用于下游变化检测或损毁评估，验证生成数据是否真正有助于任务性能。

本周重点解决 Stage1：模型是否能先学会“补全遥感建筑”，以及如何用 checkpoint 级指标判断训练是否收敛。

#### 2.1.2 问题分析

- 单源 SpaceNet2 虽然适合建筑 footprint inpainting，但建筑风格、分辨率、城市纹理相对有限，不足以作为 xBD 灾损生成前的泛化建筑先验。
- INRIA 和 WHU Building 可以补充不同城市、不同屋顶尺度和不同影像风格，因此更适合作为 Stage1 多源建筑域预训练数据。
- 本机 RTX 4080 SUPER 约 16GB 显存，full UNet 长训风险较高；LoRA 能降低显存压力，并保留 rank ablation 空间。
- diffusion 训练 loss 波动较大，不能单独作为模型质量判断依据；必须固定验证集，按 checkpoint 生成图像并计算 mask/crop/global 指标。
- Stage1 的评价重点应放在 mask 和 mask-centered crop，global 指标只能辅助判断，因为全图背景大部分没有变化，容易抬高 PSNR/SSIM。

#### 2.1.3 解决思路

本周采用“多源建筑 LoRA 预训练 + 固定 val300 checkpoint 评估”的路线：

- 数据层面：构建 SpaceNet2、INRIA、WHU Building 三源混合数据，每个数据源抽取 2500 张，形成 balanced2500 训练集。
- 训练层面：使用 Stable Diffusion Inpainting 作为 base model，仅训练 UNet attention 层 LoRA，先跑 rank32，再准备 rank64 对比实验。
- 评估层面：每 2000 step 保存轻量 LoRA checkpoint，对每个 checkpoint 使用同一组 val300 样本生成图像，计算 mask/crop/global 指标并绘制收敛曲线。
- 文档层面：每个实验固定记录数据来源、训练参数、训练量换算、指标结果、可视化样本和阶段性结论。

#### 2.1.4 解决方案

（1）Stage1 多源建筑 inpainting 数据构建

Stage1 数据已整理为：

```text
data_store/stage1/processed/stage1_building_mix/
```

全量数据来源：

| 数据源 | 样本数 |
| --- | ---: |
| SpaceNet2 | 7923 |
| INRIA | 10678 |
| WHU Building | 6155 |
| total | 24756 |

本周训练使用 balanced2500，即每个数据源抽取 2500 张：

| 数据源 | train | val | total |
| --- | ---: | ---: | ---: |
| SpaceNet2 | 2369 | 131 | 2500 |
| INRIA | 2379 | 121 | 2500 |
| WHU Building | 2370 | 130 | 2500 |
| total | 7118 | 382 | 7500 |

样本形式为自监督 inpainting：

| 字段 | 内容 |
| --- | --- |
| condition image | 原始遥感 RGB 图像 |
| target image | 同一张遥感 RGB 图像 |
| mask | 建筑 footprint / building mask |
| prompt | `satellite image of buildings` |
| 训练目标 | 抹掉建筑区域后补全建筑外观 |

（2）Stage1 rank32 LoRA 首轮实验

训练设置：

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| train mode | LoRA |
| LoRA rank | 32 |
| resolution | 512 |
| batch size | 1 |
| gradient accumulation | 4 |
| effective batch | 4 samples / optimizer step |
| max train steps | 24000 |
| learning rate | `6e-5` |
| scheduler | constant |
| mixed precision | fp16 |

训练量换算：

```text
1 optimizer step = 4 samples
24000 steps = 96000 sample visits
96000 / 7500 = 12.8 epoch-equivalent
```

首轮 rank32 final@24000 在 val300 上的指标如下：

| 指标 | mean | std | n |
| --- | ---: | ---: | ---: |
| global PSNR | 23.6987 | 6.0088 | 300 |
| global SSIM | 0.8531 | 0.1107 | 300 |
| crop PSNR | 23.1980 | 5.6695 | 300 |
| crop SSIM | 0.8465 | 0.1069 | 300 |
| mask PSNR | 15.5607 | 4.3468 | 300 |
| mask SSIM | 0.8429 | 0.1140 | 300 |
| mask L1 | 0.1438 | 0.0646 | 300 |

该结果说明 rank32 LoRA 已具备一定建筑区域补全能力，但首轮实验只保留了 final LoRA，中间 checkpoint 被清理，无法补画真实指标收敛曲线。因此本周重跑 rank32，并修改训练脚本，使后续实验都保存轻量 LoRA checkpoint。

（3）rank32 重跑与 checkpoint 级评估

rank32 重跑已完成训练：

| 项目 | 内容 |
| --- | --- |
| 输出目录 | `output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps_rerun/` |
| 训练步数 | 24000 |
| 实际训练耗时 | 约 5.95 小时 |
| checkpoint | `checkpoint-2000` 到 `checkpoint-24000`，每 2000 step 一个 |
| final LoRA | 已保存 |

当前正在补充 checkpoint 级 val300 评估。已完成 `checkpoint-2000` 的 300 张生成图像，输出目录为：

```text
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_rerun_2000_val300/generated/
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_rerun_2000_val300/panels/
```

当前 `checkpoint-2000` 的可视化示例如下，每个数据集选 4 张验证样本，列顺序为 condition / mask / masked input / generated / target。

SpaceNet2 生成对比：

![SpaceNet2 checkpoint-2000 visual examples](../assets/weekly_0523_rank32_ckpt2000_visuals/spacenet2_4samples_contact_sheet.png)

INRIA 生成对比：

![INRIA checkpoint-2000 visual examples](../assets/weekly_0523_rank32_ckpt2000_visuals/inria_4samples_contact_sheet.png)

WHU Building 生成对比：

![WHU checkpoint-2000 visual examples](../assets/weekly_0523_rank32_ckpt2000_visuals/whu_4samples_contact_sheet.png)

后续评估将继续生成：

```text
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_rerun_4000_val300/
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_rerun_6000_val300/
...
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_rerun_final_val300/
```

待全部 checkpoint 评估完成后，将绘制 mask PSNR、mask SSIM、mask L1、crop PSNR、crop SSIM、global PSNR、global SSIM 等指标随 step 变化的收敛曲线。

（4）边训练边评估机制

本周新增 checkpoint watcher：

```text
scripts/watch_lora_checkpoint_eval.py
```

后续实验默认使用 val300 边训练边评估：训练脚本每 2000 step 保存一个 LoRA checkpoint，watcher 进程发现新 checkpoint 后立即生成 val300 图像并计算指标。这样可以避免训练完成后才开始逐点评估，也能在训练过程中观察 checkpoint 质量变化。

（5）rank64 对比实验准备

已准备 rank64 同口径实验：

```text
configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml
scripts/run_rank64_full_pipeline.ps1
scripts/run_rank64_full_pipeline.sh
```

rank64 将使用与 rank32 相同的数据、训练步数、学习率和 val300 评估协议，用于判断 LoRA 容量是否限制 Stage1 建筑补全能力。

#### 2.1.5 结果与反思

- 多源建筑数据比单一 SpaceNet2 更适合作为 xBD 灾损生成前的遥感建筑先验，能够覆盖更多城市纹理和屋顶外观。
- LoRA 训练适合当前 4080 单卡实验，rank32 能稳定完成 24000 step，并保留 rank 对比空间。
- 首轮 rank32 final 指标显示模型具备一定建筑补全能力，但仅有 final 单点不足以判断最佳 checkpoint，必须补齐 checkpoint 级收敛曲线。
- 后续论文实验不应只报告 loss 曲线；需要固定验证集、固定采样种子和固定可视化样本，比较不同 checkpoint 和不同 rank。
- Stage2 更适合先使用 damage prompt 建立 baseline，再进一步比较 damage id 或更结构化的损毁条件控制方式。

## 3、下一步计划

### 3.1 组会讨论情况

本周需要重点讨论三个问题：

1. Stage1 是否先固定 balanced2500 完成 rank32/rank64/rank16 对比，还是进一步扩大每个数据源的样本量。
2. Stage2 条件控制方式优先使用 damage prompt，还是直接设计 damage id。
3. Stage3 下游验证使用哪一个变化检测或损毁评估模型作为主实验 baseline。

### 3.2 根据组会制定的下一步计划

下周计划：

1. 完成 rank32 rerun 的 checkpoint 级 val300 指标评估，生成指标收敛曲线和每个数据集 8 张清晰可视化图。
2. 启动 rank64 同口径实验，使用相同 balanced2500、24000 step、val300 和 checkpoint 评估协议。
3. 根据 rank32/rank64 曲线判断 LoRA rank 是否是瓶颈，必要时补充 rank16 实验。
4. 启动 Stage2 xBD damage prompt 微调实验，优先使用 Stage1 LoRA final 或最优 checkpoint 初始化。
5. 设计 Stage3 下游验证实验，比较 real-only、synthetic-only、real+synthetic 三组设置。
