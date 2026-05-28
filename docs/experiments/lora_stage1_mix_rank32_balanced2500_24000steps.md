# Stage1 多源建筑域 LoRA rank32 预训练总结

更新日期：2026-05-22

本文档总结当前 Stage1 多源建筑区域 inpainting 的 LoRA rank32 实验：数据如何组织、训练如何设置、loss 是否稳定、val300 如何评估、当前结果说明什么，以及后续 rank64 / Stage2 xBD 微调应如何接上。

这份文档对应的实验不是灾损生成实验本身，而是灾损生成前的遥感建筑域先验学习。它的目标是让 Stable Diffusion Inpainting 在 xBD 微调前先适应遥感图像中的建筑屋顶、边界、阴影和街区上下文。

## 1. 任务定义

当前实验属于 Stage1：多源遥感建筑区域 inpainting 预训练。

| 字段 | 内容 |
| --- | --- |
| condition image | 原始遥感 RGB 图像 |
| target image | 同一张原始遥感 RGB 图像 |
| mask | 建筑 footprint / building mask |
| prompt | `satellite image of buildings` |
| 训练目标 | 抹掉建筑区域后，让模型补全 mask 内建筑外观 |
| 预期作用 | 学遥感建筑域先验，而不是直接学习灾损变化 |

因此，本实验只能回答：

```text
LoRA rank32 是否能让 SD inpainting 学到多源遥感建筑补全能力？
```

它不能直接回答：

```text
模型是否已经会生成 xBD 的 minor / major / destroyed 灾后外观？
```

后者需要 Stage2 在 xBD pre/post 灾损数据上继续微调和验证。

## 2. 数据集组织

本实验使用已经整理好的 Stage1 多源建筑混合数据：

```text
data_store/stage1/processed/stage1_building_mix/
├── images/
├── masks/
├── metadata.jsonl
├── metadata_balanced2500.jsonl
└── summary_balanced2500.json
```

全量数据来源：

| 数据源 | 全量样本数 |
| --- | ---: |
| SpaceNet2 | 7923 |
| INRIA | 10678 |
| WHU Building | 6155 |
| total | 24756 |

本次训练使用 `metadata_balanced2500.jsonl`，即每个数据源抽取 2500 张：

| 数据源 | train | val | total |
| --- | ---: | ---: | ---: |
| SpaceNet2 | 2369 | 131 | 2500 |
| INRIA | 2379 | 121 | 2500 |
| WHU | 2370 | 130 | 2500 |
| total | 7118 | 382 | 7500 |

样本字段示例：

```json
{
  "condition_image": "images/xxx.png",
  "target_image": "images/xxx.png",
  "mask": "masks/xxx_building.png",
  "prompt": "satellite image of buildings",
  "dataset": "spacenet2|inria|whu",
  "split": "train|val",
  "image_id": "xxx",
  "mask_pixels": 12345
}
```

## 3. 训练设置

本轮没有继续使用 full UNet，而是使用 LoRA。原因是本机 RTX 4080 SUPER 只有约 16GB 显存，full UNet smoke test 已经接近显存上限，长训不稳定；LoRA 能在本机稳定训练，并保留后续 rank 对照空间。

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 训练脚本 | `stages/stage2_inpaint/train_full.py` |
| config | `configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps.yaml` |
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
| seed | 42 |

换算训练量：

```text
1 optimizer step = 1 * 4 = 4 samples
24000 steps = 96000 sample visits
96000 / 7500 = 12.8 epoch-equivalent
```

主要输出目录：

```text
output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps/
├── final/pytorch_lora_weights.safetensors
├── logs/stage2-inpaint/
├── hparams.yml
├── load_report.json
└── run_config.yaml
```

注意：为了清理磁盘，训练中间的 `checkpoint-*` 已删除；当前保留的是 final LoRA 权重，后续可用于 Stage2 初始化。

## 4. 训练 Loss

完整 24000 step 的 loss 曲线：

![rank32 loss](../assets/stage1_lora_rank32/loss_rank32_24000.png)

learning rate 曲线：

![rank32 lr](../assets/stage1_lora_rank32/lr_rank32_24000.png)

最后一个记录点：

| 项目 | 数值 |
| --- | ---: |
| last step | 24000 |
| last loss | 0.047182 |
| last lr | 0.00006000 |

按 4000 step 分段统计 loss：

| step 区间 | mean loss | median | p90 |
| --- | ---: | ---: | ---: |
| 1-4000 | 0.04807 | 0.01863 | 0.13217 |
| 4001-8000 | 0.04512 | 0.01662 | 0.12934 |
| 8001-12000 | 0.04709 | 0.01688 | 0.12850 |
| 12001-16000 | 0.04499 | 0.01637 | 0.12473 |
| 16001-20000 | 0.04558 | 0.01602 | 0.12733 |
| 20001-24000 | 0.04257 | 0.01656 | 0.12020 |

loss 观察：

- diffusion 训练的单点 loss 波动较大，这是随机 timestep、噪声强度、mask 面积和样本难度共同造成的正常现象。
- 分段 mean 和 p90 没有发散，最后 4000 step 的 mean loss 最低，说明 rank32 LoRA 训练过程稳定。
- loss 曲线只能说明训练没有崩，不能单独说明视觉质量或建筑补全质量；最终判断仍要看固定 val set 的生成指标和可视化。

## 5. 验证与评价方式

正式评估使用 `metadata_balanced2500.jsonl` 的 val split，从 382 张 val 样本中抽取 300 张，按数据源分层：

| 数据源 | val300 样本数 | mask_pixels 均值 |
| --- | ---: | ---: |
| SpaceNet2 | 100 | 89298 |
| INRIA | 100 | 54619 |
| WHU | 100 | 50554 |

生成设置：

| 项目 | 设置 |
| --- | --- |
| split | val |
| max samples | 300 |
| stratify field | dataset |
| seed | 42 |
| resolution | 512 |
| inference steps | 30 |
| guidance scale | 1.0 |
| strength | 1.0 |
| prompt | `aerial satellite image of buildings` |

评估输出目录：

```text
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_final_val300/
├── generated/
├── panels/
├── eval_index.jsonl
├── generation_summary.json
└── metrics.json
```

panel 的 5 列含义：

```text
condition | mask | masked input | generated | target
```

由于 Stage1 是自监督 inpainting，`condition == target`。评价时应重点看：

| 区域 | 作用 |
| --- | --- |
| mask | 模型真正生成的建筑区域 |
| crop | mask 外接框加 padding，能同时看建筑和周围上下文 |
| global | 全图指标，容易被未变化背景稀释，只作辅助 |
| outside | 当前生成后强制 composite，mask 外保持原图，所以 outside 指标天然完美 |

## 6. 指标结果

### 6.1 指标收敛曲线说明

这里目前没有画类似 SpaceNet2 文档中 `base + checkpoint-1000 ... checkpoint-9000` 的评估指标收敛曲线，原因不是评估口径不需要，而是本轮 rank32 的中间 `checkpoint-*` 已经在磁盘清理时删除，当前只保留了 `final/pytorch_lora_weights.safetensors`。因此 rank32 现在只能报告 `final@24000` 的 val300 单点评估，不能反推出真实的 checkpoint 指标趋势。

后续 rank64 / rank ablation 已经改为保存轻量 LoRA checkpoint：

```text
output/stage2/pretrain/lora_rank_sweep/<run_name>/lora_checkpoints/checkpoint-2000/
output/stage2/pretrain/lora_rank_sweep/<run_name>/lora_checkpoints/checkpoint-4000/
...
output/stage2/pretrain/lora_rank_sweep/<run_name>/lora_checkpoints/checkpoint-24000/
```

这些 checkpoint 会逐点评估并补齐以下曲线：

| 指标 | 趋势 | 说明 |
| --- | --- | --- |
| mask PSNR / SSIM | 越高越好 | mask 区域像素级和结构相似度 |
| mask L1 | 越低越好 | mask 区域重建误差 |
| crop PSNR / SSIM | 越高越好 | 建筑及上下文区域质量 |
| global PSNR / SSIM | 越高越好 | 全图辅助指标，受背景稀释明显 |

rank32 当前这一版不要把 loss 曲线当作指标收敛曲线使用；它只能说明优化过程是否稳定，不能替代 checkpoint 级生成评估。

对应评估脚本已补上：

```text
scripts/run_lora_checkpoint_sweep.py
```

rank64 跑完后，用这个脚本对 `lora_checkpoints/checkpoint-*` 逐点评估，即可生成 `metric_convergence_curves.png` 和 `metric_convergence_points.csv`。

推荐命令：

```powershell
D:\anaconda3\python.exe scripts/run_lora_checkpoint_sweep.py `
  --run_name lora_stage1_mix_rank64_balanced2500_24000steps `
  --run_root output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps `
  --plot_dir docs/assets/stage1_lora_rank64 `
  --include_final `
  --overwrite
```

### 6.2 final@24000 单点评估

val300 总体指标：

| 指标 | mean | std | n |
| --- | ---: | ---: | ---: |
| global PSNR | 23.6987 | 6.0088 | 300 |
| global SSIM | 0.8531 | 0.1107 | 300 |
| crop PSNR | 23.1980 | 5.6695 | 300 |
| crop SSIM | 0.8465 | 0.1069 | 300 |
| mask PSNR | 15.5607 | 4.3468 | 300 |
| mask SSIM | 0.8429 | 0.1140 | 300 |
| mask L1 | 0.1438 | 0.0646 | 300 |
| outside L1 | 0.0000 | 0.0000 | 300 |
| outside SSIM | 1.0000 | 0.0000 | 300 |

按 mask 面积分桶：

| mask area bucket | mask PSNR | mask SSIM | mask L1 | n |
| --- | ---: | ---: | ---: | ---: |
| medium | 17.2896 | 0.8647 | 0.1151 | 8 |
| large | 15.5133 | 0.8423 | 0.1446 | 292 |

指标解释：

- mask PSNR 明显低于 global/crop PSNR，说明全图指标会被大量未变化背景抬高，不能作为主结论。
- outside L1 为 0、outside SSIM 为 1 是预期结果，因为生成结果在 mask 外被 composite 回原图。
- mask SSIM 约 0.843，说明结构相似度尚可；mask L1 约 0.144，说明局部纹理和颜色仍有明显误差。
- 当前没有 base / rank64 / full mix 的同口径 val300 对照，因此不能说 rank32 已经最优，只能说该设置训练稳定且生成链路可用。

## 7. 可视化结果

下图从 val300 中按数据源选取代表样本：SpaceNet2、INRIA、WHU 各 4 张。

![rank32 val300 contact sheet](../assets/stage1_lora_rank32/contact_sheet_val300_by_dataset.png)

可视化阅读方式：

- 第 1 列是原图。
- 第 2 列是建筑 mask。
- 第 3 列是 mask 区域置黑后的输入。
- 第 4 列是 composite 后生成图，即 mask 内来自模型，mask 外保持原图。
- 第 5 列是 target。Stage1 中 target 与 condition 是同一张图。

当前肉眼观察应重点关注：

- mask 内是否补出建筑纹理，而不是纯噪声或大块色斑。
- 建筑边缘是否能和道路、阴影、周围屋顶自然衔接。
- 不同数据源风格是否都能处理，尤其是 INRIA 与 WHU 的尺度和色彩差异。

## 8. 阶段性结论

本实验的结论可以概括为：

1. rank32 LoRA 在 4080 上可以稳定完成 24000 step，多源建筑域预训练链路已经跑通。
2. balanced2500 的 12.8 epoch-equivalent 没有出现 loss 发散，最后阶段 loss 仍略有下降。
3. val300 评估显示模型对 mask 区域有一定结构补全能力，但局部像素误差仍明显。
4. 目前缺少同口径对照，尤其是 rank64、rank16、base model、SpaceNet2-only/full mix；并且 rank32 中间 checkpoint 已删除，无法补画指标收敛曲线，因此这份结果只能作为 Stage1 LoRA rank32 final baseline。
5. 该 final LoRA 可以作为 Stage2 xBD damage prompt 微调的初始化候选，但在写论文结论前必须补上 rank 对照和 Stage2 下游验证。

## 9. 已保留产物

训练配置：

```text
configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps.yaml
```

final LoRA：

```text
output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps/final/pytorch_lora_weights.safetensors
```

训练曲线：

```text
results/training_curves/lora_stage1_mix_rank32_balanced2500_24000steps/loss.csv
results/training_curves/lora_stage1_mix_rank32_balanced2500_24000steps/loss.png
results/training_curves/lora_stage1_mix_rank32_balanced2500_24000steps/lr.csv
results/training_curves/lora_stage1_mix_rank32_balanced2500_24000steps/lr.png
```

评估结果：

```text
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_final_val300/eval_index.jsonl
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_final_val300/generation_summary.json
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_final_val300/metrics.json
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_final_val300/generated/
results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_final_val300/panels/
```

文档图：

```text
docs/assets/stage1_lora_rank32/loss_rank32_24000.png
docs/assets/stage1_lora_rank32/lr_rank32_24000.png
docs/assets/stage1_lora_rank32/contact_sheet_val300_by_dataset.png
```

未保留产物：

```text
output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps/checkpoints/checkpoint-*
```

这些中间 checkpoint 已删除，所以 rank32 无法补做 checkpoint 级指标收敛曲线。

## 10. 下一步

优先级从高到低：

1. 跑同设置的 rank64，使用相同 balanced2500 和 val300 评估，并保留 `lora_checkpoints/checkpoint-*`，补齐 mask/crop/global 指标收敛曲线。
2. 视时间补 rank16 或 rank8，形成 rank ablation 表。
3. 用 rank32 final LoRA 初始化 Stage2 xBD damage prompt 微调。
4. Stage2 至少比较 empty prompt、damage prompt、short damage id 三种条件。
5. Stage3 生成 synthetic pairs，做 real-only / synthetic-only / real+synthetic 下游验证。
