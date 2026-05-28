# Stage1 LoRA Rank32 重跑评估报告（val1000 full metrics）

更新日期：2026-05-24

本报告记录 Stage1 多源遥感建筑 inpainting 预训练的 LoRA rank32 重跑结果。当前主评估已经从 `val300` 改为 `val1000`，并补齐 LPIPS、FID、KID、CMMD 指标。旧的 val300 结果只作为调试记录，不作为本轮主结论。

## 1. 实验目的

Stage1 的目标不是学习 xBD 灾损等级，而是让 Stable Diffusion Inpainting 先学习遥感建筑区域的补全先验：

| 字段 | 内容 |
| --- | --- |
| 输入图像 | 原始遥感 RGB 图像 |
| mask | building footprint / building mask |
| 训练目标 | 抹掉建筑区域后补全建筑外观 |
| prompt | `satellite image of buildings` |
| 后续用途 | 作为 Stage2 xBD 灾损生成微调的初始化先验 |

## 2. 训练数据

训练使用均衡抽样数据：

```text
data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl
```

| 数据集 | train | val | total |
| --- | ---: | ---: | ---: |
| SpaceNet2 | 2369 | 131 | 2500 |
| INRIA | 2379 | 121 | 2500 |
| WHU Building | 2370 | 130 | 2500 |
| total | 7118 | 382 | 7500 |

注意：`metadata_balanced2500.jsonl` 的 val 只有 382 张，因此本次 `val1000` 评估没有继续使用这个文件，而是使用全量整理后的验证集：

```text
data_store/stage1/processed/stage1_building_mix/metadata.jsonl
```

全量 `metadata.jsonl` 共 24756 张，其中 val split 为 1236 张。本次评估从该 val split 中取 1000 张。

## 3. 训练设置

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 训练脚本 | `stages/stage2_inpaint/train_full.py` |
| config | `configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps_rerun.yaml` |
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

训练量换算：

```text
1 optimizer step = 1 * 4 = 4 samples
24000 steps = 96000 sample visits
96000 / 7500 = 12.8 epoch-equivalent
```

训练耗时约 5.95 小时。LoRA checkpoint 已保存：

```text
output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps_rerun/
├── lora_checkpoints/checkpoint-2000/
├── ...
├── lora_checkpoints/checkpoint-24000/
└── final/
```

## 4. 评估设置

评估脚本：

```text
scripts/eval_lora_checkpoints_resumable.py
```

评估命令核心参数：

```text
--run_name lora_stage1_mix_rank32_balanced2500_24000steps_rerun_fullval
--metadata_path data_store/stage1/processed/stage1_building_mix/metadata.jsonl
--max_samples 1000
--include_final
--compute_lpips
--compute_fid_kid
--compute_cmmd
```

评估覆盖 checkpoint-2000 到 checkpoint-24000，以及 final。每个评估点生成 1000 张结果图并计算指标。

指标解释：

| 指标 | 趋势 | 含义 |
| --- | --- | --- |
| mask PSNR / SSIM | 越高越好 | mask 区域像素相似度 |
| mask L1 / LPIPS | 越低越好 | mask 区域重建误差和感知差异 |
| crop PSNR / SSIM | 越高越好 | 建筑局部 crop 的像素相似度 |
| crop LPIPS | 越低越好 | 建筑局部感知质量 |
| crop FID / KID / CMMD | 越低越好 | 生成建筑 crop 的分布质量 |

## 5. 指标收敛曲线

![rank32 val1000 metric convergence](../assets/stage1_lora_rank32_rerun_val1000_fullmetrics/metric_convergence_curves.png)

曲线数据文件：

```text
docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/metric_convergence_points.csv
docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/metric_convergence_points.json
```

## 6. val1000 指标结果

| checkpoint | mask PSNR | mask SSIM | mask L1 | mask LPIPS | crop PSNR | crop SSIM | crop LPIPS | crop FID | crop KID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000 | 14.2119 | 0.8248 | 0.1651 | 0.1704 | 21.5833 | 0.8276 | 0.1554 | 29.8640 | 0.002084 | 0.002163 |
| 4000 | 14.9992 | 0.8305 | 0.1531 | 0.1617 | 22.3706 | 0.8335 | 0.1462 | 27.2820 | 0.001428 | 0.002200 |
| 6000 | 15.0776 | 0.8314 | 0.1518 | 0.1613 | 22.4490 | 0.8346 | 0.1447 | 27.4517 | 0.001741 | 0.001886 |
| 8000 | 15.1518 | 0.8324 | 0.1501 | 0.1578 | 22.5232 | 0.8358 | 0.1433 | 26.5069 | 0.001228 | 0.001700 |
| 10000 | 14.9071 | 0.8286 | 0.1532 | 0.1613 | 22.2785 | 0.8320 | 0.1464 | 27.4687 | 0.001378 | 0.001875 |
| 12000 | 15.4322 | 0.8328 | 0.1467 | 0.1559 | 22.8036 | 0.8364 | 0.1404 | 26.0635 | 0.001449 | 0.001944 |
| 14000 | 15.4341 | 0.8341 | 0.1460 | 0.1557 | 22.8055 | 0.8376 | 0.1403 | 25.6701 | 0.001219 | 0.001824 |
| 16000 | 15.4237 | 0.8326 | 0.1459 | 0.1566 | 22.7950 | 0.8363 | 0.1408 | 26.2275 | 0.001579 | 0.001800 |
| 18000 | 15.2612 | 0.8328 | 0.1483 | 0.1564 | 22.6326 | 0.8361 | 0.1407 | 25.6101 | 0.001081 | 0.001797 |
| 20000 | **15.6388** | **0.8346** | **0.1439** | **0.1543** | **23.0102** | **0.8383** | **0.1383** | 25.5169 | **0.000925** | **0.001540** |
| 22000 | 15.4769 | 0.8334 | 0.1448 | 0.1551 | 22.8483 | 0.8371 | 0.1387 | 25.6021 | 0.001284 | 0.001735 |
| 24000 | 15.5310 | 0.8324 | 0.1449 | 0.1549 | 22.9024 | 0.8363 | 0.1400 | **25.2173** | 0.001164 | 0.001601 |
| final | 15.5310 | 0.8324 | 0.1449 | 0.1549 | 22.9024 | 0.8363 | 0.1400 | **25.2173** | 0.001211 | 0.001601 |

## 7. 可视化结果

以下可视化使用综合表现最好的 `checkpoint-20000`，每个数据集展示 8 张样本。每一行从左到右为：

```text
condition | mask | masked input | generated | target
```

### SpaceNet2

![spacenet2 checkpoint20000 val1000 samples](../assets/stage1_lora_rank32_rerun_val1000_fullmetrics/visuals_checkpoint20000/spacenet2_8samples_contact_sheet.png)

### INRIA

![inria checkpoint20000 val1000 samples](../assets/stage1_lora_rank32_rerun_val1000_fullmetrics/visuals_checkpoint20000/inria_8samples_contact_sheet.png)

### WHU Building

![whu checkpoint20000 val1000 samples](../assets/stage1_lora_rank32_rerun_val1000_fullmetrics/visuals_checkpoint20000/whu_8samples_contact_sheet.png)

## 8. 阶段性结论

1. rank32 LoRA 在 2000 到 20000 step 之间整体持续提升，mask/crop 的 PSNR、SSIM、L1、LPIPS 在 checkpoint-20000 达到本轮最佳。
2. 24000/final 的 crop FID 最低，但像素和感知主指标相对 checkpoint-20000 有轻微回落。说明继续训练到 24000 并没有带来稳定收益。
3. 当前建议把 `checkpoint-20000` 作为 Stage1 rank32 的主结果，用于论文表格、可视化和后续 Stage2 初始化对比；`final` 可以保留为补充结果。
4. 该实验只证明模型学到了一定的多源遥感建筑补全先验，还不能说明其已经会生成 xBD 的 minor / major / destroyed 灾损外观。灾损等级仍需要 Stage2 在 xBD 上继续训练并评估。

## 9. 输出索引

| 类型 | 路径 |
| --- | --- |
| rank32 LoRA checkpoints | `output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps_rerun/lora_checkpoints/` |
| final LoRA | `output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps_rerun/final/` |
| val1000 评估结果 | `results/evaluation/lora_stage1_mix_rank32_balanced2500_24000steps_rerun_fullval_*_val1000/` |
| 指标曲线和 CSV | `docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/` |
| checkpoint-20000 可视化 | `docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/visuals_checkpoint20000/` |
