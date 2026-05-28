# Stage2 LoRA32 xBD+EBD 损毁生成训练评估记录

## 1. 实验目的

本实验在 Stage1 建筑补全 LoRA32 的基础上，继续训练 Stage2 灾损生成模型。训练目标是让模型在给定灾前影像和损毁建筑 mask 时，根据损毁等级 prompt 生成灾后建筑区域。

本轮重点验证：

- xBD 与 EBD 混合训练是否能提高损毁 inpainting 质量。
- 使用 `damage prompt` 区分 `minor / major / destroyed` 是否可行。
- Stage1 LoRA32 初始化后，用小学习率继续训练是否稳定。

## 2. 训练配置

| 项目 | 配置 |
| --- | --- |
| 配置文件 | `configs/stage2/finetune/xbd_ebd_balanced_min256_damage_prompt_from_stage1_lora_rank32_lr6e-7_12000steps.yaml` |
| 初始化 | Stage1 LoRA32 `checkpoint-20000` |
| 训练模式 | LoRA |
| rank | 32 |
| 学习率 | `6e-7` |
| batch size | 1 |
| gradient accumulation | 4 |
| 每个 optimizer step 等效样本数 | 4 |
| max steps | 12000 |
| 等效样本访问量 | 48000 |
| 等效 epoch | 约 9.5 epoch |
| 分辨率 | 512 |
| mixed precision | fp16 |
| 最终权重 | `output/stage2/finetune/xbd_ebd_balanced_min256_damage_prompt_stage1_lora_rank32_lr6e-7_12000steps/final/pytorch_lora_weights.safetensors` |

训练已完成，`checkpoint-12000` 与 `final` 均已保存。

## 3. 数据集

训练使用混合后的 xBD + EBD balanced 数据：

`data_store/stage2/processed/xbd_ebd_by_damage_all_levels/splits/metadata_train_balanced_source_damage_min256_prompt.jsonl`

训练样本共 5044 条：

| 来源 / 等级 | 数量 |
| --- | ---: |
| xBD | 2494 |
| EBD | 2550 |
| minor | 1700 |
| major | 1665 |
| destroyed | 1679 |

训练集做了最小 mask 面积筛选：`min_mask_pixels >= 256`。评估使用 hold 集：

`data_store/stage2/processed/xbd_ebd_by_damage_all_levels/splits/metadata_hold_damage_prompt.jsonl`

## 4. 边训边评估

边训边评估后续已经补齐 `checkpoint-1000` 到 `checkpoint-12000`，每 1000 step 一个评估点。`final` 与 `checkpoint-12000` 是同一份权重，因此收敛曲线中不再重复绘制 final。

![hold180 full metric convergence](../assets/stage2_lora32_xbd_ebd_hold180_from1000/metric_convergence_curves_fullmetrics.png)

曲线数据：

`docs/assets/stage2_lora32_xbd_ebd_hold180_from1000/metric_convergence_points_fullmetrics.csv`

从 hold180 小评估看，主要像素指标在 `checkpoint-4000` 附近达到峰值：`mask PSNR`、`mask SSIM`、`mask L1`、`crop PSNR`、`global PSNR/SSIM` 均在 4000 step 最优或接近最优。分布指标没有支持继续训练：`crop FID` 在 1000 step 最低，`crop CMMD` 在 2000 step 最低，之后整体走高。`4000 -> 12000` 期间 `mask PSNR`、`crop PSNR` 回落，`mask L1`、`mask LPIPS`、`crop FID`、`crop CMMD` 整体变差，说明继续训练没有带来更好的生成质量。

## 5. val1000 Full Metrics

正式评估目录：

`results/evaluation/xbd_ebd_balanced_min256_damage_prompt_stage1_lora_rank32_lr6e-7_12000steps_final_val1000_fullmetrics`

评估样本数：1000。指标已包含 LPIPS、FID、KID、CMMD。

| 指标 | 数值 | 趋势 |
| --- | ---: | --- |
| mask PSNR | 13.6065 | 越高越好 |
| mask SSIM | 0.7830 | 越高越好 |
| mask L1 | 0.1833 | 越低越好 |
| mask LPIPS | 0.0318 | 越低越好 |
| crop PSNR | 16.9298 | 越高越好 |
| crop SSIM | 0.3095 | 越高越好 |
| crop LPIPS | 0.4327 | 越低越好 |
| crop FID | 75.7796 | 越低越好 |
| crop KID | 0.0231 | 越低越好 |
| crop CMMD | 0.0113 | 越低越好 |
| global FID | 84.5151 | 越低越好 |
| global CMMD | 0.0092 | 越低越好 |

按损毁等级拆分：

| damage level | n | mask PSNR | mask SSIM | mask L1 | mask LPIPS | crop LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| destroyed | 334 | 14.2442 | 0.7807 | 0.1724 | 0.0225 | 0.4288 |
| major | 333 | 13.2090 | 0.7896 | 0.1891 | 0.0322 | 0.4383 |
| minor | 333 | 13.3644 | 0.7788 | 0.1883 | 0.0408 | 0.4311 |

对比 condition/pre baseline：

| 指标 | generated | condition baseline |
| --- | ---: | ---: |
| crop FID | 75.7796 | 74.4498 |
| crop CMMD | 0.0113 | 0.0097 |

这一点说明，按当前评价方式，生成结果在 crop 分布指标上还没有超过直接使用灾前影像的 baseline。也就是说模型并没有稳定学到“把灾前建筑改成目标灾损状态”的分布迁移，更多时候仍接近保持原图或产生较弱局部变化。

## 6. 可视化结果

下图每行依次为：`pre / mask / masked / generated / target`。

### Minor

![minor 8 samples](../assets/stage2_lora32_xbd_ebd_final_val1000_fullmetrics/minor_8samples_contact_sheet.png)

### Major

![major 8 samples](../assets/stage2_lora32_xbd_ebd_final_val1000_fullmetrics/major_8samples_contact_sheet.png)

### Destroyed

![destroyed 8 samples](../assets/stage2_lora32_xbd_ebd_final_val1000_fullmetrics/destroyed_8samples_contact_sheet.png)

## 7. 阶段性结论

1. Stage2 LoRA32 跑通了 xBD + EBD 混合训练和 damage prompt 评估流程，训练、checkpoint、val1000 full metrics 和可视化均已落盘。
2. 这轮训练没有明显优于 condition baseline，尤其是 `crop FID` 和 `crop CMMD` 都略差于直接使用灾前影像。
3. `1000 -> 12000` 的 hold180 曲线显示 4000 step 左右已经达到主要像素指标峰值，之后继续训练没有带来收益，当前不建议直接沿着同一设置继续加 step。
4. 可视化上，模型在小 mask 或背景占比大的样本中更容易保持原图；对明显灾损纹理、洪水/坍塌等结构变化的生成仍偏弱。
5. 下一步更值得优先调整训练目标和数据筛选，而不是盲目加 rank 或继续训练。

## 8. 下一步建议

优先做三个改动：

1. 加强样本筛选：提高 mask 面积阈值，或单独建立“大 mask / 清晰建筑 / 明确灾损”子集。
2. 调整 prompt 和采样：保留 damage prompt，但减少过宽泛的自然灾害背景描述，让模型更聚焦建筑损毁形态。
3. 做对照实验：同样数据上训练 LoRA64 或更高学习率小实验，但必须和 condition baseline、Stage1-only baseline 一起比较。

如果只选一个下一步，我建议先做“高质量 damage 子集 + LoRA32 小步复训”，而不是直接继续当前 12000 step。
