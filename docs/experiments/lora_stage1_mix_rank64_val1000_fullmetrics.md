# Stage1 LoRA Rank64 训练评估报告（val1000 full metrics）

更新日期：2026-05-25

本报告记录 `lora_stage1_mix_rank64_balanced2500_24000steps` 的训练和 val1000 全指标评估结果。评估覆盖每 2000 step 保存的 LoRA checkpoint，并包含 final 权重。

## 1. 实验目的

Stage1 的目标是学习多源遥感建筑区域的 inpainting 先验，为后续 Stage2 xBD 灾损生成微调提供初始化。该阶段只评估建筑补全质量，不直接判断 minor / major / destroyed 等灾损等级生成能力。

## 2. 数据设置

- 训练 metadata：`data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl`
- 训练数据：SpaceNet2、INRIA、WHU Building 各 2500 张，总计 7500 张。
- 评估数据：`metadata.jsonl` 的 val split 抽取 1000 张，不使用 balanced2500 内部只有 382 张的 val。

| 数据集 | train | val | total |
| --- | ---: | ---: | ---: |
| spacenet2 | 2369 | 131 | 2500 |
| inria | 2379 | 121 | 2500 |
| whu | 2370 | 130 | 2500 |
| total | 7118 | 382 | 7500 |

## 3. 训练参数

| 参数 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| train mode | `lora` |
| LoRA rank | `64` |
| resolution | `512` |
| batch size | `1` |
| gradient accumulation | `4` |
| effective batch | `4` samples / optimizer step |
| max train steps | `24000` |
| sample visits | `96000` |
| epoch equivalent | `12.80` |
| learning rate | `6e-05` |
| scheduler | `constant` |
| mixed precision | `fp16` |
| checkpoint interval | `2000` steps |

## 4. 训练曲线

![loss](E:/xbd_pipeline_v4 (2)/xbd_pipeline_v4/docs/assets/stage1_lora_rank64_val1000_fullmetrics/loss.png)

![lr](E:/xbd_pipeline_v4 (2)/xbd_pipeline_v4/docs/assets/stage1_lora_rank64_val1000_fullmetrics/lr.png)

## 5. 指标收敛曲线

![metric convergence](E:/xbd_pipeline_v4 (2)/xbd_pipeline_v4/docs/assets/stage1_lora_rank64_val1000_fullmetrics/metric_convergence_curves.png)

完整曲线数据：

- `docs/assets/stage1_lora_rank64_val1000_fullmetrics/metric_convergence_points.csv`
- `docs/assets/stage1_lora_rank64_val1000_fullmetrics/metric_convergence_points.json`

## 6. val1000 指标结果

| checkpoint | mask PSNR | mask SSIM | mask L1 | mask LPIPS | crop PSNR | crop SSIM | crop LPIPS | crop FID | crop KID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000 | 14.6674 | 0.8272 | 0.1577 | 0.1666 | 22.0388 | 0.8303 | 0.1518 | 28.9402 | 0.002228 | 0.002068 |
| 4000 | 15.0735 | 0.8291 | 0.1520 | 0.1591 | 22.4449 | 0.8328 | 0.1452 | 27.3260 | 0.001948 | 0.001832 |
| 6000 | 15.4337 | 0.8331 | 0.1470 | 0.1578 | 22.8050 | 0.8365 | 0.1416 | 26.1715 | 0.001561 | 0.002142 |
| 8000 | 15.3408 | 0.8316 | 0.1485 | 0.1569 | 22.7122 | 0.8353 | 0.1428 | 26.4918 | 0.001348 | 0.001859 |
| 10000 | 15.3840 | 0.8325 | 0.1467 | 0.1577 | 22.7554 | 0.8359 | 0.1420 | 26.6038 | 0.001407 | 0.001782 |
| 12000 | 15.3776 | 0.8343 | 0.1465 | 0.1555 | 22.7490 | 0.8378 | 0.1396 | 25.3757 | 0.001152 | 0.001456 |
| 14000 | 15.1470 | 0.8318 | 0.1496 | 0.1572 | 22.5183 | 0.8349 | 0.1422 | 25.9087 | 0.000997 | 0.001631 |
| 16000 | 15.4541 | 0.8335 | 0.1461 | 0.1547 | 22.8255 | 0.8370 | 0.1393 | 25.0361 | 0.000820 | 0.001547 |
| 18000 | 15.5553 | 0.8353 | 0.1444 | 0.1543 | 22.9266 | 0.8390 | 0.1386 | 25.1609 | 0.000877 | 0.001698 |
| 20000 | 15.6351 | 0.8338 | 0.1435 | 0.1533 | 23.0064 | 0.8379 | 0.1378 | 25.1690 | 0.001060 | 0.001702 |
| 22000 | 15.4675 | 0.8345 | 0.1453 | 0.1531 | 22.8389 | 0.8383 | 0.1388 | 25.2839 | 0.001120 | 0.001293 |
| 24000 | 15.5438 | 0.8332 | 0.1446 | 0.1534 | 22.9152 | 0.8371 | 0.1383 | 25.7395 | 0.001212 | 0.001478 |
| final | 15.5438 | 0.8332 | 0.1446 | 0.1534 | 22.9152 | 0.8371 | 0.1383 | 25.7395 | 0.001646 | 0.001478 |

## 7. 最佳 checkpoint 判断

按主要指标胜出次数统计，当前综合推荐 checkpoint 为：`20000`。

| 指标 | 最优 checkpoint |
| --- | --- |
| `mask_psnr` | `20000` |
| `mask_ssim` | `18000` |
| `mask_l1` | `20000` |
| `mask_lpips` | `22000` |
| `crop_psnr` | `20000` |
| `crop_ssim` | `18000` |
| `crop_lpips` | `20000` |
| `crop_fid` | `16000` |
| `crop_kid_mean` | `16000` |
| `crop_cmmd` | `22000` |

综合胜出次数：`{"2000": 0, "4000": 0, "6000": 0, "8000": 0, "10000": 0, "12000": 0, "14000": 0, "16000": 2, "18000": 3, "20000": 5, "22000": 2, "24000": 0, "final": 0}`

## 8. 可视化结果

以下可视化使用综合推荐的 `20000`。每个数据集展示 8 张样本，每一行从左到右为：`condition | mask | masked input | generated | target`。

### SpaceNet2

![spacenet2](E:/xbd_pipeline_v4 (2)/xbd_pipeline_v4/docs/assets/stage1_lora_rank64_val1000_fullmetrics/visuals_checkpoint20000/spacenet2_8samples_contact_sheet.png)

### INRIA

![inria](E:/xbd_pipeline_v4 (2)/xbd_pipeline_v4/docs/assets/stage1_lora_rank64_val1000_fullmetrics/visuals_checkpoint20000/inria_8samples_contact_sheet.png)

### WHU Building

![whu](E:/xbd_pipeline_v4 (2)/xbd_pipeline_v4/docs/assets/stage1_lora_rank64_val1000_fullmetrics/visuals_checkpoint20000/whu_8samples_contact_sheet.png)

## 9. 阶段性结论

1. Rank64 训练已经完成，轻量 LoRA checkpoints 和 final 权重均已保存。
2. 本轮主评估使用 val1000，全 checkpoint 指标曲线已生成，可直接与 rank32 的 val1000 结果对比。
3. 当前建议优先比较 rank32 的推荐 checkpoint 与 rank64 的 `20000`，不要只比较 final 单点。
4. 如果 rank64 没有在 mask/crop LPIPS、CMMD、FID 上明显优于 rank32，则 Stage1 可以保留 rank32 作为更轻量的基线。

## 10. 输出索引

- config：`configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml`
- checkpoints：`output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps/lora_checkpoints`
- final LoRA：`output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps/final`
- 评估结果：`results/evaluation/lora_stage1_mix_rank64_balanced2500_24000steps_fullval_*_val1000/`
- 图表和可视化：`docs/assets/stage1_lora_rank64_val1000_fullmetrics`