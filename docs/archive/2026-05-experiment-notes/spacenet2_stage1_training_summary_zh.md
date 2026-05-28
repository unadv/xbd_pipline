# SpaceNet2 第一阶段遥感建筑域预训练总结

更新日期：2026-05-15

本文档总结当前 SpaceNet2 阶段实验：数据集如何组织、如何训练、不同 checkpoint 的验证指标、可视化效果和阶段性结论。该阶段的目标不是直接做灾损修复，而是让 Stable Diffusion Inpainting 的 UNet 先适应遥感建筑物纹理、屋顶边界、街区结构和建筑区域补全任务，为后续 xBD/EBD 灾损修复微调提供更合适的遥感域初始化。

## 1. 任务定义

SpaceNet2 在本项目中作为第一阶段遥感域预训练数据。它提供遥感 RGB 影像和建筑 footprint 标注，但不提供灾前/灾后配对，也没有 damage level。因此当前训练方式是自监督式 building inpainting：

| 字段 | 内容 |
| --- | --- |
| condition image | 原始遥感 RGB 图 |
| target image | 同一张原始遥感 RGB 图 |
| mask | 建筑 footprint 栅格化二值 mask |
| prompt | `satellite image of buildings` |
| 训练目标 | 抹掉建筑区域后，让模型补全建筑区域 |
| 预期作用 | 让 inpainting UNet 学习遥感建筑域，而不是直接学习灾损变化 |

因此，SpaceNet2 阶段只能说明“遥感建筑区域补全能力”，不能直接证明“灾损修复能力”。灾损修复能力需要在 xBD/EBD 等灾前/灾后数据上继续微调并验证。

## 2. 数据集组织

原始数据位置：

```text
data_store/external/spacenet/SN2_buildings/raw/
├── AOI_2_Vegas_Train/
├── AOI_3_Paris_Train/
├── AOI_4_Shanghai_Train/
└── AOI_5_Khartoum_Train/
```

每个 AOI 原始文件夹包含：

| 文件夹 | 含义 | 当前用途 |
| --- | --- | --- |
| `RGB-PanSharpen/` | RGB pansharpened 遥感图像 | 当前训练使用的图像来源 |
| `geojson/buildings/` | 建筑 footprint 多边形 | 用于生成建筑 mask |
| `summaryData/` | CSV 汇总标注 | 部分样本的建筑标注来源 |
| `PAN/` | 全色影像 | 当前未用于训练 |
| `MUL/` | 多光谱影像 | 当前未用于训练 |
| `MUL-PanSharpen/` | 多光谱 pansharpened 影像 | 当前未用于训练 |

转换后的训练数据位置：

```text
data_store/full/building_inpaint_spacenet2/
├── images/
├── masks/
├── metadata.jsonl
└── summary.json
```

样本字段示例：

```json
{
  "condition_image": "images/AOI_2_Vegas_img1.png",
  "target_image": "images/AOI_2_Vegas_img1.png",
  "mask": "masks/AOI_2_Vegas_img1_building.png",
  "prompt": "satellite image of buildings",
  "dataset": "spacenet2",
  "aoi": "AOI_2_Vegas",
  "split": "train",
  "image_id": "AOI_2_Vegas_img1",
  "mask_pixels": 22182
}
```

数据统计：

| 项目 | 数量 |
| --- | ---: |
| 发现原始图像 | 10593 |
| 转换后有效样本 | 8518 |
| train | 8104 |
| val | 414 |
| 跳过小 mask 样本 | 2075 |
| Vegas | 3614 |
| Paris | 633 |
| Shanghai | 3348 |
| Khartoum | 923 |

数据构建配置：

```text
configs/stage2/pretrain/spacenet2_building_inpaint_metadata.yaml
```

数据构建脚本：

```text
scripts/build_spacenet2_inpaint_metadata.py
```

## 3. 训练设置

本阶段采用 full UNet 微调，而不是 LoRA。原因是本阶段目标是做遥感域适配，希望模型主体权重充分吸收遥感图像纹理和建筑结构先验。

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 训练脚本 | `stages/stage2_inpaint/train_full.py` |
| 训练模式 | full UNet |
| resolution | 512 |
| batch size | 1 |
| gradient accumulation | 4 |
| learning rate | `1e-5` |
| scheduler | constant |
| mixed precision | fp16 |
| checkpoint interval | 1000 steps |
| prompt | `satellite image of buildings` |

训练配置：

| 阶段 | Config | 输出 |
| --- | --- | --- |
| 0-3000 | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps.yaml` | `checkpoint-1000/2000/3000` |
| 3000-6000 | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_6000steps.yaml` | `checkpoint-4000/5000/6000` |
| 6000-9000 | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_9000steps.yaml` | `checkpoint-7000/8000/9000` |

当前主要输出目录：

```text
output/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps/
├── checkpoints/
│   ├── checkpoint-3000/
│   ├── checkpoint-6000/
│   └── checkpoint-9000/
├── final/unet/
└── logs/stage2-inpaint/
```

注意：`final/unet` 会被续训覆盖，目前是 9000step 权重。3000step 另行导出过，6000step 需要使用 `checkpoint-6000` 或历史评估输出作为对照。

## 4. 训练 Loss

0-9000 step 的 train loss 曲线：

![SpaceNet2 0-9000 train loss](assets/spacenet2_stage1/train_loss_9000.png)

0-9000 step 的 learning rate 曲线：

![SpaceNet2 0-9000 lr](assets/spacenet2_stage1/lr_9000.png)

loss 分段均值：

| step 区间 | mean loss | median | p90 |
| --- | ---: | ---: | ---: |
| 5001-6000 | 0.03803 | 0.01224 | 0.10658 |
| 6001-7000 | 0.04042 | 0.01279 | 0.11675 |
| 7001-8000 | 0.03990 | 0.01236 | 0.11219 |
| 8001-9000 | 0.03619 | 0.01142 | 0.10279 |

loss 解释：

- 原始 loss 波动很大，这是 diffusion 训练中随机 timestep、噪声强度、mask 大小和样本难度共同造成的正常现象。
- 平滑曲线没有发散，说明训练稳定。
- 6000step 后 train loss 仍有轻微下降，但幅度不大，不能单独说明生成质量继续提升。
- 当前训练脚本还没有实现 `val_loss`，所以收敛判断主要依赖固定 val414 的生成质量指标。

## 5. 验证与评价方式

验证集使用同一批 SpaceNet2 val414，所有 checkpoint 的生成设置保持一致：

| 项目 | 设置 |
| --- | --- |
| split | val |
| max samples | 414 |
| seed | 2026 |
| resolution | 512 |
| num inference steps | 20 |
| guidance scale | 7.5 |
| strength | 1.0 |
| prompt | `satellite image of buildings` |

评价配置：

| checkpoint | 生成配置 | 指标配置 |
| --- | --- | --- |
| base | `configs/evaluation/spacenet2_base_val414_eval_generate.yaml` | `configs/evaluation/spacenet2_base_val414_eval_metrics.yaml` |
| 3000step | `configs/evaluation/spacenet2_full_unet_3000_val414_eval_generate.yaml` | `configs/evaluation/spacenet2_full_unet_3000_val414_eval_metrics.yaml` |
| 6000step | `configs/evaluation/spacenet2_full_unet_6000_val414_eval_generate.yaml` | `configs/evaluation/spacenet2_full_unet_6000_val414_eval_metrics.yaml` |
| 9000step | `configs/evaluation/spacenet2_full_unet_9000_val414_eval_generate.yaml` | `configs/evaluation/spacenet2_full_unet_9000_val414_eval_metrics.yaml` |

主看区域：

| 区域 | 作用 |
| --- | --- |
| mask | 只看被 inpaint 的建筑区域，最贴近补全任务 |
| crop | mask 外接框加 padding，兼顾建筑和周边上下文 |
| global | 全图指标，容易被大面积未变化背景稀释，只作辅助 |
| outside | 检查 mask 外是否被改动；当前生成后强制 composite，所以 outside 指标天然完美 |

主指标建议：

| 指标 | 趋势 | 说明 |
| --- | --- | --- |
| mask PSNR / SSIM | 越高越好 | 像素级相似度 |
| mask L1 / LPIPS | 越低越好 | mask 区域重建误差和感知差异 |
| crop LPIPS | 越低越好 | 建筑及上下文感知质量 |
| crop FID / CMMD | 越低越好 | 分布级质量，适合作辅助判断 |

## 6. 指标结果

已经补齐 `base + checkpoint-1000 到 checkpoint-9000` 共 10 个验证点。下表保留主指标，完整 JSON 结果保存在各自的 `results/evaluation/spacenet2_*_val414/metrics.json`。

| checkpoint | mask PSNR | mask SSIM | mask LPIPS | mask L1 | crop LPIPS | crop FID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 20.3194 | 0.8653 | 0.0812 | 0.0802 | 0.1369 | 61.5986 | 0.0113 |
| 1000 | 20.7426 | 0.8738 | 0.0739 | 0.0773 | 0.1226 | 54.6711 | 0.0064 |
| 2000 | 21.6469 | 0.8842 | 0.0676 | 0.0691 | 0.1120 | 50.3735 | 0.0067 |
| 3000 | 21.2793 | 0.8819 | 0.0693 | 0.0733 | 0.1124 | 50.5290 | 0.0060 |
| 4000 | 21.4782 | 0.8832 | 0.0674 | 0.0706 | 0.1103 | 48.2431 | 0.0055 |
| 5000 | 21.6014 | 0.8850 | 0.0664 | 0.0690 | 0.1085 | 49.3228 | 0.0068 |
| 6000 | 22.2451 | 0.8895 | 0.0634 | 0.0655 | 0.1036 | 47.1818 | 0.0069 |
| 7000 | 22.3315 | 0.8926 | 0.0640 | 0.0643 | 0.1030 | 46.6568 | 0.0056 |
| 8000 | 21.6772 | 0.8884 | 0.0672 | 0.0698 | 0.1081 | 47.4679 | 0.0060 |
| 9000 | 21.9267 | 0.8884 | 0.0652 | 0.0674 | 0.1062 | 47.7132 | 0.0050 |

各指标当前最优 checkpoint：

| 指标 | 最优 checkpoint | 数值 |
| --- | --- | ---: |
| mask PSNR | 7000 | 22.3315 |
| mask SSIM | 7000 | 0.8926 |
| mask LPIPS | 6000 | 0.0634 |
| mask L1 | 7000 | 0.0643 |
| crop LPIPS | 7000 | 0.1030 |
| crop FID | 7000 | 46.6568 |
| crop CMMD | 9000 | 0.0050 |

收敛曲线：

![SpaceNet2 val414 convergence](assets/spacenet2_stage1/convergence_val414.png)

指标观察：

- base 到 2000step：主指标快速改善，说明遥感域 full UNet 预训练确实有效。
- 2000 到 5000step：指标有波动，但整体仍优于 base；这一段不能只用单点判断。
- 6000 到 7000step：多数主指标继续改善，7000step 在 mask PSNR、mask SSIM、mask L1、crop LPIPS、crop FID 上达到当前最好。
- 8000 到 9000step：像素和感知指标回退，只有 CMMD 在 9000step 最好。
- 当前 10 点结果显示，SpaceNet2 第一阶段较合理的候选 checkpoint 是 7000step；6000step 也应保留，因为它的 mask LPIPS 最好且整体稳定。

## 7. 可视化结果

新版 SpaceNet2 可视化去掉了重复的 `target` 列。原始 panel 是 5 列：

```text
condition | mask | masked input | generated | target
```

但 SpaceNet2 阶段 `condition == target`，第 1 列和第 5 列重复。为避免误读，文档中的 contact sheet 改为 4 列：

```text
condition | mask | masked input | generated
```

其中 `generated` 是 composite 后的图：mask 内来自模型生成，mask 外保持原图。因此看效果时应重点看第 2 列 mask 对应区域和第 4 列 generated 中的建筑区域。

base val414 可视化，4 张固定抽样：

![SpaceNet2 base panels](assets/spacenet2_stage1/panels_base_val414_4_no_target.png)

1000step val414 可视化，4 张固定抽样：

![SpaceNet2 1000step panels](assets/spacenet2_stage1/panels_1000_val414_4_no_target.png)

2000step val414 可视化，4 张固定抽样：

![SpaceNet2 2000step panels](assets/spacenet2_stage1/panels_2000_val414_4_no_target.png)

3000step val414 可视化，4 张固定抽样：

![SpaceNet2 3000step panels](assets/spacenet2_stage1/panels_3000_val414_4_no_target.png)

4000step val414 可视化，4 张固定抽样：

![SpaceNet2 4000step panels](assets/spacenet2_stage1/panels_4000_val414_4_no_target.png)

5000step val414 可视化，4 张固定抽样：

![SpaceNet2 5000step panels](assets/spacenet2_stage1/panels_5000_val414_4_no_target.png)

6000step val414 可视化，4 张固定抽样：

![SpaceNet2 6000step panels](assets/spacenet2_stage1/panels_6000_val414_4_no_target.png)

7000step val414 可视化，4 张固定抽样：

![SpaceNet2 7000step panels](assets/spacenet2_stage1/panels_7000_val414_4_no_target.png)

8000step val414 可视化，4 张固定抽样：

![SpaceNet2 8000step panels](assets/spacenet2_stage1/panels_8000_val414_4_no_target.png)

9000step val414 可视化，4 张固定抽样：

![SpaceNet2 9000step panels](assets/spacenet2_stage1/panels_9000_val414_4_no_target.png)

可视化解读：

- 模型基本能在建筑 mask 内生成遥感风格纹理，且 mask 外保持稳定。
- SpaceNet2 任务中 `condition == target`，所以可视化更像“建筑区域重建”，不是灾前到灾后的变化生成。
- 对小 mask 样本，全图看起来差异很小，必须结合 mask/crop 指标和局部放大 panel。
- 7000step 在多项主指标上最好，但视觉差异仍然需要结合局部 mask 区域观察，不能只看全图。

## 8. 阶段结论

当前 SpaceNet2 第一阶段训练结论：

| 问题 | 结论 |
| --- | --- |
| 训练是否跑通 | 跑通，full UNet 在当前 3090 上可训练 |
| 是否发散 | 没有发散，train loss 稳定 |
| 3000step 是否足够 | 不足够，6000/7000step 明显优于 3000step |
| 6000step 后是否继续提升 | 到 7000step 仍有收益；8000/9000 出现回退 |
| 当前推荐 checkpoint | 优先考虑 7000step，同时保留 6000step 做下游迁移对照 |
| 是否继续盲目跑 12000step | 暂不建议 |

当前最重要的判断是：SpaceNet2 阶段在 7000step 附近达到当前最佳，8000/9000 没有继续带来整体收益。训练没有发散，但继续延长预训练的边际收益已经不稳定。因此第一阶段可以暂时停止继续加步数，把 6000step 和 7000step 作为下游 xBD/EBD 微调的主要候选初始化。

## 9. 下一步建议

下一步转向下游验证。

1. 保留 `checkpoint-6000` 和 `checkpoint-7000` 两个候选初始化。
2. 用 xBD/EBD 灾损数据做第二阶段微调。
3. 比较 base 初始化、SpaceNet2-6000 初始化、SpaceNet2-7000 初始化在灾损修复任务上的效果。
4. 灾损任务评价应按 damage level 分组，并重点看 mask/crop 区域指标和可视化。
5. 如果 7000step 在下游迁移收益上也优于 6000step，则把 7000step 定为第一阶段主 checkpoint。

更严谨的收敛判断标准：

```text
如果连续两个 checkpoint 满足：
1. train loss 平滑曲线不再明显下降；
2. val mask/crop 主指标不再提升，甚至回退；
3. 可视化没有明显变好；
4. 下游 xBD/EBD 微调收益没有提升；
则认为该阶段基本收敛。
```

当前 SpaceNet2 阶段已经满足前 3 条的初步条件，最后还需要通过 xBD/EBD 微调收益来最终确认 6000step 和 7000step 谁更适合作为下游初始化。
