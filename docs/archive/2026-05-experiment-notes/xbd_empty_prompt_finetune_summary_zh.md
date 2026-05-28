# xBD 空文本灾损修复微调总结

更新日期：2026-05-16

本文档总结当前 xBD by-damage 空文本 full UNet 微调实验：数据如何组织、如何训练、hold300 快速收敛评估结果、可视化效果和阶段性结论。该阶段目标是验证：在 SpaceNet2 遥感建筑域预训练之后，模型是否能通过 xBD 灾前/灾后配对数据进一步学习建筑损毁区域的 inpainting 修复能力。

## 1. 任务定义

xBD 在本项目中作为第二阶段灾损微调数据。当前先做空文本 baseline，不引入文本 damage prompt，也不引入额外类别编码。

| 字段 | 内容 |
| --- | --- |
| condition image | xBD 灾前影像 `pre_disaster` |
| target image | xBD 灾后影像 `post_disaster` |
| mask | 单一损毁等级建筑 mask |
| prompt | 空文本 `""` |
| 初始化 | SpaceNet2 第一阶段 `checkpoint-7000` |
| 训练目标 | 给定灾前图和损毁等级 mask，让模型生成灾后图中 mask 区域外观 |

当前损毁等级没有写入 prompt，而是通过 mask 文件拆分样本。也就是说，同一张影像如果同时包含 `minor`、`major`、`destroyed` 建筑，会被拆成多条样本，每条样本使用一个等级的独立 mask。

## 2. 数据集组织

训练数据位置：

```text
data_store/full/stage2_by_damage/train_all_levels/
├── metadata.jsonl
├── masks/
├── splits/
│   ├── metadata_train.jsonl
│   ├── metadata_hold.jsonl
│   ├── metadata_tier3.jsonl
│   └── split_summary.json
└── summary.json
```

图像文件来自 xBD 原始拆分目录：

```text
data_store/train/images/
data_store/hold/images/
data_store/tier3/images/
```

样本字段示例：

```json
{
  "condition_image": "../../../hold/images/guatemala-volcano_00000004_pre_disaster.png",
  "target_image": "../../../hold/images/guatemala-volcano_00000004_post_disaster.png",
  "mask": "masks/guatemala-volcano_00000004_minor.png",
  "prompt": "",
  "damage_level": "minor",
  "xbd_split": "hold",
  "event_id": "guatemala-volcano"
}
```

数据统计：

| split | 样本数 | minor | major | destroyed |
| --- | ---: | ---: | ---: | ---: |
| train | 2670 | 920 | 853 | 897 |
| hold | 928 | 277 | 320 | 331 |
| tier3 | 2935 | 875 | 926 | 1134 |
| total | 6533 | 2072 | 2099 | 2362 |

hold split 的 mask 完整性已经检查：928 条样本均有对应 mask，缺失数为 0。

## 3. 训练设置

本阶段采用 full UNet 微调。原因是当前主要目标是建立灾损修复上限 baseline，而不是先做低成本 LoRA 消融。

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 初始化权重 | `output/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps/checkpoints/checkpoint-7000/pytorch_model.bin` |
| 训练脚本 | `stages/stage2_inpaint/train_full.py` |
| 训练模式 | full UNet |
| resolution | 512 |
| batch size | 1 |
| gradient accumulation | 4 |
| effective batch size | 4 |
| max steps | 10000 optimizer steps |
| 等效样本读取量 | 40000 sample reads |
| 等效 epoch | 约 15 epoch，按 2670 条 train metadata 计算 |
| learning rate | `5e-6` |
| scheduler | constant |
| mixed precision | fp16 |
| prompt | 空文本 `""` |
| checkpoint interval | 1000 steps |

训练配置：

```text
configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps.yaml
configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_resume_10000steps.yaml
```

输出目录：

```text
output/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps/
├── checkpoints/
│   ├── checkpoint-1000/
│   ├── checkpoint-2000/
│   ├── checkpoint-3000/
│   ├── checkpoint-4000/
│   ├── checkpoint-5000/
│   ├── checkpoint-6000/
│   ├── checkpoint-7000/
│   ├── checkpoint-8000/
│   ├── checkpoint-9000/
│   └── checkpoint-10000/
├── final/unet/
├── final/text_encoder/
└── logs/stage2-inpaint/
```

0-8000step 训练耗时约 2 小时 37 分 52 秒；8000-10000step 续训耗时约 40 分 25 秒。

## 4. 训练 Loss

0-10000 step 的 train loss 曲线：

![xBD 0-10000 train loss](assets/xbd_empty_prompt_finetune/train_loss_10000.png)

前 1000 step 的 train loss 曲线：

![xBD first 1000 train loss](assets/xbd_empty_prompt_finetune/train_loss_first1000.png)

loss 解释：

- 原始 loss 波动明显，这是 diffusion 训练中随机 timestep、噪声强度、mask 面积和样本难度共同造成的正常现象。
- 曲线没有发散，说明 full UNet 在当前学习率下训练稳定。
- 仅凭 train loss 不能判断生成质量是否最好，仍需固定 hold 样本的生成质量指标和可视化。
- 前 1000 step 的分段均值从 1-100 step 的 0.204 降到 601-1000 step 的 0.155，但中间波动仍很大。
- `checkpoint-1000` 相对 SpaceNet2-7000 初始化的 UNet 整体 relative L2 delta 约 0.00397，cosine similarity 约 0.99999，说明权重确实更新了，但全局幅度很小。

## 5. 验证与评价方式

快速收敛评估使用 xBD hold split 中固定随机种子的 300 条样本：

| 项目 | 设置 |
| --- | --- |
| metadata | `data_store/full/stage2_by_damage/train_all_levels/splits/metadata_hold.jsonl` |
| max samples | 300 |
| stratify field | `damage_level` |
| 抽样方式 | `minor/major/destroyed` 均衡抽样，约每类 100 条 |
| seed | 2026 |
| resolution | 512 |
| num inference steps | 20 |
| guidance scale | 7.5 |
| strength | 1.0 |
| prompt | 空文本 `""` |

评价配置：

```text
configs/evaluation/xbd_empty_prompt_8000_hold300_checkpoint_sweep.yaml
configs/evaluation/xbd_empty_prompt_10000_hold300_checkpoint_sweep.yaml
```

评价脚本：

```text
scripts/run_xbd_checkpoint_sweep.py
```

每个 checkpoint 的输出目录：

```text
results/evaluation/xbd_empty_prompt_full_unet_{step}_hold300/
├── generated/
├── panels/
├── eval_index.jsonl
├── metrics.json
└── contact_sheet_4panels.png
```

主看区域：

| 区域 | 作用 |
| --- | --- |
| mask | 只看模型真正生成的损毁建筑区域，最贴近任务 |
| crop | mask 外接框加 padding，兼顾建筑和周边上下文 |
| global | 全图指标，容易被未变化背景稀释，只作辅助 |
| outside | 当前生成后强制 composite，所以 mask 外区域保持 condition，不作为模型能力判断 |

主指标建议：

| 指标 | 趋势 | 说明 |
| --- | --- | --- |
| mask PSNR / SSIM | 越高越好 | mask 区域像素级相似度 |
| mask L1 | 越低越好 | mask 区域平均绝对误差 |
| crop LPIPS | 越低越好 | 建筑及上下文感知差异 |
| crop FID / CMMD | 越低越好 | 分布级质量，适合作辅助判断 |

## 6. 指标结果

完整 CSV 结果：

```text
docs/assets/xbd_empty_prompt_finetune/metrics_summary_hold300.csv
```

| checkpoint | mask PSNR | mask SSIM | mask L1 | crop LPIPS | crop FID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 14.5850 | 0.8860 | 0.1615 | 0.4065 | 114.6650 | 0.009827 |
| 2000 | 14.9225 | 0.8881 | 0.1552 | 0.4059 | 114.8452 | 0.009712 |
| 3000 | 14.8418 | 0.8870 | 0.1561 | 0.4057 | 114.7949 | 0.009602 |
| 4000 | 14.8147 | 0.8888 | 0.1568 | 0.4054 | 114.9382 | 0.009620 |
| 5000 | 15.0872 | 0.8889 | 0.1516 | 0.4050 | 115.0383 | 0.009568 |
| 6000 | 15.2034 | 0.8896 | 0.1488 | 0.4049 | 114.9296 | 0.009526 |
| 7000 | 15.1457 | 0.8885 | 0.1501 | 0.4046 | 114.7209 | 0.009549 |
| 8000 | 15.3150 | 0.8899 | 0.1471 | 0.4047 | 114.6525 | 0.009534 |
| 9000 | 15.2314 | 0.8898 | 0.1489 | 0.4047 | 115.1661 | 0.009510 |
| 10000 | 15.1575 | 0.8895 | 0.1497 | 0.4046 | 114.7189 | 0.009458 |

当前各指标最优 checkpoint：

| 指标 | 最优 checkpoint | 数值 |
| --- | --- | ---: |
| mask PSNR | 8000 | 15.3150 |
| mask SSIM | 8000 | 0.8899 |
| mask L1 | 8000 | 0.1471 |
| crop LPIPS | 10000 | 0.4046 |
| crop FID | 8000 | 114.6525 |
| crop CMMD | 10000 | 0.009458 |

收敛曲线：

![xBD hold300 convergence](assets/xbd_empty_prompt_finetune/convergence_hold300.png)

指标观察：

- 1000 到 8000step 期间，mask PSNR 整体从 14.58 提升到 15.32，mask L1 从 0.1615 降到 0.1471。
- 8000step 在 mask PSNR、mask SSIM、mask L1 和 crop FID 上最好，是当前像素指标主候选。
- 9000 和 10000step 的 mask PSNR、mask SSIM、mask L1 均较 8000step 略回退，说明继续训练到 10000 对 mask 像素重建没有继续带来收益。
- crop LPIPS 和 crop CMMD 在 10000step 最好，但提升幅度很小，只能说明分布/感知指标没有明显崩坏，不能推翻 mask 指标在 8000step 达峰的判断。
- 当前 10 点快速评估显示：xBD 空文本 full UNet 在 8000step 附近基本达到本轮有效峰值，继续训练到 10000 不是主收益方向。

## 7. 可视化结果

xBD 阶段的 panel 保留 5 列：

```text
condition | mask | masked input | generated | target
```

其中：

| 列 | 含义 |
| --- | --- |
| condition | 灾前影像 |
| mask | 当前损毁等级对应的建筑区域 |
| masked input | 将 mask 区域抹黑后的输入 |
| generated | 模型生成并 composite 后的结果 |
| target | 真实灾后影像 |

下面 5 张大图均来自 10000step hold300 评估结果。每张大图包含 4 个样本，共 20 个可视化样本。

### 7.1 可视化 1

![xBD visual group 1](assets/xbd_empty_prompt_finetune/visual_10000_hold300_group1.png)

### 7.2 可视化 2

![xBD visual group 2](assets/xbd_empty_prompt_finetune/visual_10000_hold300_group2.png)

### 7.3 可视化 3

![xBD visual group 3](assets/xbd_empty_prompt_finetune/visual_10000_hold300_group3.png)

### 7.4 可视化 4

![xBD visual group 4](assets/xbd_empty_prompt_finetune/visual_10000_hold300_group4.png)

### 7.5 可视化 5

![xBD visual group 5](assets/xbd_empty_prompt_finetune/visual_10000_hold300_group5.png)

可视化阅读方式：

- 重点比较第 4 列 `generated` 和第 5 列 `target` 在 mask 区域内的差异。
- 因为当前生成后做了 composite，mask 外区域会保持灾前影像，不应把 mask 外一致性当作模型能力。
- 当前空文本模型没有显式知道 `minor/major/destroyed` 文本语义，损毁等级只通过 mask 选择间接体现。

### 7.6 同样本 checkpoint 对照

为直接观察 xBD 微调是否带来可见变化，补充了同一批 hold 样本的横向对照。每行排列为：

```text
condition | mask | masked input | SpaceNet2-7000 | xBD-1000 | xBD-8000 | xBD-10000 | target
```

其中 `SpaceNet2-7000` 是第一阶段遥感建筑域预训练权重直接迁移到 xBD mask 上的生成结果，`xBD-1000/8000/10000` 是后续空文本微调不同步数的生成结果。

![xBD checkpoint comparison group 1](assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group1.png)

![xBD checkpoint comparison group 2](assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group2.png)

![xBD checkpoint comparison group 3](assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group3.png)

![xBD checkpoint comparison group 4](assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group4.png)

![xBD checkpoint comparison group 5](assets/xbd_empty_prompt_finetune/comparison_spacenet_xbd_group5.png)

对照结论：

- xBD 微调后的输出与 SpaceNet2-7000 初始化相比有变化，但变化幅度不大，和前 1000 step 权重 delta 很小的诊断一致。
- 8000step 是当前 mask 像素指标最好的 checkpoint；10000step 没有形成明显更稳定的可视化优势。
- 这组图说明当前空文本 full-image 训练可以作为 baseline，但还不能证明模型已经稳定学到 `minor/major/destroyed` 的灾损语义。

## 8. 阶段结论

## 8.1 评价框架 v2

本轮已经开始修改 inpainting 评价框架。旧版评价保留，但后续正式报告优先采用 v2：

| 模块 | v2 设置 | 作用 |
| --- | --- | --- |
| mask 指标 | 只在损毁建筑 mask 内计算 PSNR / SSIM / L1 / LPIPS | 评价真正被生成的区域 |
| mask-centered crop | 以 mask 中心裁剪固定 256x256 crop | 评价建筑与周围上下文的一致性，避免可变 crop 尺寸影响 FID/CMMD |
| pre baseline | 同时计算 `condition vs target` | 判断生成是否优于直接使用灾前图 |
| damage level 分组 | `minor / major / destroyed` 分开汇总 | 检查不同损毁等级是否被平均值掩盖 |
| mask 面积分桶 | small `<0.5%`，medium `0.5%-2%`，large `>=2%` | 检查小建筑 mask 是否稀释训练和评价 |
| 分布指标 | global/crop FID、global/crop CLIP-CMMD | 保留为辅助指标，主结论不只依赖全图分布 |

首个 v2 评估配置与输出：

```text
configs/evaluation/xbd_empty_prompt_full_unet_8000_hold300_eval_metrics_v2.yaml
results/evaluation/xbd_empty_prompt_full_unet_8000_hold300/metrics_v2_mask_centered.json
```

xBD-8000 在 hold300 上的 v2 结果：

| 指标 | generated vs target | pre/condition vs target | 判断 |
| --- | ---: | ---: | --- |
| mask PSNR | 15.3150 | 15.4642 | pre 略好 |
| mask L1 | 0.1471 | 0.1408 | pre 略好 |
| crop PSNR | 18.3503 | 18.3734 | 基本持平，pre 略好 |
| crop LPIPS | 0.4017 | 0.3994 | 基本持平，pre 略好 |
| global FID | 119.2724 | 120.1996 | generated 略好 |
| crop FID | 116.5171 | 117.0590 | generated 略好 |
| global CMMD | 0.010645 | 0.011025 | generated 略好 |
| crop CMMD | 0.012119 | 0.012419 | generated 略好 |

分组结果：

| 分组 | n | mask PSNR | mask L1 | crop LPIPS |
| --- | ---: | ---: | ---: | ---: |
| destroyed | 100 | 15.7080 | 0.1404 | 0.4038 |
| major | 100 | 15.1538 | 0.1507 | 0.4039 |
| minor | 100 | 15.0833 | 0.1503 | 0.3975 |
| small mask | 179 | 15.4533 | 0.1493 | 0.4111 |
| medium mask | 60 | 14.8771 | 0.1490 | 0.3872 |
| large mask | 61 | 15.3402 | 0.1389 | 0.3887 |

v2 结论：

- xBD-8000 在 FID/CMMD 上相对 pre baseline 有小幅改善，说明生成分布略向灾后目标靠近。
- 但 mask/crop 像素与感知指标仍没有超过 pre baseline，说明当前空文本模型还没有稳定学到明确的灾损重建。
- 后续正式比较 checkpoint 时，应全部使用相同 v2 协议重新跑，避免旧版可变 bbox crop 与新版固定 crop 混用。

## 8.2 前 1000 Step 诊断

为了检查“模型是否真的在训练”，补充了前 1000 step 的训练过程诊断。

| 项目 | 结果 |
| --- | --- |
| 1-100 mean loss | 0.2044 |
| 101-300 mean loss | 0.1695 |
| 301-600 mean loss | 0.1878 |
| 601-1000 mean loss | 0.1552 |
| SpaceNet2-7000 到 xBD-1000 relative L2 delta | 0.00397 |
| SpaceNet2-7000 到 xBD-1000 cosine similarity | 0.99999 |

诊断结论：

- 模型不是完全没训练，loss 和权重都发生了变化。
- 但前 1000 step 的全局权重变化非常小，说明空文本 full-image xBD 训练信号偏弱。
- 当前指标变化不明显，更可能来自训练目标被全图背景、小 mask、空文本条件和灾损视觉多样性共同稀释，而不是训练脚本没有生效。
- 已补充 SpaceNet2-7000 初始化 vs xBD-1000/8000/10000 的同样本可视化对照；后续还需要按 damage level、mask 面积分桶和局部 crop 指标进一步确认是否真正学到损毁模式。

当前 xBD 空文本 full UNet 微调已经形成一个可用 baseline：

| 问题 | 当前回答 |
| --- | --- |
| 训练是否跑通 | 是，10000step full UNet 微调完成 |
| hold 是否有 mask | 有，928 条 hold 样本 mask 完整 |
| 是否分损毁等级 | 是，通过 `minor/major/destroyed` 独立 mask 拆样本 |
| 是否使用提示词 | 否，当前 prompt 为空文本 |
| 是否收敛 | 10 点 hold300 指标显示 8000step 后 mask 像素指标回退，本轮空文本训练基本在 8000step 附近达到有效峰值 |
| 当前候选 checkpoint | 8000step 作为主候选；10000step 作为感知/分布指标对照 |

后续建议：

1. 对 8000step 和 10000step 做 xBD hold928 全量评估，确认快速 hold300 结论是否稳定。
2. 用 v2 评价协议重跑 1000-10000 全部 checkpoint，形成新的收敛曲线和 checkpoint 排序。
3. v2 已加入按 `damage_level`、mask 面积分桶、固定 256 mask-centered crop 的分组结果；后续需要把这些分组指标纳入收敛曲线。
4. 保留空文本 baseline，后续再引入 damage prompt 或类别编码，比较文本条件是否改善 `minor/major/destroyed` 的可控性。
5. 继续检查 mask 面积问题：当前全图 512 训练可能仍被小 mask 稀释，需要和 crop 或更大 mask 策略对照。
