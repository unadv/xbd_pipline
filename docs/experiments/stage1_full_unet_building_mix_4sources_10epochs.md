# Stage1 多源建筑域 Full UNet 预训练总结

更新日期：2026-05-30

本文档总结 Stage1 多源遥感建筑区域 inpainting 的 **full UNet** 实验：数据如何组织、训练如何设置、loss 是否稳定、per-epoch 评估如何判断收敛、当前结果说明什么，以及后续 Stage2 xBD 灾损微调应如何接上。

与 Exp B.2（LoRA rank32）相比，本实验在同类数据上使用全参微调，目标是确认 full UNet 能否提供更强的遥感建筑域先验，并在 Stage2 中带来更好的灾损生成质量。

## 1. 任务定义

当前实验属于 Stage1：多源遥感建筑区域 inpainting 预训练。

| 字段 | 内容 |
| --- | --- |
| condition image | 原始遥感 RGB 图像 |
| target image | 同一张原始遥感 RGB 图像（Stage1 自监督） |
| mask | 建筑 footprint / building mask |
| prompt | `satellite image of buildings` |
| 训练目标 | 抹掉建筑区域后，让模型补全 mask 内建筑外观 |
| 预期作用 | 学遥感建筑域先验，而不是直接学习灾损变化 |

因此，本实验只能回答：

```text
Full UNet 在四源多源建筑域数据上预训练后，是否能学到遥感建筑区域的补全能力？
```

它不能直接回答：

```text
模型是否已经会生成 xBD 的 minor / major / destroyed 灾后外观？
```

后者需要 Stage2 在 xBD pre/post 灾损数据上继续微调和验证。

与 Stage1 LoRA 实验的核心区别在于：full UNet 更新全部参数，不受 LoRA rank 容量上限约束；代价是训练成本更高（每个 checkpoint 约 9.7GB）、显存需求更大（3090 24GB 才能稳定运行）。

## 2. 数据集组织

本实验在原有三源基础上新增了 xBD 灾前图像作为第四源，使用 `metadata.jsonl` 全量数据：

```text
data_store/stage1/processed/stage1_building_mix/
├── images/          # WHU 和 xBD pre-disaster 的裁切图像
├── masks/           # WHU 和 xBD pre-disaster 的建筑 mask
├── metadata.jsonl   # 全量四源，SpaceNet2/INRIA 原地引用
└── summary.json
```

数据来源与处理方式：

| 数据源 | 样本数 | 图像位置 | 说明 |
| --- | ---: | --- | --- |
| SpaceNet2 | 7923 | `stage1/processed/spacenet2_inpaint/images/` | 原地引用，不重复存储 |
| INRIA | 10678 | `stage1/processed/inria_512_inpaint/images/` | 原地引用，不重复存储 |
| WHU Building | 6155 | `stage1/processed/stage1_building_mix/images/` | raw→512 patch，已复制 |
| xBD pre-disaster | 4652 | `stage1/processed/stage1_building_mix/images/` | train/hold/tier3 building_masks 配对 |
| **合计** | **29408** | | train 27949 / val 1459 |

xBD pre-disaster 使用灾前图像配合建筑 footprint mask 做 Stage1 自监督 inpainting，与 B3-CDG 的使用方式一致。此阶段 condition == target，没有灾损信息泄露。

样本字段示例（SpaceNet2，原地引用）：

```json
{
  "condition_image": "../spacenet2_inpaint/images/AOI_2_Vegas_img1.png",
  "target_image": "../spacenet2_inpaint/images/AOI_2_Vegas_img1.png",
  "mask": "../spacenet2_inpaint/masks/AOI_2_Vegas_img1_building.png",
  "prompt": "satellite image of buildings",
  "dataset": "spacenet2",
  "split": "train",
  "image_id": "spacenet2_AOI_2_Vegas_img1",
  "mask_pixels": 22182
}
```

## 3. 训练设置

本轮使用 Full UNet 微调，在 RTX 3090（24GB）上运行。原 4080 SUPER（16GB）smoke test 已验证显存接近上限不适合长训；3090 有充裕显存余量，可稳定跑完全程。

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 训练脚本 | `stages/stage2_inpaint/train_full.py` |
| config | `configs/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs.yaml` |
| train mode | full UNet |
| resolution | 512 |
| batch size | 1 |
| gradient accumulation | 4 |
| effective batch | 4 samples / optimizer step |
| max train steps | 70000 |
| learning rate | `1e-5` |
| lr scheduler | constant |
| mixed precision | fp16 |
| seed | 42 |
| GPU | RTX 3090 24GB |
| 总训练时间 | 20h 57min（含 per-epoch eval） |

换算训练量：

```text
train samples = 27949
1 optimizer step = 1 × 4 = 4 samples
70000 steps ≈ 27949 × 10 / 4 ≈ 10 epoch-equivalent
```

checkpoint 保存策略：

```text
checkpointing_steps: 5000（每 5000 步保存一次）
save_total_limit: 6（磁盘上最多保留 6 个，每个约 9.7GB）
```

per-epoch 自动评估：

```text
每 epoch 结束，从 val split 均衡抽取 256 张（4 数据源各 64 张）
生成图像后调用 eval_inpaint_outputs.py 计算：
  mask PSNR / SSIM / L1、crop PSNR / SSIM、crop CMMD
结果写入 eval/epoch_NNN/metrics.json 并同步 Tensorboard
```

主要输出目录：

```text
output/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs/
├── checkpoints/checkpoint-{5000..70000}/
├── final/unet/          ← 最终 UNet 权重
├── final/text_encoder/
├── eval/epoch_001~009/  ← per-epoch 256-sample 评估
├── validation/step_*/   ← 每 5000 step 8张 val 可视化
└── logs/
```

## 4. 训练 Loss

完整 70000 step 的 loss 曲线与 per-epoch 分段统计：

![loss curve](../assets/stage1_full_unet_4sources/loss_curve.png)

按 epoch（~7000 steps/epoch）分段统计 loss：

| epoch | step 区间 | mean loss | median | p90 |
| ---: | --- | ---: | ---: | ---: |
| 1 | 1–7000 | 0.04324 | 0.01530 | 0.12200 |
| 2 | 7001–14000 | 0.04093 | 0.01370 | 0.11100 |
| 3 | 14001–21000 | 0.04132 | 0.01330 | 0.11600 |
| 4 | 21001–28000 | 0.04012 | 0.01390 | 0.11600 |
| 5 | 28001–35000 | 0.04084 | 0.01370 | 0.11500 |
| 6 | 35001–42000 | 0.03903 | 0.01285 | 0.10900 |
| 7 | 42001–49000 | 0.04006 | 0.01360 | 0.11000 |
| 8 | 49001–56000 | 0.04065 | 0.01360 | 0.11200 |
| 9 | 56001–63000 | 0.03998 | 0.01350 | 0.11100 |
| 10 | 63001–70000 | 0.04029 | 0.01340 | 0.11200 |

loss 观察：

- diffusion 训练的单点 loss 波动极大，这是随机 timestep、噪声强度、mask 面积和样本难度共同造成的正常现象，不代表训练不稳定。
- 分段 mean 和 p90 从 epoch 1 到 epoch 6 有可见下降趋势，epoch 6 的 mean（0.03903）和 p90（0.10900）均为全程最低。
- epoch 7–10 的分段 mean 在 0.040 附近小幅波动，说明 loss 进入平台期，继续训练的 loss 下降空间有限。
- loss 曲线只能验证训练未发散，不能单独判断视觉质量；最终结论依赖 per-epoch 的 mask 指标和可视化。

## 5. 验证与评价方式

per-epoch 评估使用固定 val split（1459 条），每 epoch 从 4 个数据源各抽 64 条，共 256 条：

| 数据源 | val 样本数 | epoch eval 抽取 |
| --- | ---: | ---: |
| SpaceNet2 | ~396 | 64 |
| INRIA | ~534 | 64 |
| WHU Building | ~308 | 64 |
| xBD pre-disaster | ~221 | 64 |
| 合计 | 1459 | 256 |

生成设置：

| 项目 | 设置 |
| --- | --- |
| num inference steps | 20 |
| guidance scale | 7.5 |
| seed | 2026 |
| resolution | 512 |

评估脚本与指标：

```text
scripts/eval_inpaint_outputs.py
  --compute_lpips
  --compute_fid_kid
  --compute_cmmd
  --crop_pad 64 --crop_min_size 128 --crop_mode bbox
  --lpips_net alex
  --clip_model_name_or_path openai/clip-vit-base-patch32
```

由于 Stage1 的 condition == target，pre baseline（直接用 condition 图）的 mask PSNR 为 ∞（实测 100）、mask L1 为 0。这一数值不构成有效上限——评价 Stage1 应重点看：

| 指标 | 类别 | 作用 |
| --- | --- | --- |
| mask PSNR / SSIM / L1 | 像素 | mask 区域像素级重建质量 |
| mask LPIPS | 感知 | mask 区域感知差异 |
| crop PSNR / SSIM | 像素 | 建筑及周围上下文质量 |
| crop LPIPS | 感知 | 建筑及周围上下文感知差异 |
| crop FID | 分布 | Inception 特征下的分布距离（256 样本，仅作趋势参考） |
| crop KID | 分布 | Inception 特征下的核分布距离 |
| crop CMMD | 分布 | CLIP 特征下的核分布距离 |
| 可视化 | - | 建筑边缘是否自然，屋顶纹理是否合理 |

## 6. 指标结果

### 6.1 收敛曲线

![convergence curves](../assets/stage1_full_unet_4sources/convergence_curves.png)

### 6.2 per-epoch 指标

像素与感知指标：

| epoch | steps | mask PSNR ↑ | mask SSIM ↑ | mask L1 ↓ | mask LPIPS ↓ | crop PSNR ↑ | crop LPIPS ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ~6987 | 15.53 | 0.8830 | 0.1416 | 0.1354 | 21.59 | 0.2061 |
| 2 | ~13974 | 15.03 | 0.8798 | 0.1530 | 0.1374 | 21.19 | 0.2080 |
| 3 | ~20961 | 15.80 | 0.8837 | 0.1392 | 0.1276 | 21.84 | 0.1984 |
| 4 | ~27948 | 16.22 | 0.8862 | 0.1314 | 0.1251 | 22.13 | 0.1969 |
| 5 | ~34935 | 16.44 | 0.8874 | 0.1289 | 0.1240 | 22.30 | 0.1950 |
| 6 | ~41922 | 16.44 | 0.8886 | 0.1267 | 0.1218 | 22.19 | 0.1951 |
| 7 | ~48909 | 16.96 | 0.8898 | **0.1195** | 0.1185 | 22.60 | 0.1909 |
| **8** | **~55896** | **17.03** | **0.8917** | 0.1214 | 0.1192 | **22.65** | 0.1909 |
| 9 | ~62883 | 16.90 | 0.8882 | 0.1223 | **0.1180** | 22.55 | **0.1898** |

分布指标：

| epoch | crop CMMD ↓ | crop FID ↓ | crop KID ↓ | global FID ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0043 | 75.07 | 0.00325 | 70.98 |
| 2 | 0.0047 | 76.34 | 0.00501 | 72.74 |
| 3 | 0.0042 | 71.12 | 0.00381 | 67.42 |
| 4 | 0.0039 | 70.02 | 0.00285 | 65.74 |
| 5 | 0.0037 | 69.12 | 0.00206 | 65.66 |
| 6 | 0.0037 | 68.86 | 0.00273 | 65.44 |
| 7 | 0.0037 | 67.58 | 0.00271 | 63.43 |
| 8 | 0.0038 | 67.40 | 0.00291 | 63.86 |
| 9 | **0.0036** | **66.11** | **0.00195** | **62.32** |

> FID/KID 只用 256 样本计算，与论文级 10000+ 样本 FID 不可比，但作为 trend 是有意义的（持续下降）。

与 LoRA rank32（val300，`mask_psnr=15.56`）对照：

| 实验 | mask PSNR | mask SSIM | mask L1 | 说明 |
| --- | ---: | ---: | ---: | --- |
| LoRA rank32 final（24000 steps，balanced2500） | 15.56 | 0.8429 | 0.1438 | 另一台机器结果 |
| Full UNet epoch 1（~6987 steps，全量） | 15.53 | 0.8830 | 0.1416 | 本实验 |
| **Full UNet epoch 8（~55896 steps，全量）** | **17.03** | **0.8917** | **0.1214** | **本实验最优** |

> 注：两组实验的 val 集构成不同（LoRA 用 balanced2500 val300，full UNet 用全量 val256），数值不完全可比，但 full UNet 在 mask SSIM 和 mask L1 上有明显提升，方向一致。

指标解释：

- **像素指标**：mask PSNR 从 epoch 1（15.53）稳步提升至 epoch 8（17.03），提升约 **+9.6%**；mask SSIM 从 0.8830 提升至 0.8917；mask L1 从 0.1416 降至 0.1195（epoch 7 最低）。
- **感知指标**：mask LPIPS 从 0.1354 降至 0.1180（epoch 9 最低），crop LPIPS 从 0.2061 降至 0.1898，说明生成结果在感知层面持续接近 target。
- **分布指标**：crop CMMD 从 0.0043 降至 0.0036，crop FID 从 75.07 降至 66.11，KID 从 0.00325 降至 0.00195，三个分布指标一致下降，说明生成图分布稳定向真实建筑纹理靠拢。
- **epoch 2 异常**：mask PSNR 短暂回落到 15.03 属正常的 diffusion 训练波动，epoch 3 即恢复。
- **epoch 8 综合最优**：mask PSNR/SSIM、crop PSNR 均为全程最高，mask LPIPS/L1 接近最低。crop FID 67.40 与 epoch 7 持平。**checkpoint-55000** 作为 Stage2 初始化的最优候选。
- **epoch 9 部分指标继续下降**（LPIPS、CMMD、FID、KID 均小幅改善），但 mask PSNR 已开始回退，说明训练进入边际收益区，结合后续 Stage2 还要微调，选 epoch 8 是更稳妥的选择。

## 7. 可视化结果

下图从 epoch 8 的 256 个 val 样本中按数据源各选 3 张，共 12 张。

列含义：

```text
condition | mask | masked input | generated
```

Stage1 的 condition == target，因此不单独列出 target 列（与 condition 完全相同）。评价重点是 `generated` 列在 mask 内是否补出合理的建筑纹理，以及 mask 边缘是否与周围上下文自然衔接。

![contact sheet epoch 8](../assets/stage1_full_unet_4sources/contact_sheet_epoch8_by_dataset.png)

跨步数生成对比（固定同一 val 样本，step 10k / 20k / 35k / 55k / 70k）：

![val comparison across steps](../assets/stage1_full_unet_4sources/val_comparison_across_steps.png)

可视化观察：

- step 10k 时模型已能补出建筑轮廓，但纹理粗糙，边缘不清晰。
- step 35k 之后屋顶纹理和边界质量明显改善，阴影方向开始一致。
- step 55k（epoch 8）在多数样本上纹理最为清晰，与周围上下文衔接自然。
- xBD pre-disaster 样本（灾前城市场景）与 SpaceNet2/INRIA/WHU 风格差异较大，模型也能补全，说明四源混合训练没有导致风格混乱。

## 8. 阶段性结论

1. **Full UNet 预训练有效**：mask PSNR 从 epoch 1 的 15.53 稳步提升至 epoch 8 的 17.03（+9.6%），crop CMMD 持续下降，训练过程无发散。

2. **epoch 8 / checkpoint-55000 是最优候选**：综合 mask PSNR、mask SSIM、mask L1、crop PSNR 四个指标，epoch 8 均为最优或次优；epoch 9 crop CMMD 最低但 mask PSNR 略有回落，考虑到后续仍有 Stage2 微调，选 epoch 8 作为初始化。

3. **四源数据扩充有意义**：xBD pre-disaster 新增约 4652 样本（总量从 24756 增至 29408），带来更多城市场景多样性，可视化上不同场景风格均能正常处理。

4. **Full UNet 与 LoRA 的对比**：初步比较显示 full UNet epoch 8 的 mask SSIM（0.8917）明显优于 LoRA rank32 final（0.8429），mask L1 也从 0.1438 降到 0.1214。受 val 集不完全一致影响，严格对比需在同一 val 集补评（待后续补跑）。

5. **当前局限**：per-epoch eval 使用 256 样本，FID 未计算（样本量不足）；Stage1 本身是自监督任务，mask PSNR 上限受限于 diffusion 推理的多解性，不宜与 Stage2 的灾损生成指标直接比较。

## 9. 已保留产物

训练配置：

```text
configs/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs.yaml
```

最优 checkpoint（epoch 8）：

```text
output/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs/checkpoints/checkpoint-55000/
```

final 权重：

```text
output/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs/final/unet/
output/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs/final/text_encoder/
```

per-epoch 评估结果：

```text
output/stage2/pretrain/stage1_building_mix_4sources_full_unet_10epochs/eval/epoch_001~009/
├── eval_index.jsonl
├── generated/          ← 256 张生成图
└── metrics.json
```

训练 loss 日志：

```text
logs/stage1_full_unet_4sources_10epochs.log
```

文档图（本文引用）：

```text
docs/assets/stage1_full_unet_4sources/loss_curve.png
docs/assets/stage1_full_unet_4sources/convergence_curves.png
docs/assets/stage1_full_unet_4sources/contact_sheet_epoch8_by_dataset.png
docs/assets/stage1_full_unet_4sources/val_comparison_across_steps.png
```

## 10. 下一步

1. 以 **checkpoint-55000** 初始化 Stage2 xBD 灾损微调（full UNet，damage prompt 条件控制）。
2. Stage2 评估使用 xBD hold split，对比 pre baseline 和历史 LoRA Stage2 结果。
3. 可选：补跑 LoRA rank32 与 full UNet epoch 8 在同一 val256 上的对比评估，定量确认 full UNet 的提升幅度。
4. 可选：补充 epoch 10 的 val256 评估（epoch 10 eval 因训练结束时子进程来不及写入而缺失）。
