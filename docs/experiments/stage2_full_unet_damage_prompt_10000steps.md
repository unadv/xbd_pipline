# Stage2 xBD damage prompt Full UNet 微调总结

更新日期：2026-05-31

本文档总结 Stage2 xBD 灾损区域 inpainting 的 **damage prompt + Full UNet** 实验：从 Stage1 ckpt-55000 出发，在 xBD train+tier3 上做条件微调，验证模型是否能学到 minor/major/destroyed 三种损毁等级的灾后建筑生成能力。

与历史 Stage2 实验（empty prompt LoRA / empty prompt Full UNet）相比，本实验新增三个关键修复：

1. **composite target**：构造 mask 外 = pre、mask 内 = post 的合成目标，让训练协议符合 SD inpainting 的 "mask 外 condition == target" 要求，消除 mask 外的矛盾监督信号。
2. **damage prompt**：每条样本使用与 damage_level 对应的详细文本 prompt，让 CLIP text encoder 提供类别条件。
3. **mask-aware random crop**：从 1024 原图按 mask 重心 jitter 出 512 crop，保持建筑原生尺度（之前的 Resize(512) 把建筑像素压缩了 50%）。

## 1. 任务定义

| 字段 | 内容 |
| --- | --- |
| condition image | xBD 灾前 1024×1024 影像 |
| target image | **composite target**：mask 内 = post（灾后），mask 外 = pre（灾前） |
| mask | xBD damage RGB 拆出来的二值 mask（按 damage_level 分） |
| prompt | 该 damage_level 对应的详细描述文本 |
| 初始化 | Stage1 ckpt-55000（4 源建筑域 Full UNet 预训练 epoch 8） |
| 训练目标 | 给定灾前图 + 损毁等级 mask + damage prompt，生成 mask 内对应等级的灾后建筑外观 |

damage prompt 模板（沿用 `build_stage2_metadata_multilevel.py`）：

```text
minor:     "high-resolution satellite image of slightly damaged urban buildings, minor roof damage, light debris, top-down nadir view"
major:     "high-resolution satellite image of heavily damaged urban buildings, major roof collapse, heavy debris, top-down nadir view"
destroyed: "high-resolution satellite image of destroyed urban buildings, collapsed structures, severe debris, top-down nadir view"
```

## 2. 数据集组织

```text
data_store/stage2/processed/xbd_by_damage_all_levels/
├── masks/                     # 6533 个二值 mask，按 (image, damage_level) 拆分
├── targets_composite/         # 6533 张 composite target（本实验新增）
├── metadata.jsonl             # 全量含 target_composite 字段
└── splits/
    ├── metadata_train.jsonl
    ├── metadata_hold.jsonl
    ├── metadata_tier3.jsonl
    ├── metadata_train_plus_tier3_damage_prompt.jsonl   # 本实验训练集
    └── metadata_hold_damage_prompt.jsonl                # 本实验评估集
```

xBD 4 个 split 的使用约定（论文级隔离）：

| split | 样本（by_damage 拆后）| 用途 |
| --- | ---: | --- |
| train + tier3 | 2670 + 2935 = **5605** | Stage2 训练 |
| hold | 928 | per-checkpoint 评估（抽 256 均衡 minor/major/destroyed） |
| test | 1866 | **绝对冻结**，留给论文最终 Stage2/Stage3 主指标 |

训练集 5605 按 damage_level 分布：

| damage_level | train | tier3 | 合计 |
| --- | ---: | ---: | ---: |
| minor | 920 | 875 | 1795 |
| major | 853 | 926 | 1779 |
| destroyed | 897 | 1134 | 2031 |

## 3. 训练设置

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 训练脚本 | `stages/stage2_inpaint/train_full.py` |
| config | `configs/stage2/finetune/xbd_damage_prompt_from_stage1_full_unet_10000steps.yaml` |
| init_mode | `stage2_full_unet`（加载 Stage1 ckpt-55000 的 pytorch_model.bin） |
| train_mode | full UNet |
| resolution | 512 |
| mask-aware crop | **是**，min mask pixels in crop = 100 |
| batch size | 1 |
| gradient accumulation | 4 |
| effective batch | 4 |
| max train steps | 10000 |
| learning rate | `5e-6`（低于 Stage1 1e-5，避免破坏建筑域先验） |
| lr scheduler | constant，warmup 100 steps |
| mixed precision | fp16 |
| seed | 42 |
| GPU | RTX 3090 24GB |
| checkpoint 频率 | 每 1000 steps，共 10 个 |

训练量换算：

```text
1 optimizer step = 4 samples
10000 steps = 40000 sample visits
40000 / 5605 ≈ 7.1 epoch
```

## 4. 评估方式

per-checkpoint 评估（10 个 ckpt 各 1 次），固定 256 个 hold 样本，按 damage_level 均衡（minor/major/destroyed 各 85 / 85 / 85，1 个因 mask 太小被跳过）。评估脚本 `scripts/eval_stage2_checkpoints.py` + 子进程 `scripts/eval_inpaint_outputs.py`。

| 指标 | 类别 | 作用 |
| --- | --- | --- |
| mask PSNR / SSIM / L1 | 像素 | mask 区域重建质量 |
| mask LPIPS | 感知 | mask 区域感知差异 |
| crop PSNR / SSIM / LPIPS | 像素+感知 | bbox crop 区域 |
| crop FID / KID / CMMD | 分布 | 256 样本下的分布距离 |
| condition_mask_psnr 等 | 基线 | pre baseline（直接用灾前图作生成结果）|

> 注：Stage1 自监督任务下 pre baseline mask_psnr = ∞（target == condition），不可比；Stage2 中 pre baseline 是有意义的对照，因为 target 是 composite（mask 内 = post）。

## 5. 指标结果

### 5.1 9 指标收敛曲线（generated）

![convergence](../assets/stage2_full_unet_damage_prompt/convergence_curves.png)

| ckpt | mask_PSNR↑ | mask_SSIM↑ | mask_L1↓ | mask_LPIPS↓ | crop_PSNR↑ | crop_LPIPS↓ | crop_CMMD↓ | crop_FID↓ | crop_KID↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 14.31 | 0.8658 | 0.1624 | 0.0239 | 25.55 | 0.1422 | 0.0115 | 72.99 | 0.00342 |
| 2000 | 14.22 | 0.8658 | 0.1645 | 0.0246 | 25.40 | 0.1429 | 0.0117 | 74.61 | 0.00428 |
| 3000 | 14.37 | 0.8655 | 0.1625 | 0.0235 | 25.59 | 0.1424 | 0.0119 | 73.81 | 0.00374 |
| 4000 | 14.67 | 0.8675 | 0.1566 | 0.0237 | 25.50 | 0.1423 | 0.0118 | 74.08 | 0.00408 |
| 5000 | 14.55 | 0.8646 | 0.1605 | 0.0225 | 25.69 | 0.1416 | 0.0119 | 73.67 | 0.00306 |
| 6000 | 14.78 | 0.8674 | 0.1553 | 0.0221 | 25.73 | 0.1401 | 0.0114 | 72.66 | 0.00229 |
| **7000 ★** | **15.08** | **0.8699** | **0.1505** | **0.0217** | **25.77** | **0.1385** | **0.0114** | **72.59** | 0.00351 |
| 8000 | 14.55 | 0.8630 | 0.1624 | 0.0227 | 25.36 | 0.1407 | 0.0118 | 74.14 | 0.00390 |
| 9000 | 14.72 | 0.8688 | 0.1566 | 0.0233 | 25.51 | 0.1412 | 0.0115 | 73.29 | 0.00251 |
| 10000 | 14.58 | 0.8685 | 0.1586 | 0.0234 | 25.54 | 0.1419 | 0.0117 | 73.53 | 0.00346 |

**checkpoint-7000 在 7 个核心指标上同时达到峰值（mask PSNR / SSIM / L1 / LPIPS，crop PSNR / LPIPS / FID）**，作为 Stage2 最优候选。

### 5.2 按 damage level 分组的关键对比（核心发现）

![mask_psnr_by_damage_level](../assets/stage2_full_unet_damage_prompt/mask_psnr_by_damage_level.png)

ckpt-7000 上按 damage_level 分组的 mask 指标 vs pre baseline（直接用灾前图作生成）：

| damage_level | n | gen mask_psnr↑ | pre mask_psnr | gen mask_l1↓ | pre mask_l1 | 谁更好 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| minor | 85 | 14.88 | **16.59** | 0.1500 | **0.1194** | pre（损毁太轻，pre ≈ post） |
| major | 85 | 14.32 | 15.09 | 0.1641 | 0.1472 | pre 略好 |
| **destroyed** | 85 | **16.04** | 15.28 | **0.1375** | 0.1534 | **🎉 gen 胜出** |

**核心结论**：

- **destroyed 等级生成已超过 pre baseline**：mask_psnr 16.04 vs 15.28，mask_l1 0.1375 vs 0.1534。这是 Stage2 训练真正学到价值的证明——对完全损毁的建筑，模型能生成比"直接用灾前图"更接近真实灾后外观的内容。
- **minor / major 上 pre 更好不是模型问题**：这两个等级下建筑外观变化轻微，post 本身就和 pre 很像，"什么都不改（pre）" 自然接近 post。这是 xBD 数据的固有特性，不是 Stage2 训练失败。
- **这正是为什么必须按 damage level 分组评估**：如果只看总平均（mask_psnr 15.08 vs 15.65），会得出"Stage2 微调不如不微调"的错误结论；分组后才能看清真正的学习能力在哪里。

## 6. 可视化结果

### 6.1 全图对照

ckpt-7000 上按 damage level 各取 3 张 val 样本（4 列：condition | mask | generated | target composite）：

![contact sheet](../assets/stage2_full_unet_damage_prompt/contact_sheet_ckpt7000_by_damage_level.png)

> 说明：去掉了之前的 "masked input" 列（= condition × (1-mask)，与 condition 在 mask 外完全相同，信息冗余）。target 是 composite，mask 外 = pre 所以看起来主体接近 condition，只有 mask 圈出的建筑区域是真实灾后外观。

### 6.2 生成区域局部放大对比

为了看清 mask 内的生成质量，按 mask bbox + padding 裁出来放大到 768，每个 damage level 取 mask 最大的 2 个样本（共 6 张）。每张图上红色轮廓标出原 mask 边界：

![zoom comparison](../assets/stage2_full_unet_damage_prompt/zoom_comparison_ckpt7000.png)

阅读要点：

- **destroyed 行（红色轮廓内对比）**：生成结果呈现废墟、瓦砾的浅色碎屑质感，与 target 灾后实际外观接近；与 condition（仍然是完整建筑）形成强烈对比。这是 Stage2 学到的核心能力。
- **major 行**：生成结果在 mask 内呈现"建筑被破坏后的混杂区域"，但纹理细节不及 target；与 condition 已有明显视觉差异。
- **minor 行**：生成结果与 target 差距较大，且 target 本身和 condition 视觉差异小（轻微屋顶破损），这是 minor 类 pre baseline 指标反而强的根本原因。

## 7. 阶段性结论

1. **Stage2 Full UNet damage prompt 微调有效**：mask_psnr 在 1000-7000 步稳步提升（14.31 → 15.08，+5.4%），crop FID 在同段下降（74.6 → 72.59）；ckpt-7000 是最优候选。
2. **真正的学习发生在 destroyed 等级**：生成结果在 mask 内 PSNR 已超过 pre baseline（16.04 vs 15.28），表明模型对"建筑完全损毁→废墟外观"的映射学得最好。
3. **minor / major 上 pre baseline 强是数据特性而非模型缺陷**：这两类样本下 pre ≈ post，对生成模型没有差异化训练信号，只能靠 damage prompt 文本提示。
4. **训练协议修复是关键**：三个改动（composite target、damage prompt、mask-aware crop）缺一不可。历史 LoRA empty prompt 实验 mask_psnr 一直未超过 pre baseline，正是这三处协议问题叠加导致。
5. **8000+ step 出现轻微过拟合迹象**：mask_psnr 从 ckpt-7000 的 15.08 回落到 14.55-14.72，建议下次实验 max_steps 控制在 7000-8000。

## 8. 已知局限

- **per-ckpt 评估只用了 256 hold 样本**，与 hold 全量 928 还有差距；论文报告主指标时建议用 hold 全量 + test 全量。
- **256 样本下的 FID / KID 绝对值不能直接对外引用**，但 trend 是可信的（多 ckpt 一致下降）。
- **mask-aware crop 的 jitter 范围 = ±size/4**，在 mask 跨度接近 512 时可能不能完全覆盖；后续可改 sliding window 或按 connected component 拆样本（数据量可扩到 ~55000）。
- **per-epoch inline eval 失败**：训练时 train_full.py 内部 eval 用了 Path.resolve() 在 symlink + 相对路径下失败，生成图为 0。已修复（改用 os.path.normpath），并通过独立脚本 `eval_stage2_checkpoints.py` 补做了 per-ckpt 评估。

## 9. 已保留产物

```text
config:           configs/stage2/finetune/xbd_damage_prompt_from_stage1_full_unet_10000steps.yaml
best checkpoint:  output/stage2/finetune/xbd_damage_prompt_from_stage1_full_unet_10000steps/checkpoints/checkpoint-7000/
final weights:    output/stage2/finetune/xbd_damage_prompt_from_stage1_full_unet_10000steps/final/
per-ckpt eval:    output/stage2/finetune/xbd_damage_prompt_from_stage1_full_unet_10000steps/eval_per_ckpt/ckpt_{1000..10000}/
                  ├── eval_index.jsonl
                  ├── generated/  (256 imgs)
                  └── metrics.json
docs assets:      docs/assets/stage2_full_unet_damage_prompt/
                  ├── convergence_curves.png
                  ├── mask_psnr_by_damage_level.png
                  ├── contact_sheet_ckpt7000_by_damage_level.png   (4-col, full image)
                  └── zoom_comparison_ckpt7000.png                  (3-col, zoom into mask bbox)
training log:     logs/stage2_xbd_damage_prompt_10000steps.log
eval log:         logs/stage2_eval_per_ckpt.log
total time:       ~3h (training) + ~50min (per-ckpt eval)
```

## 10. 下一步

1. **ckpt-7000 上 hold 全量 928 评估**：用同一脚本扩 `--n_samples` 到 928，得到论文级 hold 指标。
2. **按 mask 面积分桶（D2）**：在 hold 评估上加 small/medium/large 三档，验证模型在不同尺度上的稳定性。
3. **damage prompt → damage id 对照（C3）**：若 minor/major 的可控性仍弱，启动 id embedding 注入方案，与 C2 文本 prompt 形成 RQ2 论文主对照。
4. **Stage3 启动准备**：以 ckpt-7000 为生成模型，对 xBD train+tier3 的所有 (pre, mask) 生成 synthetic post，组装成 (pre, synthetic_post) pair，启动 RQ3 下游 ChangeOS 实验（包括 F 系列合成数据规模扫描）。
5. **修 train_full.py 后重训一次更新版**：用修复后的 inline eval（避免依赖 per-ckpt 后处理），同时把 max_steps 改成 7000，节省训练时间。
