# 2026-05-18 汇报版技术路线梳理

本文档用于下午和老师汇报时说明：这个实验现在到底在做什么、为什么这样设计、已经完成了哪些细节、各个数据集当前是什么状态，以及后续还要补哪些工作。

核心任务不是开放式文本生成，而是遥感建筑区域的条件修复：

```text
condition image + mask + 有限 damage/category id -> target image 中对应区域的合理外观
```

其中 `condition image` 提供地理上下文，`mask` 指定需要生成的空间位置，`damage/category id` 表示有限类别控制。自然语言 prompt 不是主控制变量。

## 1. 当前总体思路

现在的路线可以概括为两阶段。

| 阶段 | 训练数据 | 输入/目标 | 目的 |
| --- | --- | --- | --- |
| 第一阶段：遥感建筑域预训练 | SpaceNet2、WHU、INRIA、Zanzibar、AIRS 等建筑物数据集 | `condition=原图`，`target=原图`，`mask=建筑物区域` | 让通用 inpainting 权重先适应遥感建筑物纹理、屋顶边界、阴影和街区结构 |
| 第二阶段：灾损修复微调 | xBD、EBD、BRIGHT 等灾前/灾后配对数据 | `condition=灾前图`，`target=灾后图`，`mask=损毁建筑区域` | 学习不同损毁等级下建筑物从灾前到灾后的局部外观变化 |

增加第一阶段的理由有两个：

1. 相关工作已经证明，先验信息对遥感生成任务是重要的。通用 inpainting 权重主要来自自然图像，直接用于遥感灾损图像会存在明显域差异。
2. 从论文工作量角度，第一阶段可以系统搜集遥感建筑物数据集，构建多源建筑 mask inpainting 预训练数据，并做分组抽样、训练充分性和数据规模实验。

第二阶段不打算走 VLM 式长文本描述路线。xBD 当前空文本控制太弱，但如果给模型一整句复杂描述，可能会把任务从空间 inpainting 带偏到语义理解。更合理的路线是：

```text
空文本 baseline -> 简短类别文本消融 -> damage/category id 结构化控制
```

例如后续只控制：

| id | 含义 |
| ---: | --- |
| 0 | unknown / empty baseline |
| 1 | minor damage |
| 2 | major damage |
| 3 | destroyed |

## 2. 已完成的主要工作

### 2.1 项目组织和配置入口

后续实验统一走 `configs/` 文件夹。当前已整理出的主要配置包括：

| 类型 | 代表配置 |
| --- | --- |
| SpaceNet2 metadata 构建 | `configs/stage2/pretrain/spacenet2_building_inpaint_metadata.yaml` |
| INRIA 512 metadata 构建 | `configs/stage2/pretrain/stage1_inria_building_inpaint_512.yaml` |
| SpaceNet2 smoke test | `configs/stage2/pretrain/spacenet2_smoke_full_unet_100steps.yaml` |
| SpaceNet2 full UNet 训练 | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps.yaml` |
| SpaceNet2 resume 训练 | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_6000steps.yaml`、`configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_9000steps.yaml` |
| xBD smoke test | `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_smoke_200steps.yaml` |
| xBD 空文本微调 | `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps.yaml`、`configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_resume_10000steps.yaml` |
| SpaceNet2 评价 | `configs/evaluation/spacenet2_val414_checkpoint_sweep.yaml` |
| xBD 评价 | `configs/evaluation/xbd_empty_prompt_hold300_checkpoint_sweep_v2.yaml` |
| 第一阶段多源 preview | `configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml` |

相关脚本已经包括：

| 脚本 | 作用 |
| --- | --- |
| `scripts/build_spacenet2_inpaint_metadata.py` | 将 SpaceNet2 转为建筑物 inpainting metadata |
| `scripts/build_stage1_multisource_metadata.py` | 第一阶段多源建筑数据统一 metadata preview |
| `scripts/visualize_stage1_metadata_samples.py` | 可视化 metadata 中的图像、mask、overlay、masked image |
| `scripts/visualize_stage1_raw_downloads.py` | 对正在下载的原始数据做粗检查 |
| `scripts/run_stage2_train_from_config.py` | 从 config 启动 full UNet 训练 |
| `scripts/generate_stage2_inpaint_eval_outputs.py` | 固定验证集生成 inpainting 输出 |
| `scripts/eval_inpaint_outputs.py` | 计算 mask/crop/global 指标，包含 FID 和 CMMD |
| `scripts/run_spacenet2_checkpoint_sweep.py` | SpaceNet2 checkpoint sweep 评价 |
| `scripts/run_xbd_checkpoint_sweep.py` | xBD checkpoint sweep 评价 |
| `scripts/make_spacenet2_large_comparison_assets.py` | 生成 SpaceNet2 局部大图对比 |
| `scripts/generate_technical_route_ppt_0518.py` | 生成下午汇报 PPT |

### 2.2 评价系统已经跑通

当前评价系统不是只看全图，而是按 inpainting 任务拆成几个区域：

| 区域 | 作用 | 是否主看 |
| --- | --- | --- |
| mask 区域 | 只评价模型真正生成的区域 | 主指标 |
| mask-centered crop | 以 mask 为中心裁局部，兼顾建筑和上下文 | 主指标 |
| global 全图 | 看整体图像分布 | 辅助指标 |
| outside mask | 检查 mask 外是否被异常改变 | 检查项 |
| pre baseline | 比较模型是否优于直接使用灾前图 | 必须有 |

已接入的指标：

| 指标 | 作用 |
| --- | --- |
| PSNR / SSIM / L1 | 像素级重建误差 |
| LPIPS | 感知差异 |
| FID / KID | 分布质量，主要看 crop |
| CMMD | CLIP 特征分布距离，当前使用 `openai/clip-vit-base-patch32` |
| 固定样本可视化 | 判断建筑纹理、边界和灾损外观是否合理 |

全图 FID/CMMD 不适合作为唯一结论，因为 xBD 里建筑损毁 mask 往往很小，全图背景会稀释生成区域变化。

## 3. 数据集情况

### 3.1 已接入数据集

#### SpaceNet2 Building Detection

当前用途：第一阶段遥感建筑域预训练 baseline。

| 项目 | 内容 |
| --- | --- |
| 转换后路径 | `data_store/stage1/processed/spacenet2_inpaint` |
| metadata | `data_store/stage1/processed/spacenet2_inpaint/metadata.jsonl` |
| 样本格式 | `condition=原图`，`target=原图`，`mask=建筑 footprint` |
| 总样本数 | 8518 |
| train/val | 8104 / 414 |
| 过滤 | `skipped_small_mask=2075` |
| mask 像素总量 | 665177971 |
| rasterized features | 442648 |

按 AOI 统计：

| AOI | 样本数 |
| --- | ---: |
| AOI_2_Vegas | 3614 |
| AOI_3_Paris | 633 |
| AOI_4_Shanghai | 3348 |
| AOI_5_Khartoum | 923 |

当前判断：

- SpaceNet2 已经证明第一阶段 full UNet 训练有收益。
- 但只用 SpaceNet2 单源还不够，生成结果仍存在屋顶纹理和细节缺失。
- 下一步应扩展到多源建筑数据，而不是只在 SpaceNet2 上盲目加步数。

#### INRIA Aerial 512 Building Inpaint

当前用途：第一阶段遥感建筑域预训练数据扩充。

| 项目 | 内容 |
| --- | --- |
| 转换后路径 | `data_store/stage1/processed/inria_512_inpaint` |
| metadata | `data_store/stage1/processed/inria_512_inpaint/metadata.jsonl` |
| 样本格式 | `condition=原图 patch`，`target=原图 patch`，`mask=建筑 footprint` |
| 原始数据 | 180 张 train image、180 张 train gt，单图 5000x5000 |
| 裁剪方式 | 512x512，无重叠，stride=512 |
| 过滤阈值 | `min_mask_pixels=4096`，约为 512 patch 的 1.56% |
| 总样本数 | 10678 |
| train/val | 10143 / 535 |
| 过滤 | `skipped_small_mask=3902` |
| 可视化 | `results/dataset_visualization/stage1_inria_building_inpaint_512/contact_sheet.png` |

当前判断：

- INRIA 已经形成可训练 patch 数据，能补充 SpaceNet2 之外的航拍城市和建筑形态。
- 空 mask、近空 mask 已经过滤，不把无建筑或训练信号太弱的 patch 放进 metadata。
- 可视化抽查显示 image/mask/overlay 基本对齐，可进入第一阶段混合数据集。

#### xBD by-damage

当前用途：第二阶段灾损修复微调 baseline。

| 项目 | 内容 |
| --- | --- |
| 转换后路径 | `data_store/stage2/processed/xbd_by_damage_all_levels` |
| metadata | `data_store/stage2/processed/xbd_by_damage_all_levels/metadata.jsonl` |
| 样本格式 | `condition=pre`，`target=post`，`mask=minor/major/destroyed 独立损毁 mask` |
| 总样本数 | 6533 |
| min mask pixels | 50 |
| skipped below min pixels | 23770 |

按 split 统计：

| split | 样本数 |
| --- | ---: |
| train | 2670 |
| hold | 928 |
| tier3 | 2935 |

按损毁等级统计：

| damage level | 样本数 |
| --- | ---: |
| minor | 2072 |
| major | 2099 |
| destroyed | 2362 |

当前判断：

- xBD 数据已经可以训练和评价。
- 但样本量不大，且很多 mask 很小，训练信号弱。
- 空文本微调只能作为 baseline，不能证明模型已经学会损毁等级控制。
- 后续需要引入 EBD、BRIGHT 等更多灾损数据，并接入类别条件。

### 3.2 原始数据下载与 data_store 组织

原始下载根目录：

```text
/media/csudxy504/zl/stage1_building_raw
```

项目内软链接：

```text
data_store/external/stage1_building/raw_downloads -> /media/csudxy504/zl/stage1_building_raw
```

说明：2026-05-18 13:55 之后不再使用外置盘下载。已将外置盘上约 19.2GB 的部分下载数据复制到本机项目盘，并从本机盘继续断点续传。

截至 2026-05-19 10:28，本地状态如下。当前无后台下载服务运行，已下载数据可支持下一步 metadata 构建和训练准备。

| 数据集 | 当前占用 | 当前状态 | 用途 | 下一步 |
| --- | ---: | --- | --- | --- |
| WHU Building | 约 5.0G，49135 files | Hugging Face snapshot 已补齐；train image/mask=5732/5732，val=1228/1228，test=1228/1228，缺失 mask=0；已有 64 条 preview 样本 | 第一阶段建筑 mask 预训练 | 开始构建 WHU 512 inpaint metadata |
| INRIA Aerial | 约 26G，1630 files | 18:57 snapshot 正常完成；21:36 已裁成 10678 个 512 patch，并过滤 3902 个空/小 mask patch | 大幅面航拍图，裁 512 patch | 后续纳入第一阶段混合数据集 |
| Zanzibar / Open Cities | 约 16G，53 files | `train_tier_1/znz` 26 item links 已完成；`train_tier_2/znz` 返回 404，错误重启已停止；已有 COG/GeoJSON 可粗看 | 补充区域、屋顶形态和建筑密度 | 先用 `train_tier_1` 做 geospatial window extraction |
| Massachusetts Buildings | 0 | 原始源 403，暂时搁置 | 备选建筑物数据 | 后续找镜像源或替代数据 |
| AIRS | 待下载 | 尚未接入 | 屋顶纹理丰富，适合补第一阶段 | 确认下载源和许可后接入 |

阶段化入口：

```text
data_store/stage1/raw
data_store/stage1/processed
data_store/stage1/previews
data_store/stage2/raw
data_store/stage2/processed
```

说明：后续新实验优先引用 `data_store/stage1` 和 `data_store/stage2`；旧的 `full/`、`train/`、`hold/`、`tier3/`、`test/`、`external/` 保留为兼容已有配置的真实存储位置。

#### 第一阶段多源 preview

当前已经做了第一阶段多源 metadata preview：

| 项目 | 内容 |
| --- | --- |
| config | `configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml` |
| 输出路径 | `data_store/full/stage1_multisource_preview` |
| metadata | `data_store/full/stage1_multisource_preview/metadata.jsonl` |
| 样本数 | 64 |
| 来源 | 当前全部来自 WHU 已下载的 image/mask 配对 |
| split | train=62，val=2 |

WHU preview 可视化：

![](../results/dataset_visualization/stage1_multisource_preview/contact_sheet.png)

INRIA 和 Zanzibar 当前 raw 数据检查：

![](../results/dataset_visualization/stage1_raw_partial/inria_test_images_contact_sheet.png)

![](../results/dataset_visualization/stage1_raw_partial/zanzibar_overview_contact_sheet.png)

当前判断：

- WHU 的 image/mask 配对已经能进入统一 metadata。
- INRIA 已完成 512 patch 裁剪和可视化抽查，能进入统一 metadata。
- Zanzibar 已能做 overview 检查，但正式训练样本需要按 COG 和 GeoJSON 做精确切片。

### 3.3 待接入或备选数据集

| 数据集 | 定位 | 当前判断 |
| --- | --- | --- |
| AIRS | 第一阶段建筑/屋顶纹理数据 | 高优先级待下载 |
| EBD | 第二阶段灾损修复数据 | 用于扩大 xBD 风格灾损样本 |
| BRIGHT | 第二阶段灾损/变化数据 | 用于增强灾害类型和区域泛化 |
| LEVIR-CD | 建筑变化检测数据 | 可作为对照或辅助，不作为当前主线 |
| WHU-CD | 建筑变化检测数据 | 可作为对照或辅助，不作为当前主线 |
| Massachusetts | 第一阶段建筑物数据 | 当前源 403，暂时搁置 |

## 4. 已完成实验细节

### 4.1 SpaceNet2 第一阶段 full UNet

实验目的：验证 full UNet 微调是否能让 Stable Diffusion Inpainting 适应遥感建筑域。

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 数据 | `data_store/full/building_inpaint_spacenet2` |
| 训练模式 | full UNet fine-tuning |
| resolution | 512 |
| effective batch | 4 |
| learning rate | `1e-5` |
| prompt | `satellite image of buildings` |
| 训练步数 | base + checkpoint-1000 到 checkpoint-9000 |
| 评价集 | val414 |
| 输出目录 | `output/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps` |

关键指标：

| checkpoint | mask PSNR | mask SSIM | mask LPIPS | crop LPIPS | crop FID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 20.3194 | 0.8653 | 0.0812 | 0.1369 | 61.5986 | 0.0113 |
| 3000 | 21.2793 | 0.8819 | 0.0693 | 0.1124 | 50.5290 | 0.0060 |
| 6000 | 22.2451 | 0.8895 | 0.0634 | 0.1036 | 47.1818 | 0.0069 |
| 7000 | 22.3315 | 0.8926 | 0.0640 | 0.1030 | 46.6568 | 0.0056 |
| 9000 | 21.9267 | 0.8884 | 0.0652 | 0.1062 | 47.7132 | 0.0050 |

收敛曲线：

![](assets/spacenet2_stage1/convergence_val414.png)

训练 loss：

![](assets/spacenet2_stage1/train_loss_9000.png)

局部大图对比：

![](assets/ppt_0518/spacenet2_large_comparison_01.png)

![](assets/ppt_0518/spacenet2_large_comparison_02.png)

![](assets/ppt_0518/spacenet2_large_comparison_03.png)

当前结论：

- SpaceNet2 第一阶段训练相比 base inpainting 有明显提升。
- 7000 step 在多数 mask/crop 指标上较好。
- 9000 step 没有整体继续提升，说明单一 SpaceNet2 上继续加步数收益有限。
- 可视化能看到模型开始补出建筑形态，但屋顶纹理、阴影和边界细节仍不够。
- 曲线有收敛趋势，但还没有达到足够平滑的平台期，训练轮数和数据规模仍不足。

### 4.2 xBD rank8 LoRA 历史 baseline

| 项目 | 内容 |
| --- | --- |
| 数据 | xBD by-damage full image |
| prompt | 空文本 |
| LoRA rank | 8 |
| steps | 10000 |
| 耗时 | 约 11h43m |
| 输出 | `output/stage2/stage2_by_damage_empty_prompt_rank_ablation/rank8` |

当前结论：

- 这个实验证明训练链路可以跑通。
- 但全图中损毁建筑 mask 太小，训练信号弱。
- rank8 的结果不能用来判断 LoRA 是否不够，也不能作为最终主结论。
- 后续 LoRA rank 消融必须在同一数据、同一初始化和同一评价框架下重新做。

### 4.3 xBD 空文本 full UNet 微调

实验目的：从 SpaceNet2-7000 初始化，测试只用空文本、pre 图和损毁 mask 时，模型是否能学习灾后局部外观。

| 项目 | 设置 |
| --- | --- |
| 初始化 | SpaceNet2 `checkpoint-7000` |
| 数据 | xBD by-damage train |
| condition | pre-disaster |
| target | post-disaster |
| mask | minor / major / destroyed 独立 mask |
| prompt | 空文本 |
| training mode | full UNet |
| learning rate | `5e-6` |
| effective batch | 4 |
| steps | 10000 |
| 评价集 | hold300 |
| 输出目录 | `output/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps` |

hold300 十点评估：

| checkpoint | mask PSNR | mask SSIM | mask L1 | crop LPIPS | crop FID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 14.5850 | 0.8860 | 0.1615 | 0.4065 | 114.6650 | 0.009827 |
| 5000 | 15.0872 | 0.8889 | 0.1516 | 0.4050 | 115.0383 | 0.009568 |
| 8000 | 15.3150 | 0.8899 | 0.1471 | 0.4047 | 114.6525 | 0.009534 |
| 10000 | 15.1575 | 0.8895 | 0.1497 | 0.4046 | 114.7189 | 0.009458 |

收敛曲线：

![](assets/xbd_empty_prompt_finetune/convergence_hold300.png)

训练 loss：

![](assets/xbd_empty_prompt_finetune/train_loss_10000.png)

可视化：

![](assets/xbd_empty_prompt_finetune/visual_8000_hold300_group1.png)

当前结论：

- 训练没有发散，权重确实更新。
- 像素指标在 8000 step 附近略好。
- FID/CMMD 改进很弱，说明分布级生成质量没有明显改善。
- 空文本、样本少、mask 小共同导致训练信号有限。
- 这个实验只能作为 baseline，不能证明模型已经学会多等级灾损生成。

## 5. 当前关键问题

| 问题 | 表现 | 后续处理 |
| --- | --- | --- |
| 一阶段数据不足 | SpaceNet2 有改善，但纹理仍缺失 | 接入 WHU、INRIA、Zanzibar、AIRS 等多源建筑数据 |
| 训练还不充分 | 曲线有趋势但未形成稳定平台期 | 按 epoch 设计 5/10/20 epoch，保留至少 10 个 checkpoint 点 |
| xBD 空文本条件弱 | 无法表达 minor/major/destroyed 区别 | 做简短类别文本和 damage/category id 对照 |
| mask 小导致信号弱 | 全图指标和全图训练容易被背景稀释 | 主看 mask 和 mask-centered crop，必要时做 crop 训练 |
| LoRA rank 结论不足 | rank8 历史实验同时受数据和 mask 影响 | 在同一设置下比较 rank8/32/64/128/full |
| 评价指标需验证 | FID/CMMD 对小 mask 不敏感 | 比较 mask/crop/global 与可视化的一致性 |

## 6. 下一步工作计划

### 时间节点：预计 2026 年 6 月中旬完成一轮实验闭环

| 时间 | 优先级 | 任务 | 产物 | 判断标准 |
| --- | --- | --- | --- | --- |
| 2026-05-18 至 2026-05-20 | P0 | 完成 WHU/INRIA/Zanzibar 下载与基础完整性检查 | raw 数据、下载日志、初步样本统计 | 每个数据源至少形成可训练子集；失败项有记录 |
| 2026-05-20 至 2026-05-24 | P0 | 构建第一阶段多源建筑 metadata，并做数据校验 | `stage1_building_mix`、分源统计、contact sheet | image/mask 对齐；mask 面积分布合理；异常样本被过滤 |
| 2026-05-24 至 2026-05-27 | P0 | 接入新增内容并做 smoke test | 新增数据源/类别条件 config、metadata preview、20 张可视化 | 新增数据或条件能从 configs 跑通训练和评价链路 |
| 2026-05-27 至 2026-06-07 | P0 | 多源建筑 full UNet 第一阶段长训练 | 5/10/20 epoch 或等价 step checkpoints | 至少 10 个 checkpoint 点；mask/crop 指标有趋势；纹理可视化改善 |
| 2026-06-07 至 2026-06-10 | P0 | 第一阶段收敛性和最佳 checkpoint 选择 | 收敛曲线、指标表、固定样本对比图 | 判断是否进入平台期；确定 xBD 微调初始化权重 |
| 2026-06-10 至 2026-06-13 | P1 | xBD 灾损微调对照 | 空文本 baseline、damage/category id 对照、checkpoints | 与 pre baseline、SpaceNet 初始化对比，验证条件控制是否有效 |
| 2026-06-13 至 2026-06-14 | P1 | 完整评价框架复跑和结果校验 | mask/crop/global 指标、分损毁等级结果、可视化 | 主看 mask 和 mask-centered crop；确认指标与肉眼结果一致 |
| 2026-06-14 至 2026-06-15 | P0 | 整理阶段总结和汇报材料 | 实验总结文档、关键图表、下一步论文计划 | 能清楚回答：是否收敛、是否学到遥感纹理、灾损微调是否有效 |

如果 WHU/INRIA 下载继续受到 HuggingFace 限流影响，不把下载作为长时间阻塞项；第一阶段不等待所有数据完全到齐，先用 SpaceNet2、Zanzibar `train_tier_1`、已下载的 WHU/INRIA 子集启动训练，后续把新增数据作为增量实验补入。

### P0：完成第一阶段多源建筑数据

1. 继续完成 WHU 和 INRIA 低并发断点续传。
2. 先把已完成的 Zanzibar `train_tier_1` 接入 metadata，暂不再请求返回 404 的 `train_tier_2`。
3. 优先确认 AIRS 下载源和许可。
4. 将 WHU、INRIA、Zanzibar、AIRS 转成统一 metadata。
5. 每个数据集都做 image/mask/overlay/masked image 可视化检查。
6. 统计每个数据集样本数、mask 面积分布、分辨率、区域来源。

第一阶段训练数据应考虑分组抽样：

| 分组维度 | 目的 |
| --- | --- |
| 数据集来源 | 避免单一数据集主导 |
| 城市/区域 | 增加地理泛化 |
| 分辨率 | 避免尺度分布混乱 |
| 建筑密度 | 覆盖稀疏/密集建筑场景 |
| mask 面积 | 避免全是过小或过大的 mask |

### P0：做更充分的一阶段训练

当前 effective batch 约为 4，训练步数应按 epoch 换算：

```text
steps = train_samples * epochs / effective_batch
```

示例：

| 训练样本数 | 5 epoch | 10 epoch | 20 epoch |
| ---: | ---: | ---: | ---: |
| 10000 | 12500 steps | 25000 steps | 50000 steps |
| 30000 | 37500 steps | 75000 steps | 150000 steps |
| 80000 | 100000 steps | 200000 steps | 400000 steps |

训练充分性的判断不能只看 train loss，而要结合：

- train loss 不发散。
- val mask/crop 指标多个 checkpoint 连续无提升。
- 相比 base inpainting 有稳定提升。
- 固定样本可视化中建筑纹理、边界和阴影改善。
- 不同数据源和 mask 面积桶上都有效。

### P1：灾损数据扩充和类别控制

第二阶段需要继续接入：

| 数据集 | 用途 |
| --- | --- |
| EBD | 扩大 xBD 风格灾损样本 |
| BRIGHT | 增加灾害类型、区域和传感器泛化 |
| xBD tier3/hold | 合理设计验证和测试，避免泄漏 |

类别控制实验建议：

| 实验 | 目的 |
| --- | --- |
| empty prompt | 最小 baseline |
| short class text | 检查一句类别文本是否有帮助或干扰 |
| damage id embedding | 更符合任务背景的结构化控制 |
| multi-category mask id | 后续扩展到建筑以外类别 |

### P2：LoRA / full UNet 消融

后续需要在同一数据和评价框架下比较：

| 设置 | 目的 |
| --- | --- |
| LoRA rank8 | 历史低容量 baseline |
| LoRA rank32 | 低成本主对照 |
| LoRA rank64 | 中等容量 |
| LoRA rank128 | 高容量 |
| full UNet | 上限 baseline |

## 7. 汇报时建议强调的结论

1. 当前已经跑通了数据构建、训练、评价和可视化闭环。
2. SpaceNet2 full UNet 实验证明，一阶段遥感建筑域微调是有收益的。
3. 但 SpaceNet2 单源和当前训练轮数还不足，生成建筑纹理仍不够真实，后续要扩多源建筑数据并充分训练。
4. xBD 空文本微调说明灾损阶段不能只靠空文本和小样本硬跑，需要更强的类别控制和更多灾损数据。
5. 评价体系要以 mask 和 mask-centered crop 为主，全图 FID/CMMD 只能作为辅助。
6. 后续论文贡献可以组织为：多源遥感建筑 inpainting 预训练、灾损类别条件修复、分层评价体系和下游验证。
