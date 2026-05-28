# 遥感建筑损毁 Inpainting 技术路线详细说明

更新日期：2026-05-17

本文档用于说明当前项目的技术路线、已经完成的实验、尚未完成的实验，以及每一步如何判断是否有效。主维护文档只保留看板，本文件保留较完整的方法论和实验规划。

## 0. 2026-05-18 汇报版路线修订

当前对技术路线的表述应更明确：

1. 第一阶段遥感建筑域预训练不是临时增加的实验，而是由两点支撑：相关工作已经证明先验信息重要；同时从论文工作量角度，需要系统搜集和组织遥感建筑物数据集。
2. 第一阶段数据应参考相关论文中的建筑物数据源，按数据集来源、城市/区域、分辨率、建筑密度和 mask 面积分布做分组抽样，组合成可统计、可复现的训练样本。
3. SpaceNet2 full UNet 实验已经看到收敛趋势，但训练轮数还不足，曲线还没有进入稳定平台期；局部大图可视化显示模型开始补出建筑形态，但屋顶纹理、阴影和边界细节仍明显不足。
4. xBD 微调阶段，空文本控制太弱；但也不应直接做 VLM 式长文本描述，因为这可能把任务从空间 inpainting 带偏到语义描述理解。更符合任务背景的是空文本 baseline、简短类别文本消融和有限 damage/category id 控制。
5. 后续汇报中应强调：文本不是主贡献，类别控制和 mask 条件才是主控制量。

## 1. 任务背景

项目目标是研究遥感建筑损毁场景下的条件生成/修复问题：

```text
给定灾前遥感影像 + 需要变化或损毁的建筑区域 mask
生成灾后影像中对应建筑区域的合理外观
```

模型形式是 Stable Diffusion Inpainting 或同类 latent diffusion inpainting。训练样本统一为：

```text
condition_image: 条件图像
target_image: 目标图像
mask: 需要生成的区域
prompt/condition: 固定文本或有限类别条件
```

这个任务和普通文本生成不同。当前研究对象不是开放自然语言描述，而是遥感建筑区域的有限条件编辑。真正关键的控制量是：

| 条件 | 作用 |
| --- | --- |
| condition image | 提供地理上下文、道路、周边建筑和灾前状态 |
| mask | 指定模型应该修改/生成的空间位置 |
| damage/category id | 指定生成目标类型，例如 minor、major、destroyed 或其他类别 |
| prompt text | 可作为固定模板或消融变量，但不应作为主控制方式 |

因此，当前路线应该围绕 mask 和有限类别控制展开，而不是围绕自然语言 prompt 展开。

## 2. 总体技术路线

当前采用两阶段路线。

### 2.1 第一阶段：遥感建筑域预训练

第一阶段使用单时相遥感图像和建筑 mask，训练模型补全被 mask 遮住的建筑区域：

```text
condition_image = 原始遥感图像
target_image = 同一张原始遥感图像
mask = 建筑 footprint / roof mask
```

它不学习灾损，也不学习前后变化。它的目标是让原始 inpainting 权重适应遥感域：

- 遥感影像的纹理和颜色分布。
- 屋顶材质、阴影和边界。
- 建筑与道路、空地、植被的空间关系。
- 512 patch 中建筑 mask 的常见形态。

当前第一阶段不应只依赖 SpaceNet2。需要把 WHU、INRIA、Zanzibar、AIRS、Massachusetts 等建筑 mask 数据统一到同一 metadata contract 中，再做较充分训练。

### 2.2 第二阶段：灾损修复微调

第二阶段使用灾前/灾后配对数据：

```text
condition_image = pre_disaster
target_image = post_disaster
mask = 损毁建筑区域
condition_id = damage level
```

它的目标是让第一阶段已经学过遥感建筑纹理的模型进一步学习：

- 灾后建筑破坏外观。
- minor / major / destroyed 等损毁等级差异。
- 局部损毁区域和周围未损毁上下文的一致性。
- 不同灾害事件、不同城市和不同建筑密度下的泛化。

当前已经做了 xBD 空文本 baseline。后续需要接入 EBD、BRIGHT 等数据，并加入有限 damage/category id 条件。

### 2.3 B3-CDG 对本项目的可借鉴点

B3-CDG 从 WHU、Zanzibar、INRIA、xBD 四个单时相建筑 mask 数据源中各随机选取 2500 张，形成 10000 张 512x512 图像；其中 4000 张按比例用于训练 B3-CDG 生成器，剩余 6000 张用于推理生成伪双时相变化样本。论文中生成器适配采用 LoRA，AdamW，学习率 `6e-5`，训练 200 epoch，mask dilation factor 为 `10`。

对本项目可借鉴的是：

| 可借鉴点 | 本项目对应做法 |
| --- | --- |
| 多源建筑 mask 数据混合 | 第一阶段接入 SpaceNet2、WHU、INRIA、Zanzibar、AIRS 等 |
| 4000 样本训练 200 epoch | 不只追求样本数，也要保证每张图被充分学习；按样本数换算 5/10/20 epoch 或更高 epoch |
| LoRA 适配生成器 | 后续做 LoRA rank 与 full UNet 对照 |
| mask dilation | 增加 dilation=0/8/16/32 px 消融，重点看边界和阴影 |
| 生成数据下游验证 | 后续不仅看 FID/CMMD，也看损毁识别或变化检测是否受益 |

不能直接照搬的是：

| 差异 | 原因 |
| --- | --- |
| B3-CDG 是二值建筑变化 | 本项目是多等级建筑损毁修复 |
| B3-CDG 训练 LoRA | 当前主实验是 full UNet，上限和成本不同 |
| B3-CDG 使用文本和 mask prompt | 本项目核心条件应是 mask 与有限 damage/category id |
| B3-CDG 4000 张不是灾损配对 | 它们是单时相建筑 mask 数据，用于生成伪变化，不等同于 xBD/EBD 灾损监督 |



## 3. 数据组织

### 3.1 统一 metadata 格式

后续所有训练数据应尽量转换为同一类记录：

```json
{
  "condition_image": "relative/or/absolute/path.png",
  "target_image": "relative/or/absolute/path.png",
  "mask": "relative/or/absolute/mask.png",
  "prompt": "",
  "dataset": "xbd",
  "split": "train",
  "damage_level": "major",
  "condition_id": 2
}
```

第一阶段可以没有 `damage_level`，但应保留 `dataset`、`split`、`mask_pixels`、`image_id` 等字段，方便后续按数据集、mask 面积和场景统计。

### 3.2 第一阶段数据

| 数据集 | 当前状态 | 用途 |
| --- | --- | --- |
| SpaceNet2 | 已接入，8518 个有效样本 | 已完成第一阶段 baseline |
| WHU Building | 下载中，HF token 断点续传 | 高优先级建筑 mask 预训练数据 |
| INRIA Aerial | 下载中，HF snapshot 断点续传 | 大幅面航拍图，可裁切出大量 512 patch |
| Zanzibar/Open Cities | 下载中，Source Cooperative raw COG/GeoJSON | 与 B3-CDG 相关，补充区域和建筑形态 |
| AIRS | 待下载 | 屋顶/建筑纹理丰富，可显著扩大样本量 |
| Massachusetts | 当前源 403，暂时搁置 | 可作为补充数据 |

第一阶段混合数据集要输出：

- 每个来源的数据量。
- 每个来源的 mask 面积分布。
- 每个来源的可视化样本。
- 训练/验证 split。
- 统一 metadata。

### 3.3 第二阶段数据

| 数据集 | 当前状态 | 用途 |
| --- | --- | --- |
| xBD | 已接入 | 当前主灾损微调数据 |
| EBD | 待接入 | 扩大 xBD 风格灾损样本 |
| BRIGHT | 待接入 | 多灾种、多模态灾损泛化 |
| LEVIR-CD/WHU-CD | 待定 | 可做建筑变化中间任务或对照 |

xBD 当前 by-damage 数据统计：

| split | 样本数 | minor | major | destroyed |
| --- | ---: | ---: | ---: | ---: |
| train | 2670 | 920 | 853 | 897 |
| hold | 928 | 277 | 320 | 331 |
| tier3 | 2935 | 875 | 926 | 1134 |
| total | 6533 | 2072 | 2099 | 2362 |

## 4. 已完成工作

### 4.1 xBD rank8 LoRA baseline

早期实验使用 xBD by-damage 全图数据，空文本，LoRA rank8。

| 项目 | 内容 |
| --- | --- |
| 数据 | xBD by-damage full-image metadata |
| condition | pre-disaster |
| target | post-disaster |
| mask | 单一 damage level mask |
| prompt | 空文本 |
| LoRA rank | 8 |
| steps | 10000 |
| 耗时 | 约 11h43m |

结论：

- 训练链路可以跑通。
- 但全图中建筑 mask 太小，训练信号弱。
- 小规模评价中没有稳定优于直接使用灾前图的 baseline。
- 该实验只保留为历史 baseline，不作为主实验路线。

### 4.2 SpaceNet2 第一阶段 full UNet

SpaceNet2 已转换成 building inpainting 格式：

```text
data_store/full/building_inpaint_spacenet2
```

样本量：

| 项目 | 数量 |
| --- | ---: |
| 有效样本 | 8518 |
| train | 8104 |
| val | 414 |

训练设置：

| 项目 | 设置 |
| --- | --- |
| base model | `weights/base/stable-diffusion-inpainting` |
| 训练模式 | full UNet |
| resolution | 512 |
| batch size | 1 |
| grad accumulation | 4 |
| learning rate | `1e-5` |
| prompt | `satellite image of buildings` |
| steps | 0-9000 |

已经完成 base + checkpoint-1000 到 checkpoint-9000 共 10 个点的 val414 评价。主结果：

| checkpoint | mask PSNR | mask SSIM | mask LPIPS | crop LPIPS | crop FID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 20.3194 | 0.8653 | 0.0812 | 0.1369 | 61.5986 | 0.0113 |
| 3000 | 21.2793 | 0.8819 | 0.0693 | 0.1124 | 50.5290 | 0.0060 |
| 6000 | 22.2451 | 0.8895 | 0.0634 | 0.1036 | 47.1818 | 0.0069 |
| 7000 | 22.3315 | 0.8926 | 0.0640 | 0.1030 | 46.6568 | 0.0056 |
| 9000 | 21.9267 | 0.8884 | 0.0652 | 0.1062 | 47.7132 | 0.0050 |

结论：

- SpaceNet2 第一阶段训练明显优于 base inpainting。
- 7000step 在多数 mask/crop 指标上最好。
- 9000step 并没有整体优于 6000/7000，说明继续只在 SpaceNet2 上硬跑收益有限。
- 下一步应扩数据，而不是只把 SpaceNet2 跑到更长步数。

### 4.3 xBD 空文本 full UNet 微调

使用 SpaceNet2-7000 初始化，在 xBD by-damage 数据上做 full UNet 微调。

| 项目 | 设置 |
| --- | --- |
| 初始化 | SpaceNet2 `checkpoint-7000` |
| 数据 | xBD by-damage train |
| condition | pre-disaster |
| target | post-disaster |
| mask | minor/major/destroyed 独立 mask |
| prompt | 空文本 |
| learning rate | `5e-6` |
| effective batch | 4 |
| steps | 10000 |

hold300 十点评估：

| checkpoint | mask PSNR | mask SSIM | mask L1 | crop LPIPS | crop FID | crop CMMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 14.5850 | 0.8860 | 0.1615 | 0.4065 | 114.6650 | 0.009827 |
| 5000 | 15.0872 | 0.8889 | 0.1516 | 0.4050 | 115.0383 | 0.009568 |
| 8000 | 15.3150 | 0.8899 | 0.1471 | 0.4047 | 114.6525 | 0.009534 |
| 10000 | 15.1575 | 0.8895 | 0.1497 | 0.4046 | 114.7189 | 0.009458 |

结论：

- 训练没有发散，权重确实更新。
- 8000step 是当前像素指标主候选。
- FID/CMMD 改进很弱，说明分布级生成质量没有明显改善。
- 空文本、样本少、mask 小共同导致训练信号不足。
- 不建议继续只在当前 xBD 空文本设置上盲目加步数。

### 4.4 评价框架 v2

当前评价框架已经支持：

| 能力 | 作用 |
| --- | --- |
| mask 指标 | 只看模型真正生成的区域 |
| mask-centered crop | 固定 256 crop，避免全图背景稀释 |
| pre baseline | 比较模型是否优于直接使用灾前图 |
| damage level 分组 | 检查 minor/major/destroyed 是否差异明显 |
| mask 面积分桶 | 分析小 mask 是否导致指标失真 |
| CMMD | 当前用 `openai/clip-vit-base-patch32` 跑通 |

评价框架仍需继续微调。特别是 FID/CMMD 不宜只看全图，后续应重点看 crop 或 mask-centered crop。

## 5. 待做工作

### 5.1 P0：完成第一阶段数据扩充

目标是把第一阶段从单一 SpaceNet2 扩展为多源建筑 mask 数据。

任务：

1. 恢复 WHU、INRIA、Zanzibar 下载。
2. 检查每个数据集的图像、mask、标注格式。
3. 转换成统一 metadata。
4. 可视化每个数据集的原图、mask、masked image。
5. 统计样本数、mask 面积、分辨率、来源分布。

当前已完成 preview 框架：

| 项目 | 路径 |
| --- | --- |
| 多源转换脚本 | `scripts/build_stage1_multisource_metadata.py` |
| Preview config | `configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml` |
| Preview metadata | `data_store/full/stage1_multisource_preview/metadata.jsonl` |
| Metadata 可视化 | `results/dataset_visualization/stage1_multisource_preview/contact_sheet.png` |
| Raw 下载可视化 | `results/dataset_visualization/stage1_raw_partial/` |

截至当前下载进度，WHU 已有可用 image/mask 配对并成功转换 64 条 preview 样本；INRIA 当前只有 test images，train masks 尚未下载到；Zanzibar 已可做低分辨率 overview 检查，但正式训练 patch 需要 rasterio/GDAL 做 geospatial window extraction。

判断标准：

- 每个数据集都能被同一训练脚本读取。
- 每个数据集都有独立 val split。
- 随机可视化能确认 mask 和建筑对齐。
- metadata 中保留 dataset 字段，便于分源评估。

### 5.2 P0：第一阶段大数据 full UNet 训练

第一阶段训练步数应按样本量和 epoch 计算，不应机械指定。

当前 effective batch size 为 4：

```text
steps = train_samples * epochs / 4
```

示例：

| 训练样本数 | 5 epoch | 10 epoch | 20 epoch |
| ---: | ---: | ---: | ---: |
| 10000 | 12500 steps | 25000 steps | 50000 steps |
| 30000 | 37500 steps | 75000 steps | 150000 steps |
| 80000 | 100000 steps | 200000 steps | 400000 steps |

因此，10 万步只有在扩展到约 8 万训练样本时才约等于 5 epoch。若仍只有 SpaceNet2 的 8104 个 train 样本，10 万步约等于 49 epoch，未必是合理投入。

训练产物：

- checkpoint 每 5000 或 10000 steps 保存。
- 固定 val 集合生成可视化。
- train loss 曲线。
- val mask/crop 指标曲线。
- 每个来源单独统计指标。

### 5.3 P1：灾损数据扩充

xBD 当前训练样本不足，且同一图像按 damage level 拆分后 mask 面积仍偏小。后续需要接入：

| 数据集 | 目的 |
| --- | --- |
| EBD | 扩大 xBD 风格灾损数据量 |
| BRIGHT | 增加多灾种、多区域、多模态泛化 |
| xBD tier3/hold 合理使用 | 保证验证与训练不泄漏 |

灾损微调的数据格式仍应保持：

```text
condition_image = pre-disaster
target_image = post-disaster
mask = damaged building mask
damage_id = finite class id
```

### 5.4 P1：有限条件控制

当前空文本 baseline 不能表达损毁等级。后续应设计结构化条件：

| 编号 | 含义 |
| ---: | --- |
| 0 | unknown / no text baseline |
| 1 | minor damage |
| 2 | major damage |
| 3 | destroyed |

实现路线可以有两种：

| 路线 | 优点 | 风险 |
| --- | --- | --- |
| 固定文本模板 | 改动小，可快速消融 | 仍依赖 text encoder，不够结构化 |
| category embedding / id condition | 更符合任务背景 | 需要改模型输入或条件注入方式 |

建议先用最小改动做模板对照，再决定是否改模型结构。

### 5.5 P2：LoRA rank 与 full UNet 消融

LoRA rank 是否足够不能只看 rank8 历史实验，因为该实验同时存在数据量小、mask 小、全图训练信号弱等问题。应在同一数据、同一评价和同一初始化下比较：

| 设置 | 目的 |
| --- | --- |
| LoRA rank8 | 历史低容量 baseline |
| LoRA rank32 | 低成本主对照 |
| LoRA rank64 | 中等容量 |
| LoRA rank128 | 高容量 |
| full UNet | 上限 baseline |

消融必须固定：

- 训练数据。
- 验证样本。
- 初始化 checkpoint。
- 学习率策略。
- 评价脚本。
- 可视化样本。

### 5.6 P2：评价指标有效性

Inpainting 评价不能只看全图指标。当前应该按区域拆分：

| 区域 | 是否主看 | 说明 |
| --- | --- | --- |
| mask | 是 | 模型实际生成区域 |
| mask-centered crop | 是 | 兼顾建筑与上下文 |
| global | 否，仅辅助 | 背景过多，会稀释生成差异 |
| outside | 否，仅检查 | 当前 composite 后 mask 外通常不变 |

指标建议：

| 指标 | 用途 | 注意 |
| --- | --- | --- |
| PSNR/SSIM/L1 | 像素级重建 | 对多解生成不完全公平，但能看是否贴近 target |
| LPIPS | 感知差异 | 可用于 mask/crop |
| FID/KID | 分布质量 | 应优先在 crop 上算 |
| CMMD | CLIP 分布距离 | 当前用通用 CLIP，后续可考虑遥感域 encoder |
| 可视化 panel | 必须保留 | 指标不能替代人工判断纹理和边界 |

## 6. 如何判断训练充分

不能只看 train loss，也不能要求 diffusion loss 完全平滑。合理判断应结合：

| 证据 | 判断方式 |
| --- | --- |
| train loss | 不发散，长期趋势稳定或缓慢下降 |
| val mask/crop 指标 | 多个 checkpoint 连续无提升 |
| pre/base 对照 | 模型必须优于直接使用 condition image 和 base inpainting |
| 可视化 | 建筑纹理、边界、阴影和上下文一致性有改善 |
| 分组指标 | minor/major/destroyed 或不同 mask 面积段不能只在某一组有效 |
| 下游验证 | 若生成数据用于损毁识别，应看下游模型是否受益 |

建议每个正式训练至少保留：

- 10 个 checkpoint 指标点。
- 每个 checkpoint 固定样本可视化。
- 每个阶段的 loss 曲线。
- 每个数据来源或 damage level 的分组指标。

## 7. 当前最合理的下一步

当前最应该推进的不是继续 xBD 空文本硬跑，也不是先设计复杂 prompt，而是：

1. 完成 WHU、INRIA、Zanzibar 下载。
2. 统一转换第一阶段建筑 mask 数据。
3. 构建多源 `stage1_building_mix`。
4. 按样本量设计 5/10/20 epoch full UNet 训练。
5. 用固定 val 和 v2 评价框架判断第一阶段是否真正学到遥感建筑纹理。
6. 再回到 xBD/EBD/BRIGHT 做灾损微调和条件控制。

这条路线对应论文中的贡献点可以表述为：

- 多源遥感建筑 mask 数据统一到 inpainting 预训练框架。
- 两阶段遥感建筑损毁 inpainting：先学建筑域，再学灾损域。
- 面向 inpainting 的 mask/crop/global 分层评价体系。
- 从空文本 baseline 过渡到有限损毁等级条件控制。
