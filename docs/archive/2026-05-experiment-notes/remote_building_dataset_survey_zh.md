# 遥感建筑物数据集调研与接入计划

更新日期：2026-05-17

本文档服务于“遥感建筑损毁 inpainting 生成模型”的数据扩充工作。目标是把公开遥感建筑数据集按用途拆分为两类：

1. 第一阶段：建筑物遥感域预训练。需要单时相遥感图像 + 建筑 footprint/mask，用于 building inpainting，使模型学习屋顶纹理、建筑边界、街区结构。
2. 第二阶段：灾损/变化修复微调。需要双时相图像 + 变化或损毁 mask，用于学习从灾前/变化前到灾后/变化后的局部生成。

## 1. 论文中常见数据集

| 数据集 | 任务类型 | 数据形态 | 对本项目的用途 | 优先级 |
| --- | --- | --- | --- | --- |
| SpaceNet2 Buildings | 建筑 footprint/分割 | 单时相 RGB + building polygon | 已接入第一阶段 building inpainting | 已接入 |
| WHU Building / WHU-CD | 建筑分割、建筑变化检测 | 单时相建筑 mask；WHU-CD 为双时相变化 | 第一阶段建筑纹理；也可作为 building CD 对照 | 高 |
| Inria Aerial Image Labeling | 建筑语义分割 | 大幅面航拍 RGB + building mask | 第一阶段扩充建筑纹理和城市多样性 | 高 |
| Massachusetts Buildings | 建筑语义分割 | 航拍 RGB + building mask | 第一阶段扩充建筑 footprint | 中 |
| AIRS | 屋顶/建筑分割 | VHR 航拍 + roof/building mask | 第一阶段，特别适合屋顶纹理 | 中 |
| LEVIR-CD / LEVIR-CD+ | 建筑变化检测 | 1024 双时相 RGB + binary change mask | 第二阶段变化修复；也可构造新增/消失建筑 inpainting | 高 |
| WHU-CD | 建筑变化检测 | 超大幅面双时相航拍 + change mask | 第二阶段变化修复；第一阶段也可切 patch | 高 |
| S2Looking | 建筑变化检测 | 5000 双时相侧视卫星图 + change instances | 扩充变化检测场景，增强角度/光照/农村场景 | 中 |
| SYSU-CD / CDD / DSIFN-CD / SECOND | 通用/语义变化检测 | 双时相图 + change/semantic mask | 可作为变化生成扩展，但不一定都是建筑专用 | 中 |
| xBD | 建筑灾损评估 | pre/post disaster + building localization + damage level | 第二阶段核心灾损修复数据 | 已接入 |
| EBD | 扩展建筑灾损评估 | 512 pre/post + localization mask + damage mask | 第二阶段扩充灾损数据量 | 高 |
| BRIGHT | 多模态建筑灾损评估 | optical/SAR，多灾种，building instances | 第二阶段灾损泛化；SAR 支路暂可先只用 optical | 高 |
| QuickQuakeBuildings | 震后 SAR/optical 损毁建筑 | post-event SAR/optical + building footprints | 灾损检测补充，适合做灾后/异常建筑样本 | 中 |

## 2. 与本项目要求的贴合程度

### 2.1 第一阶段：建筑纹理和 mask 学习

第一阶段不需要灾前/灾后，只需要“遥感图像 + 建筑 mask”。因此最贴合的是：

| 数据集 | 为什么适合 |
| --- | --- |
| SpaceNet2 | 已接入，RGB-PanSharpen + building footprint，格式清楚 |
| WHU Building | 高分辨率建筑提取数据，适合切 patch 学建筑边界 |
| Inria | 360 张 5000x5000 大图，0.3m，城市差异大，适合扩训练量 |
| Massachusetts Buildings | 经典建筑 footprint 数据，可补充美式住宅/城市形态 |
| AIRS | 屋顶分割数据，能加强屋顶纹理和建筑外形 |

第一阶段不应优先用 xBD/EBD/BRIGHT，因为它们的价值在灾损变化，而不是大规模、稳定、干净的普通建筑纹理。

### 2.2 第二阶段：变化/灾损修复

第二阶段需要 pre/post 或 T1/T2，以及变化/损毁 mask。最贴合的是：

| 数据集 | 为什么适合 |
| --- | --- |
| xBD | 已经有灾前/灾后、建筑定位、四级损毁，是当前主数据 |
| EBD | 扩展 xBD 风格，超过 18000 对 512 图像和 175000 建筑连通组件 |
| BRIGHT | 全球多灾种、光学+SAR、多模态建筑损毁，适合提高泛化 |
| LEVIR-CD | 建筑变化检测标准数据，适合学习新增/消失建筑变化，但不是灾损等级 |
| WHU-CD | 建筑变化检测，分辨率高，可用于建筑变化修复 |
| S2Looking | 侧视角、全球农村场景，能补充 LEVIR/WHU 的场景偏差 |

LEVIR-CD 和 WHU-CD 没有 `minor/major/destroyed` 损毁等级，但它们有建筑变化 mask。可以作为“建筑变化生成/修复”中间任务，补充 xBD/EBD 之前的变化建模能力。

## 3. 扩散生成和变化检测论文给出的启发

| 论文/方法 | 使用或涉及的数据 | 对本项目的启发 |
| --- | --- | --- |
| B3-CDG | 用 WHU、Zanzibar、INRIA、xBD 四个建筑分割/建筑 mask 数据源生成建筑变化伪样本，并在 LEVIR、WHUCD 上验证 | 可把“建筑 mask 数据集收集 + 生成式变化构造”作为贡献点；文中还强调 LoRA、mask dilation、文本和 mask prompt |
| ChangeAnywhere | 使用单时相语义数据，通过语义潜扩散生成 100K 变化检测样本 | 支持“用更容易获得的单时相语义/建筑 mask 数据生成双时相变化样本”的路线 |
| DDPM-CD | 在 LEVIR-CD、WHU-CD、DSIFN-CD、CDD 上验证 DDPM 特征用于变化检测 | 说明扩散模型在变化检测中不仅能生成，也能提供遥感变化特征 |
| Building CD 常规论文 | 常用 LEVIR-CD、WHU-CD、SYSU-CD、SECOND、CDD、S2Looking | 这些是变化检测论文认可的 benchmark，可作为论文中数据选择依据 |
| xBD / BRIGHT / EBD 工作 | 聚焦建筑灾损评估，提供灾后损毁等级或多模态灾损数据 | 与最终灾损修复任务最贴合，适合作为第二阶段正式微调和验证 |

### 3.1 B3-CDG 与本项目的关系

B3-CDG 是当前最接近本项目“生成式遥感建筑变化数据”的工作之一。它的核心问题是：真实双时相建筑变化检测数据难以大规模获取和标注，因此用 latent diffusion 生成二时相建筑变化伪样本。

B3-CDG 正文第 4.1.1 节列出的单时相建筑数据是四个数据源：WHU、Zanzibar、INRIA、xBD。本文没有使用 AIRS；此前把 AIRS 写入 B3-CDG 是错误解读，已修正。

它的数据构造方式是：

1. 从 WHU、Zanzibar、INRIA、xBD 中各随机选取 2500 张 512x512 图像，共 10000 张。
2. 从这 10000 张中按比例抽取 4000 张用于训练 B3-CDG。
3. 剩余 6000 张用于 BSMS 推理生成。
4. 训练阶段输入是单时相遥感图像和对应建筑 mask。
5. 通过文本条件和 mask prompt 控制生成类别与位置，通过 LoRA 适配 diffusion denoising UNet。
6. 最终生成 B3-CDG-48K，用于提升建筑二值变化检测模型在少样本真实数据下的性能。

与本项目的对应关系：

| 维度 | B3-CDG | 本项目 |
| --- | --- | --- |
| 生成目标 | 二时相建筑二值变化检测伪样本 | 建筑损毁/变化 inpainting 修复样本 |
| 数据来源 | WHU、Zanzibar、INRIA、xBD 四个单时相建筑 mask 数据源 | 第一阶段可用 WHU、INRIA、SpaceNet、AIRS、Massachusetts 等建筑 mask 数据；第二阶段用 xBD/EBD/BRIGHT |
| 条件控制 | 文本指令 + mask prompt | 当前空文本 + mask；后续可加入 damage prompt / 类别控制 |
| mask 处理 | 强调 mask dilation，改善边界和阴影一致性 | 当前也需要探索 mask dilation/扩大建筑 mask，避免边界和小 mask 问题 |
| 训练方式 | LoRA 适配大规模预训练生成模型 | 当前第一阶段 full UNet，后续可对比 LoRA/full UNet |
| 下游任务 | 建筑二值变化检测 | 建筑灾损修复和下游灾损识别/变化检测 |
| 损毁等级 | 无，仅二值变化 | 有，xBD/EBD/BRIGHT 可扩展 minor/major/destroyed 或多灾种等级 |

本项目相对 B3-CDG 的差异和可写贡献：

1. 从“二值建筑变化”扩展到“多等级建筑损毁生成/修复”。
2. 从单纯生成变化检测伪样本，转为两阶段遥感 inpainting：先学建筑纹理，再学灾损变化。
3. 将建筑分割数据、建筑变化检测数据、建筑灾损评估数据统一成同一套 inpainting metadata。
4. 评估不只看变化检测性能，也看 mask/crop/global 的生成质量指标和灾损等级可控性。
5. 可借鉴 B3-CDG 的 mask dilation 和文本条件设计，但需要增加 damage-level condition。

对当前实验的直接启发：

- B3-CDG 的直接数据选择提示我们：xBD 的灾前图和建筑 mask 也可以被用作“单时相建筑 mask 数据”，不只用于灾损微调。
- Zanzibar 是一个值得补充的建筑分割数据源，尤其与灾害韧性/建筑 footprint 任务相关。
- AIRS 仍可作为本项目第一阶段扩充数据，但它不是 B3-CDG 论文使用的数据集。
- 第一阶段训练不应只做“补回原建筑”，还可以设计一个中间阶段：基于建筑 mask 做新增/拆除/变化伪样本生成。
- 需要补 mask dilation 对照，因为 B3-CDG 明确指出 dilation 对边界和阴影生成有帮助。
- 当前空文本 xBD baseline 可能不足，后续应加入文本条件，例如 `destroyed building`、`major damaged building`、`minor damaged building`。

### 3.2 B3-CDG 的数据微调/生成流程拆解

正文可确认的 B3-CDG 训练/生成流程如下。需要注意：截至当前检索，其 GitHub 仓库仍是占位，未公开完整代码和 LoRA rank 等实现细节。

B3-CDG 的核心不是直接用真实双时相变化数据监督训练扩散模型，而是：

```text
单时相建筑语义分割数据
-> 图像 + building mask
-> mask dilation
-> 文本 prompt + mask prompt
-> LoRA 适配的 latent diffusion / inpainting generator
-> 生成另一时相图像
-> 构造 before/after/change mask 伪样本
```

论文公开信息显示，B3-CDG：

- 选择了 WHU、Zanzibar、INRIA、xBD 四个 building semantic segmentation / building mask 数据源做 pseudo-sample generation。
- 每个数据源随机选取 2500 张图像，共 10000 张 512x512 图像。
- 其中 4000 张按比例抽样用于训练 B3-CDG，剩余 6000 张用于推理生成。
- 使用 large-scale pretrained generative model 的主体结构，不从零训练扩散模型。
- 通过 LoRA adapter 引导预训练 denoising network 学习遥感建筑分布。
- 使用 textual instructions 和 mask prompts 控制生成变化的类别与位置。
- 使用 dilation masks 迫使模型学习边界细节，改善建筑边界、阴影和遮挡一致性。
- 引入 diffusion guidance 和 data augmentation 提升生成真实性。
- 生成了 B3-CDG-48K，共 48K 对建筑二值变化检测伪样本。
- 在 LEVIR 和 WHUCD 上用于提升变化检测模型，尤其在真实数据极少时提升明显。

数据发布状态：

- ScienceDirect 页面明确把 `B3-CDG-48K` 作为论文贡献之一，即生成了一个高质量、多样化的遥感建筑二值变化检测合成数据集。
- 论文页面同时说明 source code and datasets will be available at `https://github.com/ABCnutter/B3-CDG`。
- 截至 2026-05-17，官方 GitHub 仓库仍未发布 release；README 写的是 source code、datasets 和 app “will be made available shortly”。因此当前只能确认论文提出/构建了 48K 数据集，不能确认已经可直接下载。

四个训练/推理数据源的正文描述：

| 数据源 | B3-CDG 正文描述 | 本项目启发 |
| --- | --- | --- |
| WHU | 8189 对 512x512 图像，0.3m，187000 buildings，building/non-building 二值标注 | 可直接作为第一阶段 building inpainting 数据 |
| Zanzibar | 2691 对 512x512 图像，0.07m，RGB+A 四通道，building/non-building 标注 | 可补充非洲城市和灾害韧性场景 |
| INRIA | 原图 5000x5000，0.3m，裁剪得到 18000 对 512x512 图像 | 可作为第一阶段大规模城市建筑数据 |
| xBD | 选取训练集中灾前图和对应建筑 mask，裁剪到 512x512，共 6970 对 | xBD 可同时用于第一阶段建筑 mask 预训练和第二阶段灾损微调 |

B3-CDG 的训练设置：

| 项目 | 设置 |
| --- | --- |
| 训练硬件 | Dell 7920 tower workstation，2 张 RTX A5000 |
| 优化器 | AdamW |
| LoRA 学习率 | `6e-5` |
| 训练 epoch | 200 |
| diffusion timestep | 每个 batch 随机从 0 到 1000 采样 |
| mask dilation factor | `λ = 10` |
| 训练损失 | MSE，预测噪声 vs 实际噪声 |
| sampling / BSMS batch size | 8 |
| diffusion guidance strength | `7.5` |
| augmentation probability | 90%，从 7 种像素级增强方法中等概率选一种 |

本项目若复现 B3-CDG 思路，建议不要照搬为“第一阶段补回原建筑”一种任务，而是拆成两步：

1. Building inpainting pretrain：

```text
image == target
mask = roof/building mask
prompt = "satellite image of buildings"
目标：学习遥感建筑纹理和屋顶结构
```

2. Building change pseudo-generation：

```text
condition = 原图
mask = dilated building mask
prompt = "new building" / "removed building" / "changed building"
target = 扩散生成的另一时相图
change_mask = building mask 或 mask difference
目标：构造类似 B3-CDG 的二时相建筑变化样本
```

与本项目最终灾损方向的差别：

```text
B3-CDG: new/remove/change，二值变化
本项目: minor/major/destroyed，多等级损毁
```

因此，B3-CDG 可以作为“中间阶段”的强相关 baseline 和方法动机；而 xBD/EBD/BRIGHT 才是把二值变化扩展到多等级灾损的关键数据。

### 3.3 B3-CDG 的训练层次

阅读 B3-CDG 时要区分两类训练：

| 层次 | 训练对象 | 输入数据 | 目标 |
| --- | --- | --- | --- |
| 生成器适配 | 预训练 latent diffusion / Stable Diffusion 风格生成器的 LoRA adapter | WHU、Zanzibar、INRIA、xBD 四个单时相建筑 mask 数据源 | 让预训练 denoising network 适配遥感建筑分布，能按文本和 mask prompt 生成建筑变化 |
| 下游变化检测预训练 | SFFNet、SNUNet、ChangeFormer 等 CD 模型 | B3-CDG 生成的 48K before/after/change mask 伪样本 | 提升真实 LEVIR、WHUCD 上的建筑二值变化检测表现 |

因此，B3-CDG 的“训练”不是直接用真实双时相变化数据监督扩散模型，而是：

```text
单时相建筑 mask 数据
-> LoRA 适配生成器
-> 生成 B3-CDG-48K 伪双时相变化数据
-> 用伪数据预训练变化检测模型
-> 再在真实 LEVIR / WHUCD 上验证或微调
```

从公开页面可确认的生成器训练/适配要点：

1. 主体是 large-scale pretrained generative model，不是从零训练。
2. 用 external adapter，即 LoRA adapter，引导 denoising network 学遥感建筑分布。
3. 用 textual instructions 控制生成变化类别。
4. 用 mask prompts 控制变化发生位置。
5. 对 mask prompt 做 dilation，迫使模型学习建筑边界、阴影、遮挡等边缘上下文。
6. 使用 diffusion guidance，引入 unconditional diffusion 提高生成质量。
7. 使用 data augmentation，使生成数据更贴近不同时相遥感图像的差异。

从公开页面可确认的下游训练结果：

| 项目 | 结果 |
| --- | --- |
| 生成数据集 | B3-CDG-48K，48K 对 building binary CD 伪样本 |
| 生成质量 | FID 26.40，IS 4.60，优于 Inpaint、IAug 等 baseline |
| SFFNet 应用 | 在 LEVIR 和 WHUCD 上分别提升 IOU 6.34% 和 7.10% |
| 少样本应用 | 真实数据仅 5% 时，LEVIR 和 WHUCD 提升 33.68% 和 32.40% |
| 泛化 | 对 SNUNet、ChangeFormer 等 CD 模型也有提升 |

对本项目的训练启发：

```text
B3-CDG:
building mask datasets -> LoRA generator -> binary building change pseudo pairs -> CD model pretraining

本项目可扩展为:
building mask datasets -> remote building inpainting pretrain
building change datasets / pseudo pairs -> binary change inpainting intermediate training
xBD/EBD/BRIGHT -> multi-level damage inpainting fine-tuning
```

如果要更接近 B3-CDG，需要补的实验：

1. LoRA vs full UNet：B3-CDG 使用 LoRA adapter，本项目当前第一阶段是 full UNet。
2. mask dilation：设置 dilation=0/8/16/32 px，对比边界、阴影和 mask/crop 指标。
3. 文本条件：从空文本改为 `new building`、`removed building`、`changed building` 或 `destroyed building` 等。
4. 生成数据的下游验证：不仅评价 FID/CMMD，还要训练一个变化检测/损毁识别模型，看合成数据是否提升下游指标。

## 4. 数据接入路线

### 4.1 第一阶段 building inpainting 数据池

计划把不同建筑分割数据集统一成：

```json
{
  "condition_image": "image.png",
  "target_image": "image.png",
  "mask": "building_mask.png",
  "prompt": "satellite image of buildings",
  "dataset": "spacenet2|whu|inria|massachusetts|airs",
  "split": "train|val",
  "image_id": "...",
  "mask_pixels": 12345
}
```

优先顺序：

1. WHU Building / WHU-CD 中可用于建筑 mask 的部分。
2. Inria Aerial Image Labeling。
3. Massachusetts Buildings。
4. AIRS。
5. 再考虑更多 SpaceNet 版本或 Open Buildings/微软 footprints 配准影像。

### 4.2 第二阶段变化/灾损 inpainting 数据池

统一成：

```json
{
  "condition_image": "pre_or_t1.png",
  "target_image": "post_or_t2.png",
  "mask": "change_or_damage_mask.png",
  "prompt": "",
  "dataset": "xbd|ebd|bright|levir_cd|whu_cd|s2looking",
  "task_type": "damage_repair|building_change",
  "damage_level": "minor|major|destroyed|null",
  "split": "train|hold|test"
}
```

注意：

- xBD/EBD/BRIGHT 是灾损修复主线。
- LEVIR-CD/WHU-CD/S2Looking 是建筑变化修复支线，不能直接等价为灾损等级。
- 通用变化检测数据集若包含非建筑变化，需要过滤或只作为辅助任务。

## 5. 当前结论

收集数据集可以作为一个明确工作量和贡献点，但需要写清楚不是“堆数据”，而是：

1. 构建统一的遥感建筑 inpainting metadata contract。
2. 将建筑分割、建筑变化检测、建筑灾损评估三类数据统一到两阶段训练框架。
3. 第一阶段扩大建筑纹理/footprint 学习规模。
4. 第二阶段扩大灾损与建筑变化修复样本。
5. 通过固定评价协议证明数据扩充对生成质量和下游灾损修复有收益。

## 6. 第一阶段候选数据量估算

本节统计的是第一阶段 building inpainting 可能使用的数据量。估算口径：

- 已接入数据使用本项目实际转换结果。
- 大图数据按 `512x512` 非重叠 patch 估算，即 `floor(H/512) * floor(W/512)`。
- 若官方只公开 train label，则只把 train label 计为保守可训练量；若下载源提供全量 label，再计入扩展上限。
- 后续实际构建时还要过滤空 mask、小 mask、重复 patch 和低质量标注，因此最终训练样本数会低于理论 patch 数。

| 数据集 | 原始规模 | 官方/常见 split | 512 patch 粗估 | 保守可训练样本 | 备注 |
| --- | ---: | --- | ---: | ---: | --- |
| SpaceNet2 Buildings | 本项目发现 10593 张 650x650 图，转换有效 8518 | 本项目 train/val = 8104/414 | 已是 chip，不再切 | 8104 | 已接入；当前第一阶段主数据 |
| WHU Building | 约 8188/8189 张 512x512 图 | 常见 split 有 5732/1228/1228 或 4736/1036/2416 两种版本 | 已是 chip | 4736-5732 | 建筑 mask 质量高，适合立即接入 |
| Inria Aerial | 360 张 5000x5000 图 | 常见为 180 train + 180 test | 每图 81 个 patch；全量 29160 | 14580 | 若只有 train label，保守按 180 张；若全量 label 可用，可到 29160 |
| Massachusetts Buildings | 151 张 1500x1500 图 | 137 train / 4 val / 10 test | 每图 4 个非重叠 patch；全量 604 | 548 | 数据量小，但可补 Boston 建筑风格；若 stride 256 可到约 2192 train patch |
| AIRS | 约 1046 张 10000x10000 图 | roof/building mask | 每图 361 个 patch；全量约 377606 | 待确认 split | 数据量最大，接入后会成为第一阶段主规模来源，需要严格过滤空 mask/低 mask patch |
| WHU-Mix | train/val 43727，test 8402 | 多城市、多域建筑提取 | 已是 patch 级数据 | 43727 | 更适合做大规模泛化预训练，但需确认下载可用性和许可 |

按保守口径，仅把当前已接入 SpaceNet2、WHU、Inria train label、Massachusetts train 计入：

```text
SpaceNet2 8104
+ WHU 约 4736-5732
+ Inria 约 14580
+ Massachusetts 约 548
= 约 27968-28964 个 512 训练样本
```

若再接入 AIRS，并假设过滤后只保留 30%-50% 的有效 building patch：

```text
AIRS 377606 * 30%-50% ≈ 113282-188803 个有效 patch
总量可能达到约 14万-22万训练样本
```

训练步数换算，按当前有效 batch size = `batch 1 * grad_accum 4 = 4`：

| 训练样本数 | 5 epoch | 10 epoch | 20 epoch |
| ---: | ---: | ---: | ---: |
| 约 8k | 约 10k steps | 约 20k steps | 约 40k steps |
| 约 28k | 约 35k steps | 约 70k steps | 约 140k steps |
| 约 100k | 约 125k steps | 约 250k steps | 约 500k steps |
| 约 150k | 约 187.5k steps | 约 375k steps | 约 750k steps |

因此，如果目标是“每张图至少学习 5 遍”，则：

- 当前 SpaceNet2 单独训练到 10000 steps 已经接近 5 epoch。
- 接入 WHU + Inria + Massachusetts 后，5 epoch 约为 35000 steps。
- 接入 AIRS 后，100000 steps 反而可能只是不足 5 epoch，具体取决于过滤后剩余 patch 数。

当前建议：

1. 先接 WHU + Inria，形成约 2.8 万训练样本的第一阶段 pool。
2. 再接 AIRS，形成 10 万级以上训练样本。
3. 训练计划按样本量换算为 5/10/20 epoch，而不是固定说 100000 steps。
4. 每个数据集必须输出 `summary.json`，统计原始图数、patch 数、有效 mask patch 数、mask 面积分布和来源占比。
