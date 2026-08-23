# 实验记录:Z-Image 少样本 LoRA 微调用于建筑损毁生成(t2i 可行性验证)

日期:2026-07-03　·　单卡 RTX 3090

---

## 1. 实验背景

### 1.1 从哪来
前期用 **NeDS(SD2.1 底 + ControlNet)** 做少样本生成式适配,机制与 DataDream 重复、且被 NeDS 原文零样本 SOTA 压制,增量薄。转而验证:换一个**更新、更强、单卡友好**的生成器 **Z-Image**(阿里通义,6B S3-DiT),借鉴 NeDS 思路做损毁生成,是否有更大空间。

### 1.2 本次范围(先做最小可行性)
- 只做 **t2i(文本→灾后图)**:验证工具链能否单卡跑通 + LoRA 微调能否把生成分布拉近真实 xBD 灾后。
- **未做** pre→post + mask 条件(真·NeDS 借鉴)——因编辑模型 **Z-Image-Omni-Base 在 ModelScope 无(404)**,留作第 2 步(HF 拉 Omni-Base 或 ControlNet-Tile)。

---

## 2. 实验目的(研究问题)
- **RQ1**:Z-Image(6B)+ LoRA 能否在单张 24G 3090 上训练与推理?
- **RQ2**:在 xBD 灾后图上 LoRA 微调,能否让生成分布贴近真实 xBD(FID↓)?收敛与过拟合情况如何?

---

## 3. 实验设置

### 3.1 数据
| 字段 | 内容 |
| --- | --- |
| 训练集 | 3000 对 **xBD 灾后图**(排除 EBD 土耳其/巴基斯坦/Tonga,留作目标);仅取含损毁(等级 2–4)瓦片 |
| 训练模式 | t2i:target=post 图,无 condition 图 |
| prompt | `aerial satellite image after a natural disaster, damaged and destroyed buildings`(统一) |
| 留出评测集 | 150 张 xBD 真实灾后(不在训练集),用于 FID |
| 无泄漏 | 训练/评测均为 xBD;EBD 全部排除 |

### 3.2 模型与训练
| 字段 | 内容 |
| --- | --- |
| 生成器 | **Z-Image base**(`Tongyi-MAI/Z-Image`,6B S3-DiT)+ Turbo 的 text_encoder/vae |
| 微调 | **LoRA** rank=32,target `to_q,to_k,to_v,to_out.0,w1,w2,w3`,on `dit` |
| 分辨率 | **512**(`max_pixels 262144`,与 NeDS 一致) |
| 省显存(24G关键) | **fp8 量化冻结 DiT** + 梯度检查点(否则 6B 在 24G OOM) |
| 优化 | lr 1e-4,5 epochs,~**1.15 s/step**,每轮存 `epoch-{0..4}.safetensors` |
| 框架/环境 | DiffSynth-Studio v2.0.14,accelerate bf16;独立 `zimage` env(torch 2.12) |
| 训练脚本 | `examples/z_image/model_training/train.py`(DiffSynth) |

### 3.3 评估
- 对 **baseline(无 LoRA)+ epoch0–4** 各用 Z-Image base + LoRA 生成 **32 张**(30 步,cfg=4,512);
- **FID**(生成 vs 150 真实 xBD 灾后,dims=64)→ 收敛曲线;
- loss 取自 tensorboard;样例对比图(baseline / LoRA / real);
- 脚本:`scripts/zimage_gen.py`、`scripts/zimage_metrics_plot.py`。

---

## 4. 实验结果

### 4.1 指标收敛

| 档 | baseline | epoch0 | **epoch1** | epoch2 | epoch3 | epoch4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FID**(↓) | 22.07 | 5.36 | **3.66** | 6.86 | 6.70 | 13.12 |

![收敛曲线:loss + FID](assets/zimage/convergence.png)

*图1　左:训练 loss(扩散随机 timestep 采样,天生噪声大、平坦,**不反映收敛**);右:FID 随训练呈 **U 形**——1 轮触底(3.66),之后回升。*

### 4.2 可视化(生成质量对比)

![baseline vs LoRA vs real](assets/zimage/samples.png)

*图2　三行:**baseline(无LoRA)** 生成"夸张废墟"、其实不像真实 xBD;**epoch1(LoRA最优点,FID=3.7)** 生成绿色郊区/稀疏房屋、贴合 xBD 整体样貌;**real xBD post** 确为植被为主 + 零星建筑。注:t2i 学的是 xBD 整体分布(损毁稀疏),非可控损毁生成。*

### 4.3 关键发现
1. **工具链跑通**:Z-Image 6B + LoRA 在单卡 24G 可训可推(512+fp8),过夜 5 轮干净完成(0 报错);
2. **微调有效且快**:FID **22.1 → 3.66**(baseline→epoch1),**1 轮**即把生成分布拉到贴合真实 xBD;
3. **~1 轮后过拟合**:FID 回升(epoch2 6.9 → epoch4 13.1),3000 样本训 5 轮过量,**需早停**;
4. **loss 不可用作收敛判据**(扩散本质),**FID 才是信号**;
5. **"贴合 xBD 分布" = 多生成植被/稀疏建筑**(因 xBD 灾后瓦片损毁本就稀疏)——分布匹配 ≠ 损毁内容丰富。

---

## 5. 现状评估与下一步

### 5.1 现状
**t2i 可行性验证通过**:Z-Image 这条路技术上通、微调有效、单卡可行,且暴露"早停"这一实用点。**epoch1** 为最优 checkpoint。

### 5.2 还要做
1. **pre→post + mask 条件(真·NeDS 借鉴)**:从 HF 拉 Z-Image-Omni-Base(i2i 编辑)或走 ControlNet-Tile,基于 **epoch1** 继续;
2. **下游可用性**:合成数据训 ChangeOS,看是否真提升 BDA(分布匹配未必等于下游有用);
3. 多 seed / 早停策略 / 与 NeDS(SD2.1 底)同口径比生成质量。

### 5.3 诚实保留
- 本次是 **t2i**,**非**完整 NeDS 的 pre→post + mask 条件;
- **FID↓ ≠ 下游 BDA↑**(前期 NeDS 已证"保真≠效用"),下游可用性未验证;
- 单事件源(xBD)、单次、FID 为小样本(32 生成 vs 150 真实,dims=64),数值仅供相对比较。

### 5.4 踩坑记录(复现关键)
| 坑 | 现象 | 解决 |
| --- | --- | --- |
| 编辑模型缺失 | `Tongyi-MAI/Z-Image-Omni-Base` ModelScope 404 | 退回 t2i + base(Omni-Base 仅 HF 有) |
| 显存不足 | 6B 全量 bf16 在 24G OOM;`enable_model_cpu_offload` 触发 shape bug | **512px + fp8 量化 dit**,不用 offload |
| 反复重下模型 | DiffSynth 按 **CWD/models** 找缓存,换目录即重下 12G | 软链 `xbd_pipeline_v4/models/Tongyi-MAI → DiffSynth-Studio/models/Tongyi-MAI` |
| 训练启动即崩 | `--enable_tensorboard_log` 报 `No module named tensorboard` | `pip install tensorboard` |
