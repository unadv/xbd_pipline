# 论文大纲 + 图表清单（收缩版主线，2026-07-29）

## 一句话定位
单卡编辑扩散（FLUX.2 + LoRA）合成多级建筑损毁数据，在 few-shot BDA 下达到 8×H100 NeDS 同等**增量**、算力约 1/30；并给出增益的**适用边界**——价值集中于数据稀缺区间，随真实数据增多收敛到零（跨 split 稳健）。

## 主线措辞（钉死）
> 合成增益随真实数据单调衰减，至约 10% 数据量时收敛到零（跨 split 稳健），**表明合成的价值集中于数据稀缺区间** —— 与 NeDS "稀缺时最有用" 同向，正向表述，不留"充足时怎么办"的尾巴。

---

## 章节结构

### 1. Introduction
- BDA + 灾害响应对标注的即时需求 → 数据稀缺是核心痛点
- 合成数据路线；NeDS(RSE'25) 效果好但 8×H100/400ep 是算力壁垒 + 权重 CC-BY-NC 仅研究
- **本文问题**：单卡编辑扩散能否交付可比的 few-shot 增量？它的**边界**在哪？
- 贡献：(1) 单卡合成 few-shot 增量≈NeDS@1/30算力；(2) 增益随数据量衰减曲线，揭示价值集中于稀缺区；(3) 消融——视觉粗信号注入 > 正交语义注入；(4) 方法论——低信号区单点/单split的误导性与自查协议

### 2. Related Work
BDA(ChangeOS)、扩散编辑、遥感合成数据、NeDS 及其视觉条件通路

### 3. Method
- FLUX.2-klein-4B 编辑扩散 + LoRA（单卡）
- **融合版彩色叠加条件**（视觉粗信号通路，0.55·pre+0.45·mcol，cfg4）
- **无泄漏损毁采样协议**：仅用灾前建筑轮廓采样各栋损毁等级，不用真实损毁标签；synth 源池与 hold/test 零重叠
- 方法图：条件构造 + 无泄漏协议示意

### 4. Experimental Setup
- 数据 xView2；下游 ChangeOS(R50, ImageNet init, object 推理, F1=0.3loc+0.7dam)
- **匹配口径协议**：固定 30k 迭代（非固定 epoch，附理由）、bs8、512crop、3 seed
- few-shot 比例 1/5/10%（89/457/917）；synth 1:1 混训
- **稳健性协议**：3 训练 seed（训练随机性）+ 3 data split（抽样随机性，few-shot 主导方差）

### 5. Results
- **5.1 主表**：1% few-shot 四来源对比（Table 1）→ FLUX≈NeDS@1/30算力
- **5.2 增益 vs 数据稀缺**（Fig 2）→ 增益集中稀缺区、收敛到零
- **5.3 稳健性与自查**（Table 2 / Fig 3）→ split 稳健性推翻朴素"转负"，方法论亮点
- **5.4 消融**（Fig 4）→ mask 正交语义注入 vs 融合视觉粗信号，后者胜

### 6. Discussion
- 价值集中稀缺区（同向 NeDS 论点）
- **稳定器观察**（suggestive, n=3，confound 未拆干净 → 明确标注为 observation 非 claim）
- 局限：R50 非 ViT-B、分布内 holdout、单 backbone → 故落"增量"非"绝对精度"
- 方法论教训：低信号单点/单 split 会骗人（minor 0.063 / CFG6 / 存在性 config / 10%转负 均被证伪）

### 7. Conclusion

---

## 图表清单（claim → 证据 → 够不够格）

| # | 图/表 | 支撑 claim | 证据强度 | 状态 |
|---|---|---|---|---|
| **T1** | 1% few-shot 主表（real/SD/NeDS/FLUX × overall + 算力列） | FLUX≈NeDS@1/30 | 各 3-seed，匹配口径；**限 1% + R50→框"增量"** | ✅ 数据齐；real 锚用匹配口径 0.284（非旧 0.271） |
| **F2** | 增益 vs 数据量双臂曲线（1/5/10%） | 增益集中稀缺、10% 归零 | 4 比例×3seed + 10% 3split | ✅ 已重画 docs/assets/paper/fig2_gain_curve.png（10% 跨 split 散点straddle零） |
| **T2/F3** | Split 稳健性 @10%（A/B/C gain + std） | 朴素"转负"是单split产物；自查协议 | 3 split×2臂 | ✅ 数据齐（−0.057/+0.033/−0.001） |
| **F4** | mask vs 融合 消融（下游 F1 + 承重比 3.447） | 视觉粗信号 > 正交语义注入 | ✅ 够格：mask n=4gen-seed 0.282±0.007 < fused n=3 0.305±0.005 ≈ neds 0.314±0.006（gap~3SE）；土耳其 OOD 混训设定(milestones4000)，需注明 regime | ✅ 数据齐（B_multiseed_results.csv） |
| **T3** | 三杠杆排除（续训/r128/CFG） | 廉价杠杆补不上 gap | 各单点/小scan | 附录 |
| **M1** | 方法图：融合条件 + 无泄漏协议 | 方法可复现 | — | 待画 |

**附录**：三杠杆细节、泄漏检查（synth∩eval=0）、per-class 损毁 F1、超参、固定迭代非固定 epoch 的理由。

---

## 待办（写作阶段）
1. [ ] 重画 F2：10% 点用跨 split 散布（≈0±0.037）替代误导的 −0.057
2. [ ] 核对 F4 mask 下游消融的 seed 覆盖，确认够格进正文
3. [ ] 更新周报主结论为收缩版（1% 大增益 + 衰减归零 + split 自查亮点）
4. [ ] 起正文骨架（先 5.1/5.2/5.3 三个 Results 小节）
5. [ ]（可选，不阻塞）稳定器 confound——不建议跑，讨论章窄写为 observation
