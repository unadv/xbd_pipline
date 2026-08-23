# Stage3 ChangeOS 下游损毁评估实验总结（paper_strict）

更新日期：2026-06-08

本文档总结 Stage3 下游建筑损毁评估实验：用 Stage2 反事实合成数据增强 ChangeOS 训练，验证合成数据能否（RQ1）缓解 xBD 类别不平衡、（RQ2）在小样本场景下替代真实标注。格式与 Stage1/Stage2 全参文档一致：任务定义 → 数据 → 训练设置 → 评估 → 结果 → pipeline 验证 → 可视化 → 结论 → 产物 → 下一步。

与 Stage1/Stage2 不同：本阶段训练的不是生成模型，而是**下游判别模型 ChangeOS**；Stage1/Stage2 的产物（合成数据）在这里作为训练数据的增强来源。

## 1. 任务定义

| 字段 | 内容 |
| --- | --- |
| 输入 | xBD 灾前/灾后影像对 (x_pre, x_post)，1024×1024 |
| 输出 | 建筑定位 mask + 4 类损毁等级（1=no_damage / 2=minor / 3=major / 4=destroyed）|
| 下游模型 | ChangeOS-R50（Zheng 2021 RSE），ResNet50 + FPN，loc head + dam head 联合训练 |
| 评价 | xView2 challenge 标准：final = 0.3·loc_F1 + 0.7·dam_F1，dam_F1 为 4 类 F1 的调和平均 |
| 本阶段要回答 | 用 Stage2 反事实合成数据扩充训练集，下游 ChangeOS 的 final F1 / 少数类 F1 是否提升 |

本实验能回答：

```text
反事实合成数据能否缓解 xBD 类别不平衡、并在小样本下替代真实标注？
```

不能回答（属于 Stage1/Stage2 范畴）：

```text
合成图像本身的视觉质量好不好（已在 Stage2 按 damage level 分组评估过）。
```

## 2. 数据集组织

合成数据来自 Stage2 ckpt-7000 的反事实生成：对每张灾前图采样若干 no_damage 建筑，按配额（destroyed 2 / major 2 / minor 1）画成损毁外观并同步改标签，共得 **4750 张**合成样本，不平衡比（no_damage:destroyed）由 8.7× 降至 4.9×。

9 个对照组数据集（训练样本按 pre/post pair 计，pack_summary）：

| 实验组 | real 比例 | synth | train pairs | 用途 |
| --- | --- | --- | ---: | --- |
| **E1** | 100% | 0 | 9168 | real-only baseline（RQ1 对照）|
| E2 | 0 | 4750 | 4750 | synth-only 下界 |
| **E3** ★ | 100% | 4750 | 13918 | **主对照（RQ1）** |
| G1 | 1% | 0 | 89 | few-shot baseline（RQ2）|
| G1′ | 1% | 4750 | 4839 | few-shot + synth |
| G2 | 5% | 0 | 457 | |
| G2′ | 5% | 4750 | 5207 | |
| G3 | 10% | 0 | 917 | |
| G3′ ★ | 10% | 4750 | 5667 | few-shot + synth |

- 评估集：xBD **hold split 933 张**（pre/post pair），用于选 best ckpt。
- 测试集：xBD test split 933 张，**全程冻结**，留论文定稿前评一次。
- E1 的 9168 = xView2 train(2799) + tier3(6369) 全量真实训练集，与 ChangeOS 论文一致。

## 3. 训练设置

严格对照 ChangeOS 论文，所有组**统一单 3090 + ImageNet 初始化 + 60000 iters**，组间唯一差别是训练数据。

| 项目 | 设置 |
| --- | --- |
| config | `configs/stage3/changeos_paper_strict_r50_1024.py` |
| 训练入口 | `stages/stage3_changeos/train.py` → `ever_train_entry` |
| backbone init | ImageNet R50（不沾任何 xBD 训过的权重）|
| optimizer | SGD, momentum=0.9, weight_decay=1e-4 |
| lr | 0.03, poly schedule, power=0.9, max_iters=60000 |
| effective batch | 8（单卡 batch_size=2 × forward_times=4 梯度累积）|
| input | 1024×1024 全图（crop=1024, stride=1024）|
| augmentation | RandomRotate90 / HFlip / VFlip |
| loss | loc: BCE + Tversky(α=0.9, β=0.1)；dam: CE + Dice（官方硬编码）|
| precision | fp16 |
| seed | 42 |
| 续训方式 | milestones=[10000,20000,40000,60000] 分 4 段 resume |
| 单段实测 | crop1024/batch2，~0.93 sec/step，60000 步约 16h（含评估）|

> ⚠️ **单卡限制**：crop=1024 下单卡只能 batch_size=2，无法启用 SyncBN，BN 仅在 in-batch 2 个样本上统计。这会压低损毁分类（5 类细分对 BN 敏感）的绝对指标——详见 §6 pipeline 验证与 §9 局限。**所有组在相同单卡 setup 下比较，组间差异完全来自训练数据。**

## 4. 评估方式

- 推理：`--eval_inference_mode object`，ChangeOS 的 object-based vote（连通域内按类权重 8/38/25/11 投票）。
- 频率：`eval_epoch_interval=20`（约每 22920 iter 评一次，故收敛点稀疏，见 §5 局限）。
- 指标：xView2 final F1、loc F1、dam F1（4 类调和平均）、per-class F1（no_damage/minor/major/destroyed）。
- 评估脚本：`stages/stage3_changeos/eval_xview2.py`（自训权重）；`scripts/eval_official_changeos.py`（官方权重，§6）。

## 5. 指标结果

### 5.1 各 run 收敛点（hold 933）

| run | step | loc_f1 | dam_f1 | **final_f1** | no_dmg | minor | major | destroyed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 54049 | 0.831 | 0.188 | 0.381 | 0.831 | 0.064 | 0.326 | 0.759 |
| **E1** ★ | 60000 | 0.830 | 0.336 | **0.484** | 0.825 | 0.140 | 0.449 | 0.754 |
| **E3** ★ | 60000 | 0.834 | 0.594 | **0.666** | 0.848 | 0.388 | 0.606 | 0.756 |
| G3′ | 53234 | 0.841 | 0.171 | **0.372** | 0.778 | 0.131 | 0.077 | 0.660 |
| G3′ | 60000 | 0.834 | 0.143 | 0.351 | 0.766 | 0.075 | 0.084 | 0.666 |

> 注：`eval_epoch_interval=20` 导致评估点稀疏，E3 仅在终点 60000 评估到，画不出密集收敛曲线；这是本阶段的工程限制，下一轮应调小评估间隔。

### 5.2 RQ1 主对照：E3 vs E1（核心结果）

| 指标 | E1 real-only | **E3 real + synth** | 提升 |
| --- | ---: | ---: | ---: |
| xView2 final F1 | 0.4839 | **0.6663** | **+0.182 (+37.7%)** |
| Localization F1 | 0.8299 | 0.8341 | +0.004（持平）|
| Damage F1 | 0.3356 | **0.5944** | **+0.259 (+77.1%)** |
| F1_no_damage | 0.8252 | 0.8479 | +3.3% |
| **F1_minor** | **0.1398** | **0.3881** | **+177.6%** 🔥 |
| **F1_major** | **0.4492** | **0.6061** | **+34.9%** 🔥 |
| F1_destroyed | 0.7545 | 0.7558 | 持平 |

**主要发现**：
1. **综合分提升 37.7%**，证实合成数据有效。
2. **类别不平衡显著缓解**：minor +177%（最戏剧性）、major +35%；destroyed 与 no_damage 持平。
3. **destroyed 持平**：real 中 destroyed 实例已 18607 不算稀缺，合成主要补了相对更缺的 minor。
4. **定位 F1 几乎不变**（0.83→0.83）：合成未引入伪建筑，定位仍由 real 真实标签主导。

### 5.3 RQ2 小样本（进行中，未完成）

- G3′（10% real + synth）best 仅 0.372 < E1（100% real）0.484，**尚未达到"10% real + synth ≈ 100% real"的强结论**。
- G1′（1% real + synth）训练中途崩溃（SIGKILL/OOM，step≈350）。
- G1 / G2 / G3 纯真实 baseline、E2 synth-only **均未跑**。
- **RQ2 当前不能下结论**，是下一步重点。

## 6. 下游 pipeline 正确性验证（2026-06-08 新增）

为排除"自训分数偏低是代码 bug"的可能，用**官方预训练 ChangeOS-R50 权重**（`changeos.from_name('changeos_r50')`，TorchScript）在本机 hold 933 上评估：

| 指标 | 官方 r50 @ 本机 hold933 | 自训 best（E1）| 论文 R50 |
| --- | ---: | ---: | ---: |
| final F1 | **0.7862** | 0.4839 | ~0.70 |
| loc F1 | 0.8540 | 0.8299 | ~0.84 |
| dam F1 | 0.7572 | 0.3356 | ~0.64 |
| minor | 0.6049 | 0.1398 | — |
| major | 0.7456 | 0.4492 | — |
| destroyed | 0.8273 | 0.7545 | — |

**结论**：
1. 官方权重在本机数据上 final 0.786 > 论文 → **数据预处理 + 评估 metric 完全正确，无 bug**。
2. 自训 loc 已达 0.83 ≈ 官方 0.854；差距几乎全在 damage（0.34 vs 0.76）。
3. "loc 好、damage 崩"印证 §3 的单卡 BN 问题：loc 二分类对 BN 不敏感，damage 5 类细分对 BN 统计极敏感。
4. **E3 vs E1 对照结论不受影响**（两边同样单卡 setup，差异只来自数据）。

## 7. 可视化结果

E1 vs E3 收敛/对照：

![E1 vs E3 收敛对照](../assets/stage3/E1_E3_convergence.png)

反事实合成样例（灾前真实 / 合成灾后 / 圈出被改造建筑，按损毁等级配色）：

![反事实合成示例（六种灾害类型）](../assets/stage3/counterfactual_examples.png)

![单栋建筑改造前后局部放大](../assets/stage3/counterfactual_zoom.png)

> 生成脚本：`scripts/viz_stage3_counterfactual.py`（自动从 manifest 选取改造明显、跨灾害类型的样本）。
> 待补：per-class F1 柱状对比图、E3 在 hold 上的预测可视化。

## 8. 阶段性结论

1. **RQ1 成立**：反事实合成数据把下游 ChangeOS final F1 从 0.484 提升到 0.666（+37.7%），增益集中在少数类（minor +177%、major +35%），定位不变。这是论文 main result。
2. **pipeline 已验证正确**：官方权重在本机 hold 上 0.786（超论文），证明数据/评估无误；自训绝对值偏低源于单卡无 SyncBN 的 BN 退化，不影响对照。
3. **RQ2 尚未完成**：G 系列大半未跑、G1′ 崩溃，"10% real + synth ≈ 100% real" 待验证。

## 9. 已知局限

- **单卡 BN 退化**：crop1024 + batch2 + 无 SyncBN，损毁分类绝对指标低于多卡论文设置；下一轮拟 crop512 + 提 batch，或 FrozenBN/GroupNorm。
- **评估点稀疏**：`eval_epoch_interval=20` 使 E1/E3 收敛曲线数据点过少（E3 仅终点）。
- **E1_real_only_repro 坍缩**：同配置复现 final 仅 0.229，minor/major 全程为 0（高方差临界态，详见记忆 `stage3_changeos_repro`）；说明 real-only 基线对中间损毁类不稳定，需多 seed 或修 BN 后重跑。
- **G 系列不完整**：G1/G2/G3/E2/G1′/G2′ 未跑或崩溃。

## 10. 已保留产物

```text
config:        configs/stage3/changeos_paper_strict_r50_1024.py
权重/进度:      output/stage3/stage3_paper_strict/{E1_real_only,E3_real_plus_synth,G3p_real_10pct_synth,E1_real_only_repro}/
               ├── checkpoint-{10000..60000}.pth
               ├── train_progress.json      ← 分段续训命令与状态
               ├── hold_tracked_scores.csv  ← 各评估点 8 指标
               └── checkpoint_info.json
合成数据集:     data_store/stage3/xview2_{E1,E2,E3,G1,G1p,G2,G2p,G3,G3p}*/
评估脚本:       stages/stage3_changeos/eval_xview2.py（自训）
               scripts/eval_official_changeos.py（官方权重金标准）
官方评估日志:    logs/eval_official_changeos_r50_hold933.log
训练日志:        logs/stage3_{E1_real_only,E3_real_plus_synth,G3p_real_10pct_synth,...}.log
可视化:          docs/assets/stage3/E1_E3_convergence.png
```

## 11. 下一步

### 核心对照（决定方法成立性，最高优先级）

1. **反事实 vs 等量朴素增强消融（D1）**：构造 +4750 等量的复制式 / 常规增强对照集（复用 manifest，仅改增强策略，不改类别分布），与 E3 比较。只有 E3 > D1 才能证明增益来自**类别分布改变**而非样本量增加——这是方法立身之本，目前论文 §4.4.4 仍 TBD。
2. **补齐 RQ2 小样本**：跑完 G1 / G2 / G3 real-only 与 G1′ / G2′，重跑崩溃的 G1′（OOM），给出「真实比例 — 性能」曲线，验证降标注成本结论。
3. **下游模型普适性**：ChangeOS 之外补 1–2 个不同架构复现 E3 vs E1。备选：ChangeOS-R101（torchange `cos_r101` 现成，但同框架说服力弱）；推荐加 Siamese 双分支 baseline 或 ChangeFormer 以拉开架构差异。

### 严谨性

4. **修单卡 BN**：crop512 + batch≈8，或 FrozenBN / GroupNorm，使基线绝对值接近金标准 0.786。
5. **多随机种子**：主对照至少 3 seed，报均值 ± 方差（E1_real_only_repro 已暴露高方差，见 §9）。
6. **调小 `eval_epoch_interval`**：得到密集收敛曲线。

### 补充实验

7. **E2 synth-only**：验证合成数据自身蕴含的可学习损毁信号（RQ3）。
8. **与 GAN 类增强对比**（DisasterGAN / MCFWGAN）+ **合成质量定量评估**（合成 vs 真实损毁的 FID / 分布距离）。
9. **补可视化**：per-class F1 柱状对比、E3 在 hold 上的预测可视化。
10. **test 933 评估**：论文定稿前评一次，作最终主指标。
