# Stage3 ChangeOS 600-shot Real vs Synthetic

日期：2026-05-27

## 0. 核心结果对比

测试集为 300 张真实 xBD / xView2 样本，两个实验都使用验证集最优的 `checkpoint-2000.pth`。

| 训练设置 | 训练样本 | 合成样本 | LocF1 | DamF1 | FinalF1 | 相对 real-only |
|---|---:|---:|---:|---:|---:|---:|
| real-only | 600 | 0 | 0.8547 | 0.5942 | 0.6724 | baseline |
| real+synth 1:1 | 600 | 600 | 0.8445 | 0.4983 | 0.6022 | -0.0702 |

分类细项：

| 训练设置 | non F1 | minor F1 | major F1 | destroyed F1 |
|---|---:|---:|---:|---:|
| real-only | 0.9039 | 0.3479 | 0.7120 | 0.7430 |
| real+synth 1:1 | 0.9048 | 0.2448 | 0.6908 | 0.7194 |

当前结论：1:1 加入阶段二合成样本没有提升下游任务，FinalF1 从 `0.6724` 降到 `0.6022`，主要下降来自损毁等级分类，尤其是 `minor` 类。

## 1. 实验目的

验证阶段二生成的灾后图像是否能提升阶段三 xBD / xView2 损毁评估小样本微调效果。

本次实验采用 ChangeOS R50 官方 xBD / xView2 预训练权重作为初始化，对比两组训练：

- `real_only`：600 张真实训练样本。
- `real_synth`：600 张真实训练样本 + 600 张阶段二合成灾后样本，比例 1:1。

## 2. 数据设置

| split | 数量 | 说明 |
|---|---:|---|
| train real | 600 | xBD current few-shot 训练样本 |
| train synthetic | 600 | 由 Stage2 LoRA32 checkpoint-4000 生成，已 resize 到 1024x1024 |
| val | 300 | 用于 checkpoint selection |
| test | 300 | 最终测试 |

数据路径：

- real-only pack：`data_store/stage3/xview2_packs/stage3_changeos_600_real_vs_synth_20260527/real_only`
- real+synth pack：`data_store/stage3/xview2_packs/stage3_changeos_600_real_vs_synth_20260527/real_synth`
- synthetic images：`data_store/stage3/synthetic/stage3_changeos_600_real_vs_synth_20260527`

## 3. 训练配置

| 项目 | 配置 |
|---|---|
| 下游模型 | ChangeOS R50 |
| 初始化权重 | `weights/changeos/changeos_r50_official_v0.2_state_dict.pth` |
| 配置文件 | `configs/stage3/changeos_xview2_fewshot_r50.py` |
| optimizer | AdamW |
| learning rate | `1e-4` |
| batch size | 4 |
| trainer | local single GPU |
| train steps | 2000 |
| checkpoint | 500 / 1000 / 1500 / 2000 |
| selection metric | val FinalF1 |
| test checkpoint | val 最优 checkpoint |

## 4. 验证集 checkpoint 选择

### real-only

| step | LocF1 | DamF1 | FinalF1 | minor | major | destroyed |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.8403 | 0.3493 | 0.4966 | 0.1469 | 0.4519 | 0.8148 |
| 1000 | 0.8485 | 0.4755 | 0.5874 | 0.2427 | 0.5151 | 0.8477 |
| 1500 | 0.8519 | 0.4979 | 0.6041 | 0.2436 | 0.6105 | 0.8537 |
| 2000 | 0.8525 | 0.6408 | 0.7043 | 0.4289 | 0.6074 | 0.8589 |

### real+synth 1:1

| step | LocF1 | DamF1 | FinalF1 | minor | major | destroyed |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.8171 | 0.1503 | 0.3504 | 0.0450 | 0.4835 | 0.8469 |
| 1000 | 0.8357 | 0.4171 | 0.5427 | 0.1802 | 0.5944 | 0.8053 |
| 1500 | 0.8392 | 0.3220 | 0.4771 | 0.1178 | 0.6162 | 0.8439 |
| 2000 | 0.8416 | 0.4711 | 0.5823 | 0.2246 | 0.5823 | 0.8367 |

![Stage3 validation curves](../../results/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527/figures/stage3_changeos_600_val_curves.png)

两组当前都在 2000 step 取得验证集最优，因此最终测试均使用 `checkpoint-2000.pth`。

## 5. 测试集结果

| setting | LocF1 | DamF1 | FinalF1 | non | minor | major | destroyed |
|---|---:|---:|---:|---:|---:|---:|---:|
| real-only | 0.8547 | 0.5942 | 0.6724 | 0.9039 | 0.3479 | 0.7120 | 0.7430 |
| real+synth 1:1 | 0.8445 | 0.4983 | 0.6022 | 0.9048 | 0.2448 | 0.6908 | 0.7194 |

对比结果：

- real+synth 相比 real-only：FinalF1 下降 `0.0702`。
- 定位性能变化较小：LocF1 从 `0.8547` 降到 `0.8445`。
- 主要下降来自损毁分类：DamF1 从 `0.5942` 降到 `0.4983`。
- minor damage 下降明显：`0.3479 -> 0.2448`。

## 6. 阶段结论

当前 600-shot 设置下，直接加入 1:1 阶段二合成样本没有提升 ChangeOS 下游损毁评估，反而降低了 FinalF1。问题主要不在建筑定位，而在损毁等级分类，尤其是 minor 类别。

阶段二合成样本可能引入了灾损纹理或等级分布偏差，使下游模型对真实测试集的损毁等级边界学习变差。下一步不建议继续简单扩大合成样本比例，而应优先做合成数据筛选和比例消融：

- 先保留真实 600 张，尝试 synthetic ratio `0.25` / `0.5`。
- 筛掉 mask 过小、损毁区域不明显、prompt 与标签不匹配的合成样本。
- 对 minor / major / destroyed 分类别统计合成样本质量。
- 继续训练到 4000 step 可作为补充观察，因为两组在 2000 step 验证集仍未明显饱和。

## 7. 输出文件

- real-only metrics：`results/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527/real_only/metrics.json`
- real+synth metrics：`results/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527/real_synth/metrics.json`
- summary：`results/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527/summary.md`
- validation curve：`results/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527/figures/stage3_changeos_600_val_curves.png`
- checkpoints：`output/stage3/changeos/stage3_changeos_600_real_vs_synth_20260527`
