# Stage3 xBD Real-only Smoke 损毁检测实验记录

## 1. 实验目的

本实验用于先打通 Stage3 下游损毁检测链路，验证当前项目能否从 xBD 灾前/灾后图像和损毁等级 mask 训练一个二值损毁检测模型，并在 hold/test 子集上输出可复查的指标和可视化结果。

本轮不是最终性能实验，只作为 Stage3 pipeline smoke baseline：

- 输入：灾前图像 + 灾后图像，6 通道拼接。
- 标签：xBD target mask 中 `2/3/4` 映射为损毁，`0/1` 映射为非损毁。
- 模型：轻量 `TinyChangeUNet`。
- 设置：real-only，不使用 Stage2 生成样本。

## 2. 数据集

数据来自当前已整理的 xBD raw split：

| split | manifest | 样本数 | 含损毁样本数 |
| --- | --- | ---: | ---: |
| train | `data_store/stage3/processed/xbd_current/train_real_smoke.jsonl` | 200 | 130 |
| val | `data_store/stage3/processed/xbd_current/val_real_smoke.jsonl` | 80 | 52 |
| test | `data_store/stage3/processed/xbd_current/test_real_smoke.jsonl` | 120 | 78 |

manifest 由脚本生成：

```bash
D:\anaconda3\python.exe scripts/build_stage3_xbd_current_manifests.py --train_n 200 --val_n 80 --test_n 120 --seed 42
```

原始数据来源：

- `data_store/stage2/raw/xbd_train`
- `data_store/stage2/raw/xbd_hold`

## 3. 训练配置

| 项目 | 配置 |
| --- | --- |
| 训练脚本 | `stages/stage3_change_det/train.py` |
| 模型 | `TinyChangeUNet` |
| 输入 | pre RGB + post RGB，6 channels |
| 输出 | binary damage mask |
| image size | 256 |
| batch size | 4 |
| epoch | 5 |
| total steps | 250 |
| learning rate | `3e-4` |
| base channels | 24 |
| mixed precision | fp16 |
| seed | 42 |
| setting | real-only |
| 输出目录 | `output/stage3/change_det/xbd_current_real_smoke_200train_5epoch` |
| best checkpoint | `output/stage3/change_det/xbd_current_real_smoke_200train_5epoch/final/model.pt` |

训练命令：

```bash
D:\anaconda3\python.exe stages/stage3_change_det/train.py ^
  --train_manifest data_store/stage3/processed/xbd_current/train_real_smoke.jsonl ^
  --val_manifest data_store/stage3/processed/xbd_current/val_real_smoke.jsonl ^
  --output_dir output/stage3/change_det/xbd_current_real_smoke_200train_5epoch ^
  --image_size 256 --batch_size 4 --num_epochs 5 --learning_rate 3e-4 ^
  --base_channels 24 --mixed_precision fp16 --device auto --patience 5 ^
  --num_workers 0 --seed 42
```

## 4. 验证集结果

best epoch 为第 5 轮。默认阈值 `0.5` 下验证集指标：

| metric | value |
| --- | ---: |
| precision | 0.1433 |
| recall | 0.6655 |
| F1 | 0.2358 |
| IoU | 0.1336 |
| accuracy | 0.8989 |
| loss | 1.0791 |

训练和验证曲线：

![stage3 train val curves](../assets/stage3_xbd_current_real_smoke_200train_5epoch/train_val_curves.png)

## 5. 测试集结果

默认阈值 `0.5` 下测试集指标：

| metric | value |
| --- | ---: |
| precision | 0.1018 |
| recall | 0.7011 |
| F1 | 0.1777 |
| IoU | 0.0975 |
| accuracy | 0.9066 |

结果文件：

`results/stage3/change_det/xbd_current_real_smoke_200train_5epoch_test/metrics.json`

## 6. 阈值扫描

由于损毁像素占比很低，默认阈值 `0.5` 下模型偏向高召回、低精度。对验证集和测试集做了 `0.10` 到 `0.90` 的阈值扫描。

验证集最佳 F1 阈值为 `0.60`：

| threshold | precision | recall | F1 | IoU | accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.60 | 0.1661 | 0.4970 | 0.2490 | 0.1422 | 0.9297 |

按验证集选出的阈值 `0.60` 应用到测试集：

| threshold | precision | recall | F1 | IoU | accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.60 | 0.1241 | 0.5676 | 0.2037 | 0.1134 | 0.9361 |

仅作为参考，测试集自身最佳 F1 阈值为 `0.75`，F1 为 `0.2240`，但正式对比不能用 test 集选阈值。

阈值扫描曲线：

![stage3 val threshold sweep](../assets/stage3_xbd_current_real_smoke_200train_5epoch/val_threshold_sweep.png)

![stage3 test threshold sweep](../assets/stage3_xbd_current_real_smoke_200train_5epoch/test_threshold_sweep.png)

阈值扫描结果文件：

- `results/stage3/change_det/xbd_current_real_smoke_200train_5epoch_threshold_sweep/val_threshold_sweep.json`
- `results/stage3/change_det/xbd_current_real_smoke_200train_5epoch_threshold_sweep/test_threshold_sweep.json`

## 7. 可视化

下面展示 test 中 12 个含损毁样本。每行依次为：

`pre / post / GT damage / pred damage / error map`

error map 颜色含义：

- yellow：TP
- red：FP
- blue：FN

![stage3 test visuals](../assets/stage3_xbd_current_real_smoke_200train_5epoch_test_visuals/contact_sheet.png)

可视化目录：

`docs/assets/stage3_xbd_current_real_smoke_200train_5epoch_test_visuals`

## 8. 阶段性结论

Stage3 已经打通：当前项目可以从 xBD 灾前/灾后图像构建 manifest，训练二值损毁检测模型，并输出验证、测试、阈值扫描和可视化。

当前 smoke 结果不适合作为论文最终指标。主要问题是 precision 偏低，说明模型误报较多；recall 较高，说明模型已经学到了一部分灾损区域线索，但边界和非损毁变化的区分还不稳。原因大概率包括训练样本只有 200 张、损毁像素极度稀疏、模型较小、只训练 5 epoch，并且还没有加入 Stage2 合成样本对比。

下一步建议先做正式 real-only baseline，再做 real+synth 对比：

1. 使用更大的 real train 子集或全量 xBD train 训练 Stage3。
2. 固定 val 集选阈值，test 集只报告该阈值下结果。
3. 用 Stage2 生成同一批训练样本的 synthetic post image，构造 `real+synth` 设置。
4. 比较 `real-only` vs `real+synth` 的 F1、IoU、precision、recall 和可视化。

