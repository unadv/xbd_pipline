# 新电脑部署与实验交接说明

更新时间：2026-08-23

## 1. 这是什么项目

本项目研究在真实标注极少时，使用生成式合成数据增强建筑损毁评估模型。当前论文主线已经从早期 Stable Diffusion inpainting 实验收缩为：

1. 使用 FLUX.2-klein-4B 和 LoRA 构建单卡可训练的损毁编辑生成器；
2. 从灾前影像和建筑轮廓生成带损毁标签的合成灾后图像；
3. 在统一的 ChangeOS-R50 下游协议中比较 real-only、通用修复、NeDS 和 FLUX；
4. 重点分析 1%、5%、10% 真实标注条件下合成数据的收益及其对数据划分的敏感性。

当前主要论文草稿为：

```text
docs/paper/manuscript_zh_journal_v1.md
docs/paper/outline.md
docs/paper/results_draft.md
```

## 2. Git 仓库包含和不包含什么

Git 仓库包含：

- `common/`：公共数据与工具代码；
- `configs/`：Stage2、Stage3 实验配置；
- `scripts/`：数据构建、生成、训练、评估和汇总脚本；
- `stages/`：各阶段核心实现；
- `docs/`：实验记录、周报和论文草稿；
- `tests/`：现有测试代码；
- `vendor/*.lock*`：第三方仓库的固定版本信息。

以下内容被 `.gitignore` 排除，不会随 `git clone` 下载：

```text
data_store/   # 数据集及实验数据包
weights/      # 公开基础权重
models/       # 自训练生成器权重
output/       # 下游 checkpoint
outputs/      # 生成图和历史可视化
logs/         # 运行日志和结果注册表
results/      # 生成的表格和图
```

因此，克隆代码后不能直接恢复训练。必须另外准备 xBD 数据、第三方代码、运行环境和必要权重。

## 3. 当前统一实验协议

主实验采用以下设置：

| 项目 | 设置 |
|---|---|
| 数据集 | xBD/xView2 |
| 下游模型 | ChangeOS-R50 |
| 初始化 | ImageNet |
| 输入训练裁剪 | 512 x 512 |
| 真实 batch size | 8 |
| 训练步数 | 30,000 |
| 优化器 | SGD，base learning rate 0.03 |
| 训练随机种子 | 42、43、44 |
| 评估 | 固定 hold 集，目标级 Overall F1 |
| 最终 test | 实验方案冻结后统一评估，不用于调参 |

对应配置：

```text
configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
```

训练数据目录需符合 xView2 格式：

```text
dataset_root/
├── images/
│   ├── EVENT_ID_pre_disaster.png
│   └── EVENT_ID_post_disaster.png
└── targets/
    ├── EVENT_ID_pre_disaster_target.png
    └── EVENT_ID_post_disaster_target.png
```

原始 xBD 已存在并不等于数据包已经可用。需要确认图像、标签命名和目录结构满足上述约定。通用打包入口为：

```text
scripts/build_stage3_manifests.py
scripts/pack_stage3_xview2.py
```

## 4. 已完成的关键结果

### 4.1 FLUX 在 1% 真实标注下的跨划分结果

每个 split 均完成 real-only 与 real+FLUX 的 3 个训练随机种子，共 9 组配对比较。

| 数据划分 | real-only | real+FLUX | 平均增益 |
|---|---:|---:|---:|
| splitA | 0.2841 +/- 0.0232 | 0.4465 +/- 0.0211 | +0.1625 |
| splitB | 0.2469 +/- 0.0149 | 0.3111 +/- 0.0025 | +0.0642 |
| splitC | 0.3707 +/- 0.0133 | 0.4100 +/- 0.0061 | +0.0393 |

9 组配对增益全部为正，平均增益为 +0.0886。结论是 FLUX 在 1% 标注条件下具有稳定正向作用，但提升幅度明显依赖真实样本构成。

### 4.2 FLUX 与 NeDS 的最新公平对比

splitA 已有 3 个 NeDS 训练种子：

```text
NeDS: 0.4155 +/- 0.0072
FLUX: 0.4465 +/- 0.0211
```

2026-08-23 已完成 NeDS 在另外两个 split 上的 seed42：

| 数据划分 | FLUX seed42 | NeDS seed42 | NeDS - FLUX |
|---|---:|---:|---:|
| splitB | 0.3102 | 0.3459 | +0.0358 |
| splitC | 0.4018 | 0.4576 | +0.0558 |

这说明生成器的相对排名也受真实数据划分影响。当前论文不能写成“FLUX 稳定优于 NeDS”，更稳妥的结论是：FLUX 在单卡条件下取得稳定正增益，并达到与 NeDS 相近的结果量级；两者的相对高低需要更多种子确认。

### 4.3 标注比例边界

- 1%：3 split x 3 seed，FLUX 平均增益 +0.0886，9/9 为正；
- 5%：目前只有 splitA x 3 seed，平均增益约 +0.0296；
- 10%：splitA 为负，splitB 为正，splitC 接近零；三个 split 的平均增益约 -0.008，说明收益已接近零且受抽样影响。

10% 不再优先扩展完整 3 x 3 重复，20% 数据点暂不运行。

## 5. 后续实验顺序

### P1：补齐 NeDS 跨划分随机种子

目标：完成 splitB、splitC 的 seed43、44，共 4 次训练。

前提：已准备以下目录及 89 张固定 NeDS 合成样本：

```text
data_store/stage3/fewshot_split_robust/
data_store/stage3/fewshot_flux_g1/synth_neds/
```

启动入口：

```bash
TRAIN_SEEDS="43 44" SPLITS="splitB splitC" \
  bash scripts/run_fewshot_neds_split.sh
```

### P2：5% 跨数据划分复核

目标：构建 splitB、splitC，每个 split 选择 457 张真实样本，先运行 seed42 的 real-only 与 real+FLUX，共 4 次训练。

若不同 split 的增益方向不一致，或增益绝对值小于 0.02，再追加 seed43、44。不要一开始无条件运行完整 3 x 3。

### P3：第二下游模型

使用现有 Siamese U-Net 配置，在 1% splitA 上先比较 seed42 的 real-only 与 real+FLUX：

```text
configs/stage3/siamese_unet_r50_512_bs8_iter30k.py
stages/stage3_changeos/siamese_unet.py
```

若 FLUX 保持正增益，再补 seed43、44。该实验用于判断结论是否仅对 ChangeOS 成立。

### P4：主协议下的条件注入消融

在 xBD 1% 主协议下比较：

- 融合彩色条件的 FLUX 合成数据；
- mask 正交注入的 FLUX 合成数据。

先生成固定的 89 张 mask 条件样本，再使用 3 个下游随机种子训练。不要直接把此前土耳其 OOD 实验当作 xBD 主实验消融。

### P5：最终 test 评估

所有方案、超参数和论文主张冻结后，才使用每次训练的 `model-best.pth` 在固定 test 集上统一评估。test 结果不能用于选择配置或 checkpoint。

## 6. 新电脑安装步骤

### 6.1 克隆代码

```bash
git clone https://github.com/unadv/xbd_pipline.git xbd_pipeline_v4
cd xbd_pipeline_v4
```

### 6.2 恢复第三方仓库

ChangeOS 和 torchange 不直接存放在 Git 仓库中，使用固定 commit 恢复：

```bash
python3 scripts/sync_vendor_repos.py
```

固定版本记录位于：

```text
vendor/VENDOR_REPOS.lock.json
vendor/UPSTREAM.lock
```

### 6.3 创建 Python 环境

建议使用 Linux、NVIDIA GPU 和独立 Conda 环境。先安装与新电脑驱动匹配的 CUDA 版 PyTorch，再安装：

```bash
pip install -r env/requirements.lock.txt
```

`env/install_wsl_rocm_env.sh` 是早期 AMD/ROCm 环境脚本，NVIDIA 电脑不要直接执行。

环境检查：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

python -m compileall -q common configs scripts stages tests
```

当前仓库没有把 `pytest` 固定进依赖文件。如需执行单元测试，先安装：

```bash
pip install pytest
pytest -q tests
```

## 7. 权重处理建议

### 建议在新电脑重新下载

- ResNet50 ImageNet 权重；
- ChangeOS 官方权重，仅在复现官方基线时需要；
- Stable Diffusion 2.1 和 NeDS 官方权重，仅在重新生成 NeDS 数据时需要；
- FLUX.2-klein-4B 基础模型，仅在重新生成 FLUX 数据时需要。

### 建议从旧电脑单独传输

| 文件 | 大小 | 用途 |
|---|---:|---|
| `models/train/flux2_tier3_cont/step-8000.safetensors` | 约 96 MB | 当前融合条件 FLUX LoRA |
| `models/train/flux2_tier3_mask_cont/ckpt_final.pt` | 约 581 MB | mask 条件生成实验，若继续该消融 |
| `output/stage3/**/model-best.pth` | 每个约 157 MB | 最终 test 评估，按最终保留实验选择性传输 |

若只需继续下游实验，传输已经生成的合成样本通常比重新下载基础生成模型并重新生成更省事：

```text
data_store/stage3/fewshot_flux_g1/synth_flux/   # 约 226 MB
data_store/stage3/fewshot_flux_g1/synth_neds/   # 约 233 MB
```

上述权重和合成样本均不在 GitHub 中。

## 8. 路径迁移注意事项

部分历史脚本写死了旧电脑路径：

```text
/media/csudxy504/zl/xbd_pipeline_v4
/media/csudxy504/zl/DiffSynth-Studio
/media/csudxy504/zl/conda_envs/
```

新电脑部署后先检查：

```bash
rg -n '/media/csudxy504/zl' scripts stages configs
```

最省事的方法是在新电脑保持相同项目路径。若路径不同，应逐个修改当前要运行的脚本，不要对整个仓库盲目执行字符串替换。

## 9. 启动正式实验前检查

1. `nvidia-smi` 能识别 GPU，显存满足约 24 GB；
2. `python -m compileall` 无错误；
3. vendor 仓库已恢复到锁定 commit；
4. xBD 图像和 target 文件命名正确；
5. 训练、hold、test 样本没有交集；
6. 先运行少量 step 的 smoke test；
7. 检查日志、checkpoint 和 TensorBoard 文件能写入；
8. 正式训练继续使用 30,000 step、固定 hold/test 和 object-based 评估口径。

## 10. 当前最重要的交接结论

本项目目前已经有足够证据支持“FLUX 合成数据在 1% 标注条件下稳定提供正增益”。尚未完全解决的是：

1. FLUX 与 NeDS 的相对高低是否能跨数据划分稳定；
2. 5% 标注条件下的小幅正增益是否稳定；
3. 结论是否可以迁移到第二个下游模型；
4. 条件注入消融能否在 xBD 主协议中成立。

后续实验应围绕这四点收口，不再扩展新的生成器结构、20% 数据比例或大规模超参数扫描。
