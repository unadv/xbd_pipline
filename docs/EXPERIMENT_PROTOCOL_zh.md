# 实验记录规范

更新时间：2026-05-22

本文档规定后续每个实验如何记录。参考 `docs/reference/experiment_log_reference.pdf` 的组织方式，但针对当前 xBD inpainting 项目重新定义字段。

## 实验编号

当前按 4 条 Track 组织：

| Track | 内容 | 例子 |
| --- | --- | --- |
| Track A | 数据与评估协议 | 数据整理、metadata、指标口径、eval set |
| Track B | Stage1 建筑域 inpainting | SpaceNet2 / INRIA / WHU 多源预训练 |
| Track C | Stage2 xBD damage inpainting | empty prompt、damage prompt、damage id |
| Track D | Stage3 下游验证 | real-only、synthetic-only、real+synthetic |

编号格式：

```text
Exp A.1, Exp A.2, ...
Exp B.1, Exp B.2, ...
Exp C.1, Exp C.2, ...
Exp D.1, Exp D.2, ...
```

## 单个实验必须记录

每个实验记录必须包含：

```text
Title
Date
Status
TL;DR
Claim
Setup
Data
Training
Evaluation
Results
Interpretation
Artifacts
Next
```

## Status 取值

| Status | 含义 |
| --- | --- |
| TODO | 尚未开始 |
| READY | 数据、脚本、配置已准备好 |
| RUNNING | 正在训练或评估 |
| PAUSED | 中断但可从 checkpoint 继续 |
| DONE | 训练和核心评估完成 |
| FAILED | 失败，且需要修复后重跑 |
| ARCHIVED | 历史实验，只作背景参考 |

## 评估口径

Stage1 / Stage2 生成质量至少记录：

- global PSNR / SSIM
- mask PSNR / SSIM
- mask-centered crop PSNR / SSIM
- 可视化 panel
- loss 曲线

正式结果不要只用 64 张 val。当前约定：

```text
quick sanity: 32 or 64 samples
formal validation: >= 300 samples
```

如果使用 FID / CMMD，必须记录样本数 `N`，且不要把不同 `N` 的数值直接比较。

## 文件放置规则

单次实验报告放到：

```text
docs/experiments/<run_name>.md
```

训练输出放到：

```text
output/<stage>/<phase>/<run_name>/
```

评估输出放到：

```text
results/evaluation/<run_name>/
```

训练曲线放到：

```text
results/training_curves/<run_name>/
```

每个 config 必须保留在 `configs/` 下，不只写在命令行历史里。
