# Exp X.Y - Title

Date:
Status:

## TL;DR

一句话写清楚实验结论。

## Claim

这个实验要验证什么。

## Setup

```text
config:
output:
base_model:
init:
```

## Data

```text
data_root:
metadata:
split:
samples:
```

## Training

```text
train_mode:
rank:
train_batch_size:
gradient_accumulation_steps:
effective_batch:
max_train_steps:
learning_rate:
mixed_precision:
```

## Evaluation

```text
eval_split:
max_samples:
metrics:
grouping:
```

## Results

| metric | value |
| --- | ---: |

## Interpretation

写结论，不只贴指标。

## Artifacts

```text
final_weights:
training_curves:
eval_dir:
report:
logs:
```

## Next

下一步做什么。
