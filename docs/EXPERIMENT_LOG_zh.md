# 实验记录

更新时间：2026-05-22

本文件是当前项目的主实验记录。旧文档和用户提供的 PDF 只作为 reference，不再作为当前实验入口。

参考文件：

- `docs/reference/experiment_log_reference.pdf`
- `docs/reference/experiment_log_reference.txt`

## 当前路线摘要

本项目目标不是开放文本遥感生成，而是面向 xBD 的建筑损毁区域条件 inpainting：

```text
pre-disaster image + damage/building mask + damage condition
-> post-disaster appearance inside the masked building region
```

当前三阶段：

1. Stage1：多源遥感建筑区域 inpainting 预训练。
2. Stage2：xBD 灾损建筑区域 damage-conditioned inpainting 微调。
3. Stage3：用生成样本做下游变化/损毁检测验证。

## 当前运行状态

| 项目 | 状态 | 说明 |
| --- | --- | --- |
| Stage1 rank32 LoRA | 训练完成，评估待补跑/核验 | `24000/24000 steps`，final LoRA 已生成 |
| Stage1 rank64 LoRA | 未开始 | 需要在 rank32 评估完成后继续 |
| Stage2 damage prompt metadata | DONE | train/hold/tier3 prompt split 已生成 |
| Stage2 damage prompt LoRA | READY | 等 Stage1 rank32/rank64 final 权重 |
| Stage3 下游验证 | TODO | 等 Stage2 生成 synthetic pair 后打包 |

## Track A - 数据与评估协议

### Exp A.1 - Stage1 多源建筑数据整理

Date：2026-05-21  
Status：DONE

TL;DR：Stage1 已形成可训练的 `stage1_building_mix`，包含 SpaceNet2、INRIA、WHU 三源建筑 inpainting 样本。

Setup：

```text
data_store/stage1/processed/stage1_building_mix
```

Data：

| metadata | samples | 说明 |
| --- | ---: | --- |
| `metadata.jsonl` | 24756 | 全量 mix |
| `metadata_balanced1000.jsonl` | 3000 | 每源 1000 |
| `metadata_balanced2500.jsonl` | 7500 | 每源 2500，当前主实验 |
| `metadata_balanced5000.jsonl` | 15000 | 每源 5000 |

Interpretation：

`balanced2500` 适合当前 4080 上做公平、快速的 LoRA rank 对照；全量 mix 后续可以作为规模扩展实验。

Artifacts：

```text
data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl
data_store/stage1/processed/stage1_building_mix/summary_balanced2500.json
```

### Exp A.2 - Stage2 xBD damage prompt metadata

Date：2026-05-22  
Status：DONE

TL;DR：xBD by-damage 数据已从空 prompt 版本补充为 damage prompt 版本，支持 minor / major / destroyed 条件训练。

Data：

| split | samples | damage counts |
| --- | ---: | --- |
| train | 2670 | minor 920, major 853, destroyed 897 |
| hold | 928 | minor 277, major 320, destroyed 331 |
| tier3 | 2935 | minor 875, major 926, destroyed 1134 |

Artifacts：

```text
data_store/stage2/processed/xbd_by_damage_all_levels/splits/metadata_train_damage_prompt.jsonl
data_store/stage2/processed/xbd_by_damage_all_levels/splits/metadata_hold_damage_prompt.jsonl
data_store/stage2/processed/xbd_by_damage_all_levels/splits/metadata_tier3_damage_prompt.jsonl
scripts/build_stage2_damage_prompt_splits.py
```

## Track B - Stage1 建筑域 inpainting

### Exp B.1 - Full UNet smoke on 4080

Date：2026-05-21  
Status：ARCHIVED

TL;DR：Full UNet 在 4080 16GB 上可启动，但显存接近上限，长训不现实。

Training：

```text
train_batch_size: 1
gradient_accumulation_steps: 4
mixed_precision: fp16
```

Result：

显存约 16GB，机器体感卡顿。后续主线改为 LoRA。

Interpretation：

本机 4080 应优先跑 LoRA；full UNet 更适合学校超算 V100S 32GB 或更大显存机器。

### Exp B.2 - Stage1 rank32 LoRA, balanced2500, 24000 steps

Date：2026-05-21 至 2026-05-22  
Status：TRAIN_DONE_EVAL_PENDING

TL;DR：rank32 LoRA 已跑满 `24000 steps`，约 `12.8 epoch-equivalent`。final LoRA 已保存，正式 300 val 评估仍需补跑/核验。

Claim：

检验中等 LoRA rank 是否足够让 SD inpainting 学到多源遥感建筑区域补全先验。

Setup：

```text
config: configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps.yaml
data: data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl
output: output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps
```

Training：

```text
rank: 32
train_batch_size: 1
gradient_accumulation_steps: 4
effective_batch: 4 samples/optimizer step
max_train_steps: 24000
sample_visits: 96000
epoch_equivalent: 12.8 on 7500 samples
learning_rate: 6e-5
mixed_precision: fp16
```

Results：

```text
final LoRA:
output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps/final/pytorch_lora_weights.safetensors
```

Evaluation：

待补跑正式评估：

```text
max_samples: 300
split: val
stratify_field: dataset
```

Artifacts：

```text
configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps.yaml
logs/overnight/lora_stage1_mix_rank32_balanced2500_24000steps_train.log
```

Next：

1. 补跑 rank32 的 `val300` 生成与指标。
2. 写入 `docs/experiments/lora_stage1_mix_rank32_balanced2500_24000steps.md`。
3. 启动 rank64 同设置对照。

### Exp B.3 - Stage1 rank64 LoRA, balanced2500, 24000 steps

Date：2026-05-22  
Status：READY

TL;DR：rank64 配置已准备，尚未开始训练。

Setup：

```text
config: configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml
output: output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps
```

Purpose：

与 rank32 在同一数据、同一步数、同一评估集上对比，判断 LoRA 容量是否成为 Stage1 建筑域补全的瓶颈。

## Track C - Stage2 xBD damage inpainting

### Exp C.1 - xBD damage prompt LoRA from Stage1 rank32

Date：2026-05-22  
Status：READY

TL;DR：配置已写好，等待 Stage1 rank32 评估确认后启动。

Claim：

damage prompt 比 empty prompt 更适合当前 SD inpainting 框架，因为无需改模型结构，可以直接利用 text encoder 的损毁语义。

Setup：

```text
config: configs/stage2/finetune/xbd_damage_prompt_from_stage1_lora_rank32_12000steps.yaml
data: data_store/stage2/processed/xbd_by_damage_all_levels/splits/metadata_train_damage_prompt.jsonl
init: Stage1 rank32 LoRA final
```

Training：

```text
rank: 32
train_batch_size: 1
gradient_accumulation_steps: 4
effective_batch: 4
max_train_steps: 12000
xBD train samples: 2670
epoch_equivalent: about 18.0
learning_rate: 4e-5
```

Evaluation：

建议用 hold split：

```text
metadata_hold_damage_prompt.jsonl
max_samples: 300 or full hold 928
group_by: damage_level, mask_area
```

### Exp C.2 - xBD damage prompt LoRA from Stage1 rank64

Date：2026-05-22  
Status：READY

TL;DR：与 Exp C.1 相同，但初始化来自 Stage1 rank64。

Setup：

```text
config: configs/stage2/finetune/xbd_damage_prompt_from_stage1_lora_rank64_12000steps.yaml
init: Stage1 rank64 LoRA final
```

## Track D - 下游验证

### Exp D.1 - xBD synthetic data downstream validation

Date：2026-05-22  
Status：TODO

TL;DR：Stage3 脚本已有，但需要等 Stage2 生成 synthetic pairs 后重新打包数据。

Planned comparison：

```text
real-only
synthetic-only
real+synthetic
few-shot 1% / 5% / 10%
```

Candidate scripts：

```text
scripts/generate_stage2_synth_pair_for_stage3.py
scripts/build_stage3_manifests.py
scripts/pack_stage3_xview2.py
scripts/summarize_stage3_results.py
```

Interpretation：

Stage3 不以“生成图看起来好看”为最终标准，而看合成样本是否提升下游 damage/change detection 指标。

## 待办清单

| Priority | Task | Target |
| --- | --- | --- |
| P0 | 补跑 rank32 val300 评估和报告 | 今天 |
| P0 | 跑 rank64 Stage1 对照 | 今天/今晚 |
| P0 | 启动 Stage2 rank32 damage prompt | rank32 Stage1 报告完成后 |
| P1 | Stage2 empty prompt / short id 消融 | Stage2 主实验后 |
| P1 | Stage3 real+synthetic 下游验证 | Stage2 synthetic pairs 后 |
