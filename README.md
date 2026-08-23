# xbd_pipeline_v4

> 新电脑部署、当前论文实验状态和后续交接事项见
> [`README_NEW_MACHINE.md`](README_NEW_MACHINE.md)。

This repository maintains the experimental pipeline for remote-sensing building damage generation with diffusion inpainting.

The current research goal is to train an inpainting model that takes a pre-disaster remote-sensing image, a building/damage mask, and a limited damage condition, then generates plausible post-disaster building-region appearance. The generated data is evaluated both visually and through downstream damage/change-detection experiments.

## Current Direction

The project is organized around three research threads:

1. Remote-sensing building-region inpainting pretraining with SpaceNet2, WHU, INRIA, and related building footprint datasets.
2. Disaster-damage inpainting finetuning with xBD pre/post disaster data.
3. Downstream validation through damage/change-detection experiments and few-shot synthetic-data ablations.

All new experiments should be launched from config files under `configs/`.

## Main Documents

Use `docs/` for current notes and paper material.

Important entries:

1. `docs/README.md`: current documentation homepage.
2. `docs/EXPERIMENT_LOG_zh.md`: main experiment log.
3. `docs/EXPERIMENT_PROTOCOL_zh.md`: experiment-recording protocol and template rules.
4. `docs/CURRENT_EXPERIMENT_SUMMARY_zh.md`: current experiment summary and next-step plan.
5. `docs/data_contracts.md`: dataset format contracts.
6. `docs/experiments/README.md`: per-run report index.
7. `docs/paper_draft_outline_zh.md`: paper draft outline.

Historical long-form notes are under `docs/archive/`. Paper PDFs are under `docs/papers/`.

## Repository Layout

```text
xbd_pipeline_v4/
|-- common/        # shared utilities
|-- configs/       # experiment configs
|-- docs/          # current docs, archive notes, paper draft
|-- scripts/       # data conversion, evaluation, visualization scripts
|-- stages/        # stage-specific training and inference code
|-- tests/         # contract and pipeline tests
|-- vendor/        # frozen third-party code snapshots
|-- data_store/    # local datasets, not tracked by git
|-- weights/       # local model weights, not tracked by git
|-- output/        # checkpoints and training outputs, not tracked by git
|-- results/       # generated figures and evaluation outputs, mostly not tracked
`-- logs/          # runtime logs, not tracked by git
```

## Config Rule

Every new experiment should have a config file. Do not leave essential hyperparameters only in shell history or ad-hoc commands.

Suggested config layout:

```text
configs/stage2/pretrain/          # SpaceNet2/WHU/INRIA building-domain pretraining
configs/stage2/finetune/          # xBD damage inpainting finetuning
configs/evaluation/               # SSIM, PSNR, FID, CMMD, visualization configs
configs/stage3/                   # downstream damage/change detection
```

Each run should save a config snapshot and record the config path in `docs/remote_damage_experiment_tracker_zh.md`.

## Current Data

Local datasets are stored under `data_store/` and are intentionally excluded from git.

Key paths:

```text
data_store/stage1/raw/
data_store/stage1/processed/
data_store/stage2/raw/
data_store/stage2/processed/
```

Do not use the old `data_store/train`, `data_store/full`, or `data_store/external` paths as new experiment entry points.

## Current Baselines

Completed baseline runs:

```text
output/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps
output/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps
output/stage2/stage2_by_damage_empty_prompt_rank_ablation/rank8
```

The rank8 LoRA run proved the training/export pipeline works. Its scientific value is limited because it used an early setup with small masks and low LoRA capacity, so it should not be treated as the main result.

## Next Steps

1. Finish Stage1 raw downloads for WHU, INRIA, and Zanzibar.
2. Build `data_store/stage1/processed/stage1_building_mix`.
3. Run multi-source Stage1 building-region inpainting pretraining.
4. Run Stage2 xBD damage inpainting with empty prompt, short damage text, and damage id conditions.
5. Evaluate generated data through mask/crop/global metrics and downstream damage/change detection.
6. Keep `docs/CURRENT_EXPERIMENT_SUMMARY_zh.md` synchronized.
