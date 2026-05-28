# Experiment Configs

All future experiments should be launched from config files in this directory.

Do not keep essential training parameters only in shell commands or temporary notes. Each run should record the config path in:

```text
docs/remote_damage_experiment_tracker_zh.md
```

Suggested organization:

```text
configs/stage2/pretrain/          # remote-sensing building-domain inpainting pretraining
configs/stage2/damage_finetune/   # xBD/EBD disaster-damage inpainting finetuning
configs/stage2/ablations/         # LoRA rank, sample size, mask size, and condition ablations
configs/evaluation/               # SSIM, PSNR, FID, CMMD, and visualization evaluation configs
```

Suggested naming:

```text
{task}_{dataset}_{trainable}_{key_setting}.yaml
```

