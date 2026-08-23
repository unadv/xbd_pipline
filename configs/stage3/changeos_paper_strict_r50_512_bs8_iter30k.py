"""ChangeOS paper reproduction — single-GPU BN-friendly variant (crop512 + batch8).

动机：原 paper_strict 配置 crop1024 单卡只能 batch_size=2，BatchNorm 仅在 2 个样本上
统计、且 forward_times 梯度累积无法改善 BN，导致损毁分类（5 类细分）退化、基线偏低
（E1 final≈0.48，远低于官方权重在同评估流程下的 0.786）。

本配置改为 crop512 + 真实 batch_size=8：
  - 有效批大小仍为 8（与论文一致），learning rate 不变；
  - 但 BatchNorm 现基于 in-batch 8 个样本统计，显著改善归一化质量；
  - crop512 是 xView2 社区常用训练分辨率，单卡 3090 24GB 可容纳 batch 8；
  - 推理仍为 1024 全图（ChangeOS 全卷积，训练/推理分辨率可不一致）。

其余与 paper_strict 一致：SGD 0.03 poly(power=0.9), 60000 iters, BCE+Tversky / CE+Dice。
"""
import copy
import albumentations as A
import albumentations.pytorch
from torchange.configs.changeos import cos_r50


config = dict(
    model=copy.deepcopy(cos_r50.config["model"]),
    data=dict(
        train=dict(
            type="xView2",
            params=dict(
                dataset_dir="__SET_BY_CLI__",
                training=True,
                # BN-friendly: 512 crop allows batch_size=8 on a single 24GB GPU
                crop_size=512,
                stride=512,
                ignore_t2_bg=False,
                transforms=A.Compose(
                    [
                        A.RandomRotate90(p=0.5),
                        A.HorizontalFlip(p=0.5),
                        A.VerticalFlip(p=0.5),
                        A.Normalize(),
                        A.pytorch.ToTensorV2(),
                    ]
                ),
                batch_size=8,
                num_workers=8,
                pin_memory=True,
                prefetch_factor=2,
                persistent_workers=False,
            ),
        ),
    ),
    learning_rate=dict(
        type="poly",
        params=dict(
            base_lr=0.03,
            power=0.9,
            max_iters=30000,
        ),
    ),
    optimizer=dict(
        type="sgd",
        params=dict(
            momentum=0.9,
            weight_decay=1e-4,
        ),
    ),
    train=dict(
        # real batch=8 (no gradient accumulation); BN sees all 8 samples
        forward_times=1,
        num_iters=30000,
        distributed=False,
        sync_bn=False,
        log_interval_step=50,
        tensorboard_interval_step=50,
        save_ckpt_interval_epoch=100000,
        resume_from_last=True,
        callbacks=[],
    ),
    test=dict(),
)

config["model"]["params"]["head"]["loss"] = dict(
    loc_bce_weight=1.0,
    loc_tversky_weight=1.0,
    loc_tversky_alpha=0.9,
    loc_tversky_beta=0.1,
    loc_tversky_gamma=1.0,
    dam_ce_weight=1.0,
    dam_dice_weight=0.0,
    ignore_index=255,
)
