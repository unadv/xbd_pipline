"""ChangeOS strict paper reproduction (Zheng et al., RSE 2021).

Differences vs. the existing 'repro' config:
  - crop_size=1024, stride=1024  ← full-image training (paper protocol)
  - batch_size=2, forward_times=4  ← effective batch=8 via gradient accumulation
                                    (paper used 4 GPUs × 2 = 8 batch)
  - distributed=False, sync_bn=False  ← single-GPU mode
  - everything else identical to paper: SGD 0.03 poly, 60000 iters, Tversky loss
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
                # full-image training (paper protocol)
                crop_size=1024,
                stride=1024,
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
                # single-GPU 3090 24GB can fit batch_size=2 at 1024 resolution
                batch_size=2,
                num_workers=4,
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
            max_iters=60000,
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
        # forward_times=4 accumulates gradients across 4 forwards before backward
        # effective batch = batch_size * forward_times = 2 * 4 = 8 (paper setting)
        forward_times=4,
        num_iters=60000,
        # single-GPU mode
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

# Loss config from ChangeOS paper:
#   BCE + Tversky for localization (α=0.9 偏 recall, β=0.1 to suppress FP)
#   Cross-entropy for damage classification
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
