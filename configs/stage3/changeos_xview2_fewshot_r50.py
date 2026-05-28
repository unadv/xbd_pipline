import copy

import albumentations as A
import albumentations.pytorch
from torchange.configs.changeos import cos_r50


# Few-shot fine-tuning config for ChangeOS on xView2/xBD style packs.
# Use this for Stage3 downstream evaluation. It keeps the original 5-class
# damage head so metrics remain compatible with xBD/xView2.
config = dict(
    model=copy.deepcopy(cos_r50.config["model"]),
    data=dict(
        train=dict(
            type="xView2",
            params=dict(
                dataset_dir="__SET_BY_CLI__",
                training=True,
                crop_size=512,
                stride=256,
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
                batch_size=4,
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
            base_lr=1e-4,
            power=0.9,
            max_iters=8000,
        ),
    ),
    optimizer=dict(
        type="adamw",
        params=dict(
            weight_decay=1e-2,
        ),
    ),
    train=dict(
        forward_times=1,
        num_iters=8000,
        distributed=True,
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
