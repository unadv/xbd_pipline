import copy
import albumentations as A
import albumentations.pytorch
from torchange.configs.changeos import cos_r50


# Paper-oriented reproduction config for ChangeOS on xView2/xBD.
# This is intentionally closer to the official protocol than the current
# ablation config: longer schedule, SGD, larger default batch, and sync BN.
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
                batch_size=16,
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
        forward_times=1,
        num_iters=60000,
        distributed=True,
        sync_bn=True,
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
