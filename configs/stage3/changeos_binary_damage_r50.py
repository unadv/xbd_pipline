from copy import deepcopy

import albumentations as A
import albumentations.pytorch
from torchange.configs.changeos import cos_r50

model = deepcopy(cos_r50.config["model"])
model["params"]["head"]["dam_head"]["num_classes"] = 3


config = dict(
    model=model,
    data=dict(
        train=dict(
            type="xView2BinaryDamage",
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
            weight_decay=0.01,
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
