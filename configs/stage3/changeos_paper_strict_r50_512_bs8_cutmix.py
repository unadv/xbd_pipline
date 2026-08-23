"""ChangeOS BN-friendly (crop512+batch8) + 经典 CutMix 训练增强基线。

= changeos_paper_strict_r50_512_bs8.py 的 CutMix 版本：
  - data.train.type 改为 xView2CutMix（注册见 stages/stage3_changeos/xview2_cutmix.py）
  - 新增 cutmix_prob / cutmix_alpha
其余（crop512, batch8, SGD 0.03 poly, 60000 iters, loss）与 bs8 版完全一致，
用于 "real + CutMix" 增强对照（块级混合，对照实例级 copy-paste 与生成式反事实）。
"""
import copy
import albumentations as A
import albumentations.pytorch
from torchange.configs.changeos import cos_r50


config = dict(
    model=copy.deepcopy(cos_r50.config["model"]),
    data=dict(
        train=dict(
            type="xView2CutMix",
            params=dict(
                dataset_dir="__SET_BY_CLI__",
                training=True,
                crop_size=512,
                stride=512,
                ignore_t2_bg=False,
                # CutMix 参数
                cutmix_prob=0.5,
                cutmix_alpha=1.0,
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
        params=dict(base_lr=0.03, power=0.9, max_iters=60000),
    ),
    optimizer=dict(
        type="sgd",
        params=dict(momentum=0.9, weight_decay=1e-4),
    ),
    train=dict(
        forward_times=1,
        num_iters=60000,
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
