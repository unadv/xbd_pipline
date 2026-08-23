"""Siamese-UNet (弱 baseline) 训练配置，与 changeos_paper_strict_r50_512_bs8_iter30k 对齐
(crop512, batch8, SGD 0.03 poly, 30000 iter, flip+rot90)，仅模型换成 SiameseUNet。
用于检验"ChangeOS 太强掩盖合成价值"假设：在更弱的 baseline 上重测 G3 vs G3p-HQ。
"""
import albumentations as A
import albumentations.pytorch


config = dict(
    model=dict(
        type="SiameseUNet",
        params=dict(
            encoder=dict(
                type="ResNetEncoder",
                params=dict(resnet_type="resnet50", pretrained=True, output_stride=32),
            ),
            decoder=dict(in_channels_list=(256, 512, 1024, 2048), out_channels=256),
        ),
    ),
    data=dict(
        train=dict(
            type="xView2",
            params=dict(
                dataset_dir="__SET_BY_CLI__",
                training=True,
                crop_size=512,
                stride=512,
                ignore_t2_bg=False,
                transforms=A.Compose([
                    A.RandomRotate90(p=0.5),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Normalize(),
                    A.pytorch.ToTensorV2(),
                ]),
                batch_size=8,
                num_workers=8,
                pin_memory=True,
                prefetch_factor=2,
                persistent_workers=False,
            ),
        ),
    ),
    learning_rate=dict(type="poly", params=dict(base_lr=0.03, power=0.9, max_iters=30000)),
    optimizer=dict(type="sgd", params=dict(momentum=0.9, weight_decay=1e-4)),
    train=dict(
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
