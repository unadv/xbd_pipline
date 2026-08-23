#!/usr/bin/env python3
"""FLUX.2 损毁 mask 数据 operator —— 5 通道 one-hot,绕过 VAE 与默认 BILINEAR。

关键设计(对应 ③ 的三个坑):
- 坑1 crop 同步:DiffSynth 默认 `ImageCropAndResize` 用 **center_crop(确定性)** + 无 D4,
  故 image/edit_image/mask 同尺寸输入 → 几何天然一致。本 operator **继承同一 get_height_width
  + 同一 center_crop 几何**,只把插值换成 NEAREST → 与图像路径逐像素对齐,无需共享随机态。
- 坑2 调色板:直接 `np.array(Image.open(p))` 取原始索引值(不 convert('RGB')),
  `assert ndim==2 and max<=4` 拦截被存成 RGB/异常的 mask。
- 坑3 BILINEAR:本 operator 完全替换默认路径(经 special_operator_map 注入),
  不进 default_image_operator 的 resize,故不会被 BILINEAR 破坏。
"""
import os
import numpy as np
import torch
import torchvision
from PIL import Image
from diffsynth.core.data.operators import ImageCropAndResize


class MaskCropResizeOneHot(ImageCropAndResize):
    def __init__(self, base_path="", num_classes=5,
                 height=None, width=None, max_pixels=None,
                 height_division_factor=16, width_division_factor=16,
                 expect_input_size=None):
        super().__init__(height=height, width=width, max_pixels=max_pixels,
                         height_division_factor=height_division_factor,
                         width_division_factor=width_division_factor)
        self.base_path = base_path
        self.num_classes = num_classes
        # (w, h) 原始输入尺寸,钉死"mask 与 image 同尺寸"—— round()/scale 才逐位一致,
        # 否则 center_crop 偏一两像素、loss 照降、极难发现(同转置错排一族)。
        self.expect_input_size = tuple(expect_input_size) if expect_input_size is not None else None

    # 与父类 crop_and_resize 逐行相同,仅 BILINEAR -> NEAREST
    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height * scale), round(width * scale)),
            interpolation=torchvision.transforms.InterpolationMode.NEAREST,  # <-- 唯一区别
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image

    def __call__(self, path: str):
        p = path if os.path.isabs(path) else os.path.join(self.base_path, path)
        arr = np.array(Image.open(p))  # 调色板安全:取原始索引,不 convert('RGB')
        assert arr.ndim == 2 and int(arr.max()) <= self.num_classes - 1, \
            f"bad mask {p}: shape={arr.shape} max={arr.max()} (被存成RGB/彩色? 应是0-{self.num_classes-1}单通道)"
        img = Image.fromarray(arr.astype(np.uint8))  # 'L' 模式,保留 0-4 值
        if self.expect_input_size is not None:
            assert img.size == self.expect_input_size, \
                f"mask 原始尺寸 {img.size} != 期望 {self.expect_input_size} (与 image 不同尺寸 → center_crop 会偏移错位)"
        img = self.crop_and_resize(img, *self.get_height_width(img))  # NEAREST resize + center_crop(单通道 PIL)
        idx = torch.from_numpy(np.array(img)).long()  # (H,W),NEAREST 后仍是整数 0-4
        onehot = torch.nn.functional.one_hot(idx, self.num_classes)  # (H,W,5); one_hot 对负索引会报错 → 兜住 nan/负值
        onehot = onehot.permute(2, 0, 1).contiguous().float()  # (5,H,W)
        assert (onehot.sum(0) == 1).all(), "one-hot 完备性失败:存在像素非恰好一个通道为1(等级越界/off-by-one/上游污染)"
        return onehot
