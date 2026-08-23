"""xView2 + 经典 CutMix 训练增强（区域级、随机位置、硬标签区域替换）。

作为"块级混合"无生成增强基线，与实例级 copy-paste、生成式反事实形成对照梯度。
混合方式：从另一随机样本裁一个矩形区域，替换当前样本的 pre/post 影像与两个 mask
（dense 预测任务的 CutMix 即区域硬替换，不做 image-level 软标签）。

参考：Yun et al., "CutMix", ICCV 2019；xView2 用法见 Shen et al. (hard-class mixing)。
"""
from __future__ import annotations

import enum
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import ever as er

ROOT = Path(__file__).resolve().parents[2]
VENDOR_TORCHANGE = ROOT / "vendor" / "torchange"
if str(VENDOR_TORCHANGE) not in sys.path:
    sys.path.insert(0, str(VENDOR_TORCHANGE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not hasattr(enum, "StrEnum"):
    class _CompatStrEnum(str, enum.Enum):
        pass
    enum.StrEnum = _CompatStrEnum

from torchange.data.xView2 import xView2


@er.registry.DATASET.register(verbose=False)
class xView2CutMix(xView2):
    """xView2 wrapper applying classic CutMix during training.

    config 额外参数（data.train.params）：
      cutmix_prob  : 每个样本施加 CutMix 的概率（默认 0.5）
      cutmix_alpha : Beta(alpha, alpha) 控制裁剪框面积（默认 1.0，经典设置）
    """

    def __getitem__(self, idx):
        img, ann = super().__getitem__(idx)
        prob = float(getattr(self.cfg, "cutmix_prob", 0.5))
        if (not self.cfg.training) or random.random() >= prob or len(self) < 2:
            return img, ann

        j = random.randrange(len(self))
        img2, ann2 = super().__getitem__(j)

        alpha = float(getattr(self.cfg, "cutmix_alpha", 1.0))
        _, H, W = img.shape
        lam = float(np.random.beta(alpha, alpha))
        cut = math.sqrt(max(0.0, 1.0 - lam))
        cw, ch = int(W * cut), int(H * cut)
        if cw == 0 or ch == 0:
            return img, ann
        cx, cy = random.randint(0, W - 1), random.randint(0, H - 1)
        x1, x2 = max(0, cx - cw // 2), min(W, cx + cw // 2)
        y1, y2 = max(0, cy - ch // 2), min(H, cy + ch // 2)
        if x2 <= x1 or y2 <= y1:
            return img, ann

        img = img.clone()
        img[:, y1:y2, x1:x2] = img2[:, y1:y2, x1:x2]

        masks = [m.clone() for m in ann["masks"]]
        masks2 = ann2["masks"]
        for k in range(min(len(masks), len(masks2))):
            masks[k][y1:y2, x1:x2] = masks2[k][y1:y2, x1:x2]
        ann = dict(ann)
        ann["masks"] = masks
        return img, ann
