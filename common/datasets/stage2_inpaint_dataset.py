import os
import os.path
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from common.io import read_jsonl


def _join_path(base: Path, rel: str) -> Path:
    """Join base + rel without resolving symlinks (avoids ../ + symlink path issues)."""
    return Path(os.path.normpath(os.path.join(str(base), rel)))


class Stage2InpaintDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        metadata_path: str,
        tokenizer,
        size: int = 512,
        center_crop: bool = False,
        mask_aware_crop: bool = False,
        min_mask_pixels_in_crop: int = 100,
    ):
        self.data_root = Path(data_root)
        self.samples = read_jsonl(metadata_path)
        self.tokenizer = tokenizer
        self.size = size
        self.center_crop = center_crop
        self.mask_aware_crop = mask_aware_crop
        self.min_mask_pixels_in_crop = min_mask_pixels_in_crop
        self.image_resize = transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR)
        self.mask_resize = transforms.Resize(size, interpolation=transforms.InterpolationMode.NEAREST)
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize([0.5], [0.5])

    def __len__(self) -> int:
        return len(self.samples)

    def _mask_aware_crop_params(self, mask_pil: Image.Image) -> Tuple[int, int]:
        """Return (top_i, left_j) such that the crop contains the masked region.
        Strategy: jitter around mask centroid; retry up to 10 times to meet
        min_mask_pixels_in_crop. Falls back to last attempt if no try succeeds.
        """
        W, H = mask_pil.size
        if H <= self.size or W <= self.size:
            return 0, 0

        mask_arr = np.asarray(mask_pil) > 128
        if not mask_arr.any():
            i = random.randint(0, H - self.size)
            j = random.randint(0, W - self.size)
            return i, j

        ys, xs = np.where(mask_arr)
        cy, cx = int(ys.mean()), int(xs.mean())

        jitter = self.size // 4
        i = j = 0
        for _ in range(10):
            oy = random.randint(-jitter, jitter)
            ox = random.randint(-jitter, jitter)
            i = max(0, min(H - self.size, cy - self.size // 2 + oy))
            j = max(0, min(W - self.size, cx - self.size // 2 + ox))
            if mask_arr[i:i + self.size, j:j + self.size].sum() >= self.min_mask_pixels_in_crop:
                return i, j
        return i, j

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        condition_path = _join_path(self.data_root, sample["condition_image"])
        target_path = _join_path(self.data_root, sample.get("target_composite", sample["target_image"]))
        mask_path = _join_path(self.data_root, sample["mask"])
        prompt = sample["prompt"]

        condition = Image.open(condition_path).convert("RGB")
        target = Image.open(target_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.mask_aware_crop:
            i, j = self._mask_aware_crop_params(mask)
            condition = TF.crop(condition, i, j, self.size, self.size)
            target = TF.crop(target, i, j, self.size, self.size)
            mask = TF.crop(mask, i, j, self.size, self.size)
        else:
            condition = self.image_resize(condition)
            target = self.image_resize(target)
            mask = self.mask_resize(mask)

            if self.center_crop:
                condition = TF.center_crop(condition, [self.size, self.size])
                target = TF.center_crop(target, [self.size, self.size])
                mask = TF.center_crop(mask, [self.size, self.size])
            else:
                i, j, h, w = transforms.RandomCrop.get_params(condition, output_size=(self.size, self.size))
                condition = TF.crop(condition, i, j, h, w)
                target = TF.crop(target, i, j, h, w)
                mask = TF.crop(mask, i, j, h, w)

        condition_values = self.norm(self.to_tensor(condition))
        pixel_values = self.norm(self.to_tensor(target))
        mask_values = (self.to_tensor(mask) > 0.5).float()

        input_ids = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": pixel_values,
            "condition_values": condition_values,
            "mask_values": mask_values,
            "input_ids": input_ids,
        }


def collate_stage2(examples: List[Dict]) -> Dict:
    import torch

    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
        "condition_values": torch.stack([e["condition_values"] for e in examples]),
        "mask_values": torch.stack([e["mask_values"] for e in examples]),
        "input_ids": torch.stack([e["input_ids"] for e in examples]),
    }
