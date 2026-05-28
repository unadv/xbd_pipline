import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from common.io import read_jsonl

POSITIVE_LABELS = {2, 3, 4}
NEGATIVE_LABELS = {0, 1}


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return project_root / p


def _rgb_to_tensor(image: Image.Image) -> torch.Tensor:
    w, h = image.size
    data = torch.tensor(list(image.getdata()), dtype=torch.float32)
    data = data.view(h, w, 3).permute(2, 0, 1).contiguous() / 255.0
    return data


def map_damage_to_binary(mask: Image.Image) -> torch.Tensor:
    """Map xBD target labels to binary change mask.

    0/1 -> 0 (no-change)
    2/3/4 -> 1 (change)
    """
    w, h = mask.size
    labels = torch.tensor(list(mask.getdata()), dtype=torch.int64).view(h, w)
    binary = torch.zeros_like(labels, dtype=torch.float32)
    for value in POSITIVE_LABELS:
        binary = torch.where(labels == value, torch.ones_like(binary), binary)
    return binary.unsqueeze(0)


class Stage3ChangeDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        image_size: int = 512,
        augment: bool = False,
        project_root: Optional[str] = None,
    ):
        self.project_root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
        self.samples: List[Dict] = read_jsonl(manifest_path)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def _load_pair(self, sample: Dict):
        pre_path = _resolve_path(sample["pre_image"], self.project_root)
        post_path = _resolve_path(sample["post_image"], self.project_root)
        label_path = _resolve_path(sample["label_mask"], self.project_root)

        pre = Image.open(pre_path).convert("RGB")
        post = Image.open(post_path).convert("RGB")
        label = Image.open(label_path).convert("L")

        size = (self.image_size, self.image_size)
        pre = pre.resize(size, Image.BILINEAR)
        post = post.resize(size, Image.BILINEAR)
        label = label.resize(size, Image.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                pre = ImageOps.mirror(pre)
                post = ImageOps.mirror(post)
                label = ImageOps.mirror(label)
            if random.random() < 0.5:
                pre = ImageOps.flip(pre)
                post = ImageOps.flip(post)
                label = ImageOps.flip(label)

        pre_tensor = _rgb_to_tensor(pre) * 2.0 - 1.0
        post_tensor = _rgb_to_tensor(post) * 2.0 - 1.0
        input_tensor = torch.cat([pre_tensor, post_tensor], dim=0)
        target_mask = map_damage_to_binary(label)

        return input_tensor, target_mask

    def __getitem__(self, index: int) -> Dict:
        sample = self.samples[index]
        x, y = self._load_pair(sample)
        synth_seed = sample.get("synth_seed")
        synth_seed = -1 if synth_seed is None else int(synth_seed)
        return {
            "input_tensor": x,
            "target_mask": y,
            "sample_id": sample["sample_id"],
            "source_type": sample["source_type"],
            "split": sample["split"],
            "fewshot_level": sample.get("fewshot_level", "unknown"),
            "synth_seed": synth_seed,
        }
