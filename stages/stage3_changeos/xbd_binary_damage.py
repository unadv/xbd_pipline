from __future__ import annotations

import enum
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import ever as er
import torch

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


def _remap_post_mask_binary_damage(mask: torch.Tensor) -> torch.Tensor:
    """Map xView2 post-disaster labels to 3 states: bg / intact / damaged."""
    remapped = torch.zeros_like(mask)
    remapped = torch.where(mask == 1, torch.ones_like(remapped), remapped)
    remapped = torch.where((mask >= 2) & (mask <= 4), torch.full_like(remapped, 2), remapped)
    remapped = torch.where(mask == 255, torch.full_like(remapped, 255), remapped)
    return remapped


@er.registry.DATASET.register(verbose=False)
class xView2BinaryDamage(xView2):
    """xView2 wrapper collapsing post-disaster damage labels into binary damage."""

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        img, ann = super().__getitem__(idx)
        masks: List[torch.Tensor] = list(ann["masks"])
        if masks:
            masks[-1] = _remap_post_mask_binary_damage(masks[-1])
            ann = dict(ann)
            ann["masks"] = masks
        return img, ann
