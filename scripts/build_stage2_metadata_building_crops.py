import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import write_jsonl


# xBD damage RGB colors
COLOR_MAP = {
    (180, 169, 150): "no_damage",
    (12, 185, 193): "minor_damage",
    (244, 137, 36): "major_damage",
    (248, 90, 64): "destroyed",
}

GRAY_LABEL_MAP = {
    1: "no_damage",
    2: "minor_damage",
    3: "major_damage",
    4: "destroyed",
}

SEVERITY_ORDER = ["no_damage", "minor_damage", "major_damage", "destroyed"]
SEVERITY_RANK = {name: i for i, name in enumerate(SEVERITY_ORDER)}


def parse_args():
    p = argparse.ArgumentParser(description="Build stage2 metadata by cropping single-building instances.")
    p.add_argument("--data_root", type=str, default="data_store/train")
    p.add_argument("--images_subdir", type=str, default="images")
    p.add_argument("--building_masks_subdir", type=str, default="building_masks")
    p.add_argument("--damage_masks_subdir", type=str, default="masks")
    p.add_argument("--output_root", type=str, default="data_store/stage2_building/train")
    p.add_argument("--output", type=str, default=None, help="Defaults to <output_root>/metadata.jsonl")
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--min_coverage", type=float, default=0.01)
    p.add_argument("--min_component_area", type=int, default=36)
    p.add_argument("--min_component_side", type=int, default=0, help="Min bbox side length.")
    p.add_argument("--max_component_area", type=int, default=0, help="0 means no max.")
    p.add_argument("--max_components_per_image", type=int, default=0, help="0 means no limit.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pre_suffix", type=str, default="_pre_disaster")
    p.add_argument("--post_suffix", type=str, default="_post_disaster")
    p.add_argument("--ext", type=str, default=".png")
    p.add_argument(
        "--damage_label_mode",
        type=str,
        default="majority",
        choices=["majority", "damaged_majority", "max_severity"],
        help="How to choose per-building damage label from damage mask.",
    )
    p.add_argument(
        "--building_mask_mode",
        type=str,
        default="auto",
        choices=["auto", "binary_cc", "instance_id"],
        help="How to extract instances from building masks.",
    )
    p.add_argument(
        "--instance_id_min_unique",
        type=int,
        default=64,
        help="Auto mode: min unique values to treat mask as instance-id.",
    )
    p.add_argument("--vlm_manifest", type=str, default=None, help="Optional JSONL for VLM crops.")
    p.add_argument("--vlm_min_area", type=int, default=0, help="Min building area for VLM eligibility.")
    p.add_argument("--vlm_min_side", type=int, default=0, help="Min side length for VLM eligibility.")
    p.add_argument(
        "--vlm_key",
        type=str,
        default="condition_image",
        choices=["condition_image", "crop_id"],
        help="Which key to use for VLM manifest file_name.",
    )
    return p.parse_args()


def _parse_disaster_type(name: str, pre_suffix: str, post_suffix: str) -> Optional[str]:
    stem = Path(name).stem
    if "__" in stem:
        stem = stem.split("__", 1)[0]
    if stem.endswith(pre_suffix):
        stem = stem[: -len(pre_suffix)]
    elif stem.endswith(post_suffix):
        stem = stem[: -len(post_suffix)]
    if stem.endswith("_target"):
        stem = stem[: -len("_target")]
    if "_" in stem:
        stem = stem.rsplit("_", 1)[0]
    stem = stem.replace("-", " ").strip()
    return stem or None


def _clamp_crop(cx: int, cy: int, crop_size: int, w: int, h: int) -> Tuple[int, int, int, int]:
    half = crop_size // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = x1 + crop_size
    y2 = y1 + crop_size
    if x2 > w:
        x2 = w
        x1 = w - crop_size
    if y2 > h:
        y2 = h
        y1 = h - crop_size
    x1 = max(0, x1)
    y1 = max(0, y1)
    return x1, y1, x2, y2


def _coverage(mask_np: np.ndarray) -> float:
    total = mask_np.size
    if total == 0:
        return 0.0
    nz = int(np.count_nonzero(mask_np))
    return float(nz) / float(total)


def _build_composite(pre_img: Image.Image, post_img: Image.Image, mask: Image.Image) -> Image.Image:
    return Image.composite(post_img, pre_img, mask)


def _load_mask_gray(path: Path, size: Tuple[int, int]) -> np.ndarray:
    img = Image.open(path)
    if img.size != size:
        img = img.resize(size, Image.NEAREST)
    if img.mode not in ("L", "I", "I;16", "I;16B", "I;16L"):
        img = img.convert("L")
    arr = np.asarray(img)
    if arr.ndim != 2:
        arr = np.asarray(img.convert("L"))
    return arr.astype(np.int32, copy=False)


def _load_mask_rgb(path: Path, size: Tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.NEAREST)
    return np.asarray(img, dtype=np.uint8)


def _instance_masks_from_building(mask_np: np.ndarray, mode: str, min_unique: int) -> List[np.ndarray]:
    if mode == "instance_id":
        ids = [v for v in np.unique(mask_np).tolist() if v != 0]
        return [(mask_np == v) for v in ids]

    if mode == "binary_cc":
        binary = mask_np > 0
    else:
        # auto
        uniq = np.unique(mask_np)
        if len(uniq) >= min_unique and len(uniq) <= 50000 and not (set(uniq.tolist()) <= {0, 1, 255}):
            ids = [v for v in uniq.tolist() if v != 0]
            return [(mask_np == v) for v in ids]
        binary = mask_np > 0

    if not np.any(binary):
        return []
    try:
        from skimage.measure import label, regionprops
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scikit-image is required for component extraction. Install the project environment first."
        ) from exc
    labels = label(binary.astype(np.uint8))
    out = []
    for region in regionprops(labels):
        comp = region.image.astype(bool)
        mask = np.zeros_like(binary, dtype=bool)
        minr, minc, maxr, maxc = region.bbox
        mask[minr:maxr, minc:maxc][comp] = True
        out.append(mask)
    return out


def _choose_label(counts: Dict[str, int], mode: str) -> str:
    total = sum(counts.values())
    if total <= 0:
        return "no_damage"
    if mode == "max_severity":
        for label in reversed(SEVERITY_ORDER):
            if counts.get(label, 0) > 0:
                return label
    if mode == "damaged_majority":
        damaged = {k: counts[k] for k in ("minor_damage", "major_damage", "destroyed")}
        if sum(damaged.values()) > 0:
            return max(damaged.items(), key=lambda kv: (kv[1], SEVERITY_RANK[kv[0]]))[0]
        return "no_damage"
    return max(counts.items(), key=lambda kv: (kv[1], SEVERITY_RANK[kv[0]]))[0]


def _count_damage(
    damage_rgb: Optional[np.ndarray],
    damage_gray: Optional[np.ndarray],
    building_mask: np.ndarray,
    mode: str,
) -> str:
    counts = {label: 0 for label in COLOR_MAP.values()}
    if damage_rgb is not None:
        for color, label in COLOR_MAP.items():
            color_np = np.array(color, dtype=np.uint8)
            mask = np.all(damage_rgb == color_np, axis=-1)
            counts[label] = int((mask & building_mask).sum())
    if sum(counts.values()) == 0 and damage_gray is not None:
        vals, cnts = np.unique(damage_gray[building_mask], return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            label = GRAY_LABEL_MAP.get(int(v))
            if label:
                counts[label] += int(c)
    return _choose_label(counts, mode)


def _find_mask(mask_dir: Path, post_stem: str, pre_stem: str) -> Optional[Path]:
    candidates = [
        mask_dir / f"{post_stem}.png",
        mask_dir / f"{post_stem}_rgb.png",
        mask_dir / f"{post_stem}_mask.png",
        mask_dir / f"{post_stem}_buildings.png",
        mask_dir / f"{pre_stem}.png",
        mask_dir / f"{pre_stem}_rgb.png",
        mask_dir / f"{pre_stem}_mask.png",
        mask_dir / f"{pre_stem}_buildings.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    image_dir = data_root / args.images_subdir
    building_mask_dir = data_root / args.building_masks_subdir
    damage_mask_dir = data_root / args.damage_masks_subdir

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_meta = Path(args.output) if args.output else (output_root / "metadata.jsonl")

    out_images = output_root / "images"
    out_masks = output_root / "masks"
    out_comps = output_root / "target_composite"
    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)
    out_comps.mkdir(parents=True, exist_ok=True)

    if not image_dir.exists():
        raise FileNotFoundError(f"images directory not found: {image_dir}")
    if not building_mask_dir.exists():
        raise FileNotFoundError(f"building masks directory not found: {building_mask_dir}")

    rng = random.Random(args.seed)
    rows = []
    vlm_rows = []

    post_images = sorted([p for p in image_dir.glob(f"*{args.post_suffix}{args.ext}") if p.is_file()])
    for post_path in post_images:
        pre_name = post_path.name.replace(args.post_suffix, args.pre_suffix)
        pre_path = image_dir / pre_name
        if not pre_path.exists():
            continue

        post_stem = post_path.stem
        pre_stem = pre_path.stem

        building_mask_path = _find_mask(building_mask_dir, post_stem, pre_stem)
        if building_mask_path is None:
            continue

        damage_mask_path = _find_mask(damage_mask_dir, post_stem, pre_stem) if damage_mask_dir.exists() else None

        pre_img = Image.open(pre_path).convert("RGB")
        post_img = Image.open(post_path).convert("RGB")
        w, h = pre_img.size

        building_gray = _load_mask_gray(building_mask_path, (w, h))
        instance_masks = _instance_masks_from_building(
            building_gray, args.building_mask_mode, args.instance_id_min_unique
        )
        if not instance_masks:
            continue

        damage_rgb = None
        damage_gray = None
        if damage_mask_path is not None:
            damage_rgb = _load_mask_rgb(damage_mask_path, (w, h))
            damage_gray = _load_mask_gray(damage_mask_path, (w, h))

        if args.max_components_per_image and len(instance_masks) > args.max_components_per_image:
            rng.shuffle(instance_masks)
            instance_masks = instance_masks[: args.max_components_per_image]

        for bi, inst_mask in enumerate(instance_masks):
            if not np.any(inst_mask):
                continue
            ys, xs = np.where(inst_mask)
            minr, maxr = int(ys.min()), int(ys.max()) + 1
            minc, maxc = int(xs.min()), int(xs.max()) + 1
            area = int(inst_mask.sum())
            side_min = min(maxr - minr, maxc - minc)
            if area < args.min_component_area:
                continue
            if args.max_component_area and area > args.max_component_area:
                continue
            if args.min_component_side and side_min < args.min_component_side:
                continue

            cx = (minc + maxc) // 2
            cy = (minr + maxr) // 2
            crop_size = args.crop_size
            if crop_size > w or crop_size > h:
                crop_size = min(w, h)
            left, top, right, bottom = _clamp_crop(cx, cy, crop_size, w, h)

            pre_c = pre_img.crop((left, top, right, bottom))
            post_c = post_img.crop((left, top, right, bottom))
            mask_c = inst_mask[top:bottom, left:right]
            if _coverage(mask_c) < args.min_coverage:
                continue

            crop_id = f"{post_stem}__bldg_{bi:05d}"
            pre_out = out_images / f"{crop_id}{args.pre_suffix}{args.ext}"
            post_out = out_images / f"{crop_id}{args.post_suffix}{args.ext}"
            mask_out = out_masks / f"{crop_id}_mask.png"
            comp_out = out_comps / f"{crop_id}_composite.png"

            pre_c.save(pre_out)
            post_c.save(post_out)
            mask_img = Image.fromarray((mask_c > 0).astype(np.uint8) * 255, mode="L")
            mask_img.save(mask_out)
            comp_img = _build_composite(pre_c, post_c, mask_img)
            comp_img.save(comp_out)

            damage_label = "unknown"
            if damage_rgb is not None or damage_gray is not None:
                damage_label = _count_damage(damage_rgb, damage_gray, inst_mask, args.damage_label_mode)

            disaster_type = _parse_disaster_type(post_path.name, args.pre_suffix, args.post_suffix)

            condition_rel = f"images/{pre_out.name}"
            target_rel = f"images/{post_out.name}"
            mask_rel = f"masks/{mask_out.name}"
            comp_rel = f"target_composite/{comp_out.name}"

            row = {
                "condition_image": condition_rel,
                "target_image": target_rel,
                "mask": mask_rel,
                "prompt": "",
                "target_composite": comp_rel,
                "crop_id": crop_id,
                "source_pre": f"{args.images_subdir}/{pre_path.name}",
                "source_post": f"{args.images_subdir}/{post_path.name}",
                "source_building_mask": f"{args.building_masks_subdir}/{building_mask_path.name}",
                "disaster_type": disaster_type,
                "damage_label": damage_label,
                "damage_label_mode": args.damage_label_mode,
                "bbox": [int(left), int(top), int(right), int(bottom)],
                "area": area,
            }
            if damage_mask_path is not None:
                row["source_damage_mask"] = f"{args.damage_masks_subdir}/{damage_mask_path.name}"
            rows.append(row)

            vlm_area_ok = area >= max(1, args.vlm_min_area)
            side_min = min(maxr - minr, maxc - minc)
            vlm_side_ok = side_min >= max(1, args.vlm_min_side)
            if args.vlm_manifest and vlm_area_ok and vlm_side_ok:
                if args.vlm_key == "crop_id":
                    key_value = crop_id
                else:
                    key_value = condition_rel
                vlm_rows.append(
                    {
                        "file_name": key_value,
                        "crop_id": crop_id,
                        "condition_image": condition_rel,
                        "disaster_type": disaster_type,
                        "damage_label": damage_label,
                        "area": area,
                        "bbox": [int(left), int(top), int(right), int(bottom)],
                    }
                )

    n = write_jsonl(str(output_meta), rows)
    print(f"metadata written: {output_meta} ({n} rows)")
    if args.vlm_manifest:
        m = write_jsonl(str(Path(args.vlm_manifest)), vlm_rows)
        print(f"vlm manifest written: {args.vlm_manifest} ({m} rows)")


if __name__ == "__main__":
    main()
