"""
Build a unified stage-1 building inpainting metadata set from multiple sources.

The output follows the Stage2InpaintDataset contract used by the current
inpainting training code:

  condition_image == target_image
  mask            == binary building/roof mask

Current adapters:
  - whu: 512 image/mask pairs under <split>/Image and <split>/Mask
  - processed: existing Stage2InpaintDataset-style image/mask metadata
  - inria: large image/mask pairs, converted into 512 patches when labels exist
  - zanzibar: summary only for now; COG window extraction needs rasterio/GDAL
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml")
    p.add_argument("--output_root", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_samples_per_dataset", type=int, default=None)
    return p.parse_args()


def load_config(path: str) -> Dict:
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def stable_split(key: str, val_fraction: float, seed: int) -> str:
    h = hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / float(0xFFFFFFFF)
    return "val" if bucket < val_fraction else "train"


def safe_stem(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def read_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def read_mask(path: Path) -> Image.Image:
    mask = Image.open(path).convert("L")
    arr = np.asarray(mask)
    arr = np.where(arr > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def mask_pixels(mask: Image.Image) -> int:
    return int(np.count_nonzero(np.asarray(mask)))


def write_sample(
    *,
    rgb: Image.Image,
    mask: Image.Image,
    out_root: Path,
    image_dir: Path,
    mask_dir: Path,
    image_rel_dir: str,
    mask_rel_dir: str,
    row_base: Dict,
    image_name: str,
    mask_name: str,
    min_mask_pixels: int,
) -> Optional[Dict]:
    n_px = mask_pixels(mask)
    if n_px < min_mask_pixels:
        return None
    rgb.save(image_dir / image_name)
    mask.save(mask_dir / mask_name)
    rel_img = f"{image_rel_dir}/{image_name}"
    row = {
        "condition_image": rel_img,
        "target_image": rel_img,
        "mask": f"{mask_rel_dir}/{mask_name}",
        "mask_pixels": n_px,
    }
    row.update(row_base)
    return row


def pair_by_stem(image_dir: Path, mask_dir: Path, image_exts: Iterable[str], mask_exts: Iterable[str]):
    masks: Dict[str, Path] = {}
    for ext in mask_exts:
        for p in sorted(mask_dir.glob(f"*{ext}")):
            masks[p.stem] = p
    for ext in image_exts:
        for img in sorted(image_dir.glob(f"*{ext}")):
            mask = masks.get(img.stem)
            yield img, mask


def process_xbd_pretrain(ds_cfg: Dict, common: Dict, out_dirs: Dict[str, Path]) -> Tuple[List[Dict], Dict]:
    """Stage1 adapter for xBD pre-disaster images paired with building_masks.

    Iterates over <split>/building_masks/*_post_disaster.png, finds the
    corresponding pre_disaster image, and emits Stage1 inpainting rows where
    condition_image == target_image == pre_disaster.
    """
    raw_root = resolve_path(ds_cfg["raw_root"])
    source_splits = ds_cfg.get("source_splits", ["train", "hold", "tier3"])
    images_subdir = ds_cfg.get("images_subdir", "images")
    masks_subdir = ds_cfg.get("masks_subdir", "building_masks")
    max_samples = ds_cfg.get("max_samples", common.get("max_samples_per_dataset"))
    rows: List[Dict] = []
    summary: Counter = Counter()
    by_source_split: Counter = Counter()
    by_split: Counter = Counter()

    for source_split in source_splits:
        split_root = raw_root / source_split
        mask_dir = split_root / masks_subdir
        image_dir = split_root / images_subdir
        if not mask_dir.exists():
            summary[f"missing_mask_dir_{source_split}"] += 1
            continue
        if not image_dir.exists():
            summary[f"missing_image_dir_{source_split}"] += 1
            continue
        for mask_path in sorted(mask_dir.glob("*_post_disaster.png")):
            if max_samples is not None and len(rows) >= int(max_samples):
                break
            stem = mask_path.stem  # e.g. event_00000001_post_disaster
            pre_stem = stem.replace("_post_disaster", "_pre_disaster")
            img_path = image_dir / f"{pre_stem}.png"
            if not img_path.exists():
                summary["skipped_missing_pre_image"] += 1
                continue
            summary["images_discovered"] += 1
            key = safe_stem(f"xbd_{source_split}_{pre_stem}")
            rgb = read_rgb(img_path)
            mask = read_mask(mask_path)
            if rgb.size != mask.size:
                mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
            split = stable_split(key, common["val_fraction"], common["seed"])
            row = write_sample(
                rgb=rgb,
                mask=mask,
                out_root=out_dirs["root"],
                image_dir=out_dirs["images"],
                mask_dir=out_dirs["masks"],
                image_rel_dir=common["image_rel_dir"],
                mask_rel_dir=common["mask_rel_dir"],
                row_base={
                    "prompt": common["prompt"],
                    "dataset": "xbd_pretrain",
                    "source_dataset": "xBD",
                    "source_split": source_split,
                    "split": split,
                    "image_id": key,
                    "source_image": os.path.relpath(img_path, out_dirs["root"]),
                    "source_mask": os.path.relpath(mask_path, out_dirs["root"]),
                },
                image_name=f"{key}.png",
                mask_name=f"{key}_building.png",
                min_mask_pixels=common["min_mask_pixels"],
            )
            if row is None:
                summary["skipped_small_mask"] += 1
                continue
            rows.append(row)
            by_source_split[source_split] += 1
            by_split[split] += 1
        if max_samples is not None and len(rows) >= int(max_samples):
            break

    report = {
        "type": "xbd_pretrain",
        "raw_root": str(raw_root),
        "source_splits": source_splits,
        "rows": len(rows),
        "by_source_split": dict(by_source_split),
        "by_split": dict(by_split),
        "summary": dict(summary),
    }
    return rows, report


def process_whu(ds_cfg: Dict, common: Dict, out_dirs: Dict[str, Path]) -> Tuple[List[Dict], Dict]:
    raw_root = resolve_path(ds_cfg["raw_root"])
    source_splits = ds_cfg.get("source_splits", ["train", "val", "test"])
    max_samples = ds_cfg.get("max_samples", common.get("max_samples_per_dataset"))
    rows: List[Dict] = []
    summary = Counter()
    by_source_split = Counter()
    by_split = Counter()

    for source_split in source_splits:
        image_dir = raw_root / source_split / ds_cfg.get("image_subdir", "Image")
        mask_dir = raw_root / source_split / ds_cfg.get("mask_subdir", "Mask")
        if not image_dir.exists():
            summary[f"missing_image_dir_{source_split}"] += 1
            continue
        if not mask_dir.exists():
            summary[f"missing_mask_dir_{source_split}"] += 1
        for img_path, mask_path in pair_by_stem(image_dir, mask_dir, [".png", ".jpg", ".tif"], [".png", ".jpg", ".tif"]):
            summary["images_discovered"] += 1
            if max_samples is not None and len(rows) >= int(max_samples):
                break
            if mask_path is None:
                summary["skipped_no_mask"] += 1
                continue
            key = f"whu_{source_split}_{img_path.stem}"
            rgb = read_rgb(img_path)
            mask = read_mask(mask_path)
            if rgb.size != mask.size:
                mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
            split = stable_split(key, common["val_fraction"], common["seed"])
            row = write_sample(
                rgb=rgb,
                mask=mask,
                out_root=out_dirs["root"],
                image_dir=out_dirs["images"],
                mask_dir=out_dirs["masks"],
                image_rel_dir=common["image_rel_dir"],
                mask_rel_dir=common["mask_rel_dir"],
                row_base={
                    "prompt": common["prompt"],
                    "dataset": "whu",
                    "source_dataset": "WHU-Building-Dataset",
                    "source_split": source_split,
                    "split": split,
                    "image_id": key,
                    "source_image": os.path.relpath(img_path, out_dirs["root"]),
                    "source_mask": os.path.relpath(mask_path, out_dirs["root"]),
                },
                image_name=f"{key}.png",
                mask_name=f"{key}_building.png",
                min_mask_pixels=common["min_mask_pixels"],
            )
            if row is None:
                summary["skipped_small_mask"] += 1
                continue
            rows.append(row)
            by_source_split[source_split] += 1
            by_split[split] += 1
        if max_samples is not None and len(rows) >= int(max_samples):
            break

    report = {
        "type": "whu",
        "raw_root": str(raw_root),
        "rows": len(rows),
        "by_source_split": dict(by_source_split),
        "by_split": dict(by_split),
        "summary": dict(summary),
    }
    return rows, report


def process_processed(ds_cfg: Dict, common: Dict, out_dirs: Dict[str, Path]) -> Tuple[List[Dict], Dict]:
    raw_root = resolve_path(ds_cfg["root"])
    metadata_path = resolve_path(ds_cfg.get("metadata_path", str(raw_root / "metadata.jsonl")))
    dataset_name = ds_cfg["name"]
    source_dataset = ds_cfg.get("source_dataset", dataset_name)
    max_samples = ds_cfg.get("max_samples", common.get("max_samples_per_dataset"))
    copy_files = ds_cfg.get("copy", True)
    rows: List[Dict] = []
    summary = Counter()
    by_split = Counter()

    with metadata_path.open("r", encoding="utf-8-sig") as f:
        source_rows = [json.loads(line) for line in f if line.strip()]

    for src in source_rows:
        if max_samples is not None and len(rows) >= int(max_samples):
            break
        summary["rows_discovered"] += 1
        image_rel = src["condition_image"]
        target_rel = src.get("target_image", image_rel)
        mask_rel = src.get("mask", src.get("mask_image"))
        if mask_rel is None:
            summary["skipped_no_mask_field"] += 1
            continue
        if target_rel != image_rel:
            summary["target_differs_from_condition"] += 1

        img_path = raw_root / image_rel
        mask_path = raw_root / mask_rel
        if not img_path.exists():
            summary["skipped_missing_image"] += 1
            continue
        if not mask_path.exists():
            summary["skipped_missing_mask"] += 1
            continue

        key = safe_stem(f"{dataset_name}_{src.get('image_id', Path(image_rel).stem)}")
        split = src.get("split") or stable_split(key, common["val_fraction"], common["seed"])

        mask = read_mask(mask_path)
        n_px = mask_pixels(mask)
        if n_px < common["min_mask_pixels"]:
            summary["skipped_small_mask"] += 1
            continue

        if copy_files:
            image_name = f"{key}{Path(image_rel).suffix.lower() or '.png'}"
            if image_name.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg")):
                image_name = f"{key}.png"
            mask_name = f"{key}_building.png"
            rgb = read_rgb(img_path)
            if rgb.size != mask.size:
                mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
            rgb.save(out_dirs["images"] / image_name)
            mask.save(out_dirs["masks"] / mask_name)
            rel_img = f"{common['image_rel_dir']}/{image_name}"
            rel_mask = f"{common['mask_rel_dir']}/{mask_name}"
        else:
            rel_img = os.path.relpath(img_path, out_dirs["root"])
            rel_mask = os.path.relpath(mask_path, out_dirs["root"])
            summary["referenced_in_place"] += 1

        row = {
            "condition_image": rel_img,
            "target_image": rel_img,
            "mask": rel_mask,
            "mask_pixels": n_px,
            "prompt": src.get("prompt") or common["prompt"],
            "dataset": dataset_name,
            "source_dataset": source_dataset,
            "source_split": src.get("source_split", split),
            "split": split,
            "image_id": key,
        }
        rows.append(row)
        by_split[split] += 1

    report = {
        "type": "processed",
        "name": dataset_name,
        "root": str(raw_root),
        "metadata_path": str(metadata_path),
        "rows": len(rows),
        "by_split": dict(by_split),
        "summary": dict(summary),
    }
    return rows, report


def find_inria_dirs(raw_root: Path) -> Tuple[List[Path], List[Path]]:
    image_dirs = [
        raw_root / "data/train/images",
        raw_root / "train/images",
        raw_root / "images",
    ]
    mask_dirs = [
        raw_root / "data/train/gt",
        raw_root / "data/train/labels",
        raw_root / "data/train/masks",
        raw_root / "train/gt",
        raw_root / "train/labels",
        raw_root / "train/masks",
        raw_root / "gt",
        raw_root / "labels",
        raw_root / "masks",
    ]
    return [p for p in image_dirs if p.exists()], [p for p in mask_dirs if p.exists()]


def process_inria(ds_cfg: Dict, common: Dict, out_dirs: Dict[str, Path]) -> Tuple[List[Dict], Dict]:
    raw_root = resolve_path(ds_cfg["raw_root"])
    tile_size = int(ds_cfg.get("tile_size", 512))
    stride = int(ds_cfg.get("stride", tile_size))
    max_tiles_per_image = ds_cfg.get("max_tiles_per_image")
    max_samples = ds_cfg.get("max_samples", common.get("max_samples_per_dataset"))
    image_dirs, mask_dirs = find_inria_dirs(raw_root)
    rows: List[Dict] = []
    summary = Counter()
    by_split = Counter()

    masks: Dict[str, Path] = {}
    for mask_dir in mask_dirs:
        for ext in [".tif", ".tiff", ".png", ".jpg"]:
            for p in sorted(mask_dir.glob(f"*{ext}")):
                masks[p.stem] = p

    for image_dir in image_dirs:
        for ext in [".tif", ".tiff", ".png", ".jpg"]:
            for img_path in sorted(image_dir.glob(f"*{ext}")):
                summary["images_discovered"] += 1
                mask_path = masks.get(img_path.stem)
                if mask_path is None:
                    summary["skipped_no_mask"] += 1
                    continue
                rgb = read_rgb(img_path)
                mask = read_mask(mask_path)
                if rgb.size != mask.size:
                    mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
                width, height = rgb.size
                tile_count = 0
                for top in range(0, max(1, height - tile_size + 1), stride):
                    for left in range(0, max(1, width - tile_size + 1), stride):
                        if max_samples is not None and len(rows) >= int(max_samples):
                            break
                        if max_tiles_per_image is not None and tile_count >= int(max_tiles_per_image):
                            break
                        box = (left, top, left + tile_size, top + tile_size)
                        if box[2] > width or box[3] > height:
                            continue
                        mask_tile = mask.crop(box)
                        if mask_pixels(mask_tile) < common["min_mask_pixels"]:
                            summary["skipped_small_mask"] += 1
                            continue
                        rgb_tile = rgb.crop(box)
                        key = f"inria_{img_path.stem}_{left}_{top}"
                        split = stable_split(key, common["val_fraction"], common["seed"])
                        row = write_sample(
                            rgb=rgb_tile,
                            mask=mask_tile,
                            out_root=out_dirs["root"],
                            image_dir=out_dirs["images"],
                            mask_dir=out_dirs["masks"],
                            image_rel_dir=common["image_rel_dir"],
                            mask_rel_dir=common["mask_rel_dir"],
                            row_base={
                                "prompt": common["prompt"],
                                "dataset": "inria",
                                "source_dataset": "INRIA-Aerial-Image-Labeling",
                                "source_split": "train",
                                "split": split,
                                "image_id": key,
                                "tile_left": left,
                                "tile_top": top,
                                "tile_size": tile_size,
                                "source_image": os.path.relpath(img_path, out_dirs["root"]),
                                "source_mask": os.path.relpath(mask_path, out_dirs["root"]),
                            },
                            image_name=f"{key}.png",
                            mask_name=f"{key}_building.png",
                            min_mask_pixels=common["min_mask_pixels"],
                        )
                        if row is not None:
                            rows.append(row)
                            by_split[split] += 1
                            tile_count += 1
                    if max_samples is not None and len(rows) >= int(max_samples):
                        break
                    if max_tiles_per_image is not None and tile_count >= int(max_tiles_per_image):
                        break
                summary["tiles_written"] += tile_count
            if max_samples is not None and len(rows) >= int(max_samples):
                break

    report = {
        "type": "inria",
        "raw_root": str(raw_root),
        "rows": len(rows),
        "image_dirs": [str(p) for p in image_dirs],
        "mask_dirs": [str(p) for p in mask_dirs],
        "masks_indexed": len(masks),
        "by_split": dict(by_split),
        "summary": dict(summary),
    }
    return rows, report


def summarize_zanzibar(ds_cfg: Dict) -> Dict:
    raw_root = resolve_path(ds_cfg["raw_root"])
    tifs = sorted(raw_root.glob("**/*.tif"))
    geojsons = sorted(raw_root.glob("**/*.geojson"))
    parts = sorted(raw_root.glob("**/*.part"))
    complete_ids = sorted({p.stem for p in tifs}.intersection({p.stem for p in geojsons}))
    return {
        "type": "zanzibar",
        "raw_root": str(raw_root),
        "rows": 0,
        "status": "summary_only_cog_window_extraction_requires_rasterio_or_gdal",
        "tif_count": len(tifs),
        "geojson_count": len(geojsons),
        "part_count": len(parts),
        "complete_image_geojson_ids": complete_ids[:20],
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.output_root:
        cfg["output_root"] = args.output_root
    if args.overwrite:
        cfg["overwrite"] = True
    if args.max_samples_per_dataset is not None:
        cfg["max_samples_per_dataset"] = args.max_samples_per_dataset

    out_root = resolve_path(cfg["output_root"])
    image_rel_dir = cfg.get("output_image_subdir", "images")
    mask_rel_dir = cfg.get("mask_subdir", "masks")
    image_dir = out_root / image_rel_dir
    mask_dir = out_root / mask_rel_dir
    meta_path = out_root / cfg.get("metadata_name", "metadata.jsonl")
    summary_path = out_root / cfg.get("summary_name", "summary.json")

    if (meta_path.exists() or image_dir.exists() or mask_dir.exists()) and not cfg.get("overwrite", False):
        raise SystemExit(f"Refusing to overwrite existing output: {out_root}. Set overwrite: true or pass --overwrite.")
    if image_dir.exists():
        shutil.rmtree(image_dir)
    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    common = {
        "prompt": cfg.get("prompt", ""),
        "seed": int(cfg.get("seed", 42)),
        "val_fraction": float(cfg.get("val_fraction", 0.05)),
        "min_mask_pixels": int(cfg.get("min_mask_pixels", 16)),
        "max_samples_per_dataset": cfg.get("max_samples_per_dataset"),
        "image_rel_dir": image_rel_dir,
        "mask_rel_dir": mask_rel_dir,
    }
    out_dirs = {"root": out_root, "images": image_dir, "masks": mask_dir}

    rows: List[Dict] = []
    dataset_reports = []
    for ds_cfg in cfg.get("datasets", []):
        ds_type = ds_cfg["type"]
        if ds_type == "whu":
            ds_rows, report = process_whu(ds_cfg, common, out_dirs)
            rows.extend(ds_rows)
            dataset_reports.append(report)
        elif ds_type == "xbd_pretrain":
            ds_rows, report = process_xbd_pretrain(ds_cfg, common, out_dirs)
            rows.extend(ds_rows)
            dataset_reports.append(report)
        elif ds_type == "processed":
            ds_rows, report = process_processed(ds_cfg, common, out_dirs)
            rows.extend(ds_rows)
            dataset_reports.append(report)
        elif ds_type == "inria":
            ds_rows, report = process_inria(ds_cfg, common, out_dirs)
            rows.extend(ds_rows)
            dataset_reports.append(report)
        elif ds_type == "zanzibar":
            dataset_reports.append(summarize_zanzibar(ds_cfg))
        else:
            raise ValueError(f"unknown dataset type: {ds_type}")

    with meta_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_dataset = Counter(row["dataset"] for row in rows)
    by_split = Counter(row["split"] for row in rows)
    report = {
        "config_path": cfg["_config_path"],
        "output_root": str(out_root),
        "metadata_path": str(meta_path),
        "total_samples": len(rows),
        "by_dataset": dict(by_dataset),
        "by_split": dict(by_split),
        "datasets": dataset_reports,
        "min_mask_pixels": common["min_mask_pixels"],
        "val_fraction": common["val_fraction"],
    }
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
