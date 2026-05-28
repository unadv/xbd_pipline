"""
Build Stage2 inpainting metadata from SpaceNet2 building footprints.

The output follows Stage2InpaintDataset fields:
  condition_image : relative path to RGB-PanSharpen image
  target_image    : same as condition_image for building-domain reconstruction
  mask            : relative path to binary building mask inside output_root
  prompt          : text condition, usually "satellite image of buildings"

The script intentionally avoids rasterio/shapely. It expects SpaceNet pixel-coordinate
building GeoJSON files and rasterizes polygons with cv2.fillPoly.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import tifffile
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


IMAGE_KEY_RE = re.compile(r"(AOI_\d+_[A-Za-z0-9-]+_img\d+)")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default="configs/stage2/pretrain/spacenet2_building_inpaint_metadata.yaml")
    p.add_argument("--raw_root", type=str, default=None)
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_images_per_aoi", type=int, default=None)
    p.add_argument("--aois", nargs="+", default=None, help="Optional AOI prefixes, e.g. AOI_2_Vegas AOI_3_Paris")
    return p.parse_args()


def load_config(path: str) -> Dict:
    cfg_path = ROOT / path if not Path(path).is_absolute() else Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(cfg_path)
    return cfg


def image_key(path: Path) -> Optional[str]:
    m = IMAGE_KEY_RE.search(path.stem)
    return m.group(1) if m else None


def aoi_name_from_key(key: str) -> str:
    # AOI_2_Vegas_img4386 -> AOI_2_Vegas
    return key.rsplit("_img", 1)[0]


def stable_val_split(key: str, val_fraction: float, seed: int) -> str:
    h = hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / float(0xFFFFFFFF)
    return "val" if bucket < val_fraction else "train"


def find_images(
    raw_root: Path,
    image_subdir: str,
    max_images_per_aoi: Optional[int],
    aois: Optional[List[str]] = None,
) -> List[Path]:
    images = sorted(raw_root.glob(f"AOI_*_Train/{image_subdir}/*.tif"))
    if aois:
        allowed = set(aois)
        images = [p for p in images if image_key(p) and aoi_name_from_key(image_key(p)) in allowed]
    if max_images_per_aoi is None:
        return images
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for p in images:
        key = image_key(p)
        if not key:
            continue
        grouped[aoi_name_from_key(key)].append(p)
    limited = []
    for aoi in sorted(grouped):
        limited.extend(grouped[aoi][:max_images_per_aoi])
    return sorted(limited)


def index_geojsons(raw_root: Path, label_globs: Iterable[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for pattern in label_globs:
        for path in sorted(raw_root.glob(pattern)):
            if not path.is_file() or path.suffix.lower() != ".geojson":
                continue
            key = image_key(path)
            if key and key not in out:
                out[key] = path
    return out


def index_summary_csvs(raw_root: Path, csv_globs: Iterable[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = defaultdict(list)
    for pattern in csv_globs:
        for path in sorted(raw_root.glob(pattern)):
            if not path.is_file() or path.suffix.lower() != ".csv":
                continue
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if "ImageId" not in reader.fieldnames or "PolygonWKT_Pix" not in reader.fieldnames:
                    continue
                for row in reader:
                    key = row.get("ImageId")
                    wkt = row.get("PolygonWKT_Pix")
                    if key and wkt and "EMPTY" not in wkt.upper():
                        out[key].append(wkt)
    return dict(out)


def parse_wkt_pixel_rings(wkt: str) -> List[np.ndarray]:
    rings = []
    for ring_text in re.findall(r"\(([^()]+)\)", wkt):
        pts = []
        for part in ring_text.split(","):
            nums = part.strip().split()
            if len(nums) < 2:
                continue
            try:
                pts.append((float(nums[0]), float(nums[1])))
            except ValueError:
                continue
        if len(pts) >= 3:
            rings.append(np.rint(np.asarray(pts, dtype=np.float32)).astype(np.int32))
    return rings


def rasterize_wkts(wkts: List[str], size: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, int]]:
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    stats = Counter()
    for wkt in wkts:
        rings = parse_wkt_pixel_rings(wkt)
        if not rings:
            stats["empty_wkt"] += 1
            continue
        clipped = []
        for ring in rings:
            ring[:, 0] = np.clip(ring[:, 0], 0, width - 1)
            ring[:, 1] = np.clip(ring[:, 1], 0, height - 1)
            clipped.append(ring)
        cv2.fillPoly(mask, [clipped[0]], 255)
        for hole in clipped[1:]:
            cv2.fillPoly(mask, [hole], 0)
        stats["features_rasterized"] += 1
    stats["mask_pixels"] = int(np.count_nonzero(mask))
    return mask, dict(stats)


def read_spacenet_rgb(path: Path, clip_max: int) -> np.ndarray:
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[0] in {3, 4} and arr.shape[-1] not in {3, 4}:
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    arr = arr.astype(np.float32, copy=False)
    arr = np.clip(arr, 0, float(clip_max)) / float(clip_max)
    return np.rint(arr * 255.0).astype(np.uint8)


def _iter_polygon_rings(geometry: Dict) -> Iterable[List[List[float]]]:
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not coords:
        return
    if gtype == "Polygon":
        for ring in coords:
            yield ring
    elif gtype == "MultiPolygon":
        for polygon in coords:
            for ring in polygon:
                yield ring


def _rings_to_arrays(geometry: Dict, width: int, height: int) -> Optional[List[np.ndarray]]:
    arrays = []
    for ring in _iter_polygon_rings(geometry):
        pts = np.asarray(ring, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
            continue
        pts = pts[:, :2]
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if len(pts) < 3:
            continue
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        # Reject lon/lat GeoJSON. Pixel coordinates should be near image bounds.
        if x_max < -width or y_max < -height or x_min > 2 * width or y_min > 2 * height:
            return None
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        arrays.append(np.rint(pts).astype(np.int32))
    return arrays


def rasterize_geojson(geojson_path: Path, size: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, int]]:
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    stats = Counter()
    with geojson_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    features = data.get("features", [])
    for feat in features:
        geom = feat.get("geometry") or {}
        rings = _rings_to_arrays(geom, width, height)
        if rings is None:
            stats["non_pixel_geometry"] += 1
            continue
        if not rings:
            stats["empty_geometry"] += 1
            continue
        cv2.fillPoly(mask, [rings[0]], 255)
        for hole in rings[1:]:
            cv2.fillPoly(mask, [hole], 0)
        stats["features_rasterized"] += 1
    stats["mask_pixels"] = int(np.count_nonzero(mask))
    return mask, dict(stats)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.raw_root:
        cfg["raw_root"] = args.raw_root
    if args.output_root:
        cfg["output_root"] = args.output_root
    if args.overwrite:
        cfg["overwrite"] = True
    if args.max_images_per_aoi is not None:
        cfg["max_images_per_aoi"] = args.max_images_per_aoi
    if args.aois is not None:
        cfg["aois"] = args.aois

    raw_root = (ROOT / cfg["raw_root"]).resolve()
    out_root = (ROOT / cfg["output_root"]).resolve()
    image_dir = out_root / cfg.get("output_image_subdir", "images")
    mask_dir = out_root / cfg.get("mask_subdir", "masks")
    meta_path = out_root / cfg.get("metadata_name", "metadata.jsonl")
    summary_path = out_root / cfg.get("summary_name", "summary.json")

    if (meta_path.exists() or mask_dir.exists()) and not cfg.get("overwrite", False):
        raise SystemExit(f"Refusing to overwrite existing output: {out_root}. Set overwrite: true or pass --overwrite.")

    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    images = find_images(
        raw_root,
        cfg.get("image_subdir", "RGB-PanSharpen"),
        cfg.get("max_images_per_aoi"),
        cfg.get("aois"),
    )
    csv_labels = index_summary_csvs(raw_root, cfg.get("summary_csv_globs", ["**/summaryData/*.csv"]))
    labels = index_geojsons(raw_root, cfg.get("label_globs", ["**/*.geojson"]))

    rows = []
    summary = Counter()
    by_aoi = Counter()
    by_split = Counter()
    raster_stats = Counter()

    for idx, img_path in enumerate(images, 1):
        key = image_key(img_path)
        if not key:
            summary["skipped_no_key"] += 1
            continue
        wkts = csv_labels.get(key)
        label_path = labels.get(key)
        if not wkts and label_path is None:
            summary["skipped_no_label"] += 1
            continue
        rgb = read_spacenet_rgb(img_path, int(cfg.get("image_clip_max", 2047)))
        height, width = rgb.shape[:2]
        if wkts:
            mask, stats = rasterize_wkts(wkts, (width, height))
            stats = Counter(stats)
            stats["label_source_csv"] += 1
        else:
            mask, stats = rasterize_geojson(label_path, (width, height))
            stats = Counter(stats)
            stats["label_source_geojson"] += 1
        raster_stats.update(stats)
        n_px = int(np.count_nonzero(mask))
        if n_px < int(cfg.get("min_mask_pixels", 1)):
            summary["skipped_small_mask"] += 1
            continue

        aoi = aoi_name_from_key(key)
        split = stable_val_split(key, float(cfg.get("val_fraction", 0.05)), int(cfg.get("seed", 42)))
        image_name = f"{key}.png"
        mask_name = f"{key}_building.png"
        Image.fromarray(rgb, mode="RGB").save(image_dir / image_name)
        Image.fromarray(mask, mode="L").save(mask_dir / mask_name)

        rel_img = f"{cfg.get('output_image_subdir', 'images')}/{image_name}"
        rows.append({
            "condition_image": rel_img,
            "target_image": rel_img,
            "mask": f"{cfg.get('mask_subdir', 'masks')}/{mask_name}",
            "prompt": cfg.get("prompt", ""),
            "dataset": "spacenet2",
            "aoi": aoi,
            "split": split,
            "image_id": key,
            "source_image": os.path.relpath(img_path, out_root),
            "source_label": os.path.relpath(label_path, out_root) if label_path else "summaryData",
            "mask_pixels": n_px,
        })
        by_aoi[aoi] += 1
        by_split[split] += 1
        if idx % 500 == 0:
            print(f"processed {idx}/{len(images)} images, rows={len(rows)}")

    with meta_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "config_path": cfg["_config_path"],
        "raw_root": str(raw_root),
        "output_root": str(out_root),
        "total_images_discovered": len(images),
        "aois": cfg.get("aois"),
        "total_csv_label_images": len(csv_labels),
        "total_labels_indexed": len(labels),
        "total_samples": len(rows),
        "by_aoi": dict(by_aoi),
        "by_split": dict(by_split),
        "skipped": dict(summary),
        "raster_stats": dict(raster_stats),
        "min_mask_pixels": int(cfg.get("min_mask_pixels", 1)),
        "val_fraction": float(cfg.get("val_fraction", 0.05)),
    }
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"metadata: {meta_path}")
    print(f"masks   : {mask_dir}")


if __name__ == "__main__":
    main()
