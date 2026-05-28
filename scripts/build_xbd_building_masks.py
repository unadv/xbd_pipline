import argparse
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


def parse_args():
    p = argparse.ArgumentParser(description="Rasterize xBD JSON polygons into per-image building masks.")
    p.add_argument("--data_root", type=str, default="data_store/train")
    p.add_argument("--images_subdir", type=str, default="images")
    p.add_argument("--labels_subdir", type=str, default="labels")
    p.add_argument("--output_subdir", type=str, default="building_masks")
    p.add_argument(
        "--mask_mode",
        type=str,
        default="instance_id",
        choices=["instance_id", "binary"],
        help="instance_id assigns a unique integer per building polygon.",
    )
    p.add_argument(
        "--label_suffix",
        type=str,
        default="_post_disaster.json",
        help="Only labels ending with this suffix are rasterized by default.",
    )
    p.add_argument(
        "--preview_subdir",
        type=str,
        default=None,
        help="Optional 8-bit preview directory. Nonzero building pixels are rendered as white for inspection.",
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _parse_ring_xy(ring_text: str) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for token in ring_text.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split()
        if len(parts) < 2:
            continue
        pts.append((float(parts[0]), float(parts[1])))
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def _parse_polygon_wkt(wkt: str) -> List[List[Tuple[float, float]]]:
    text = wkt.strip()
    upper = text.upper()
    if not upper.startswith("POLYGON"):
        return []
    start = text.find("((")
    end = text.rfind("))")
    if start < 0 or end < 0 or end <= start + 1:
        return []
    body = text[start + 2 : end]
    rings = []
    for ring_text in body.split("), ("):
        ring = _parse_ring_xy(ring_text)
        if len(ring) >= 3:
            rings.append(ring)
    return rings


def _clip_points(points: Sequence[Tuple[float, float]], width: int, height: int) -> List[Tuple[float, float]]:
    out = []
    max_x = max(0.0, float(width - 1))
    max_y = max(0.0, float(height - 1))
    for x, y in points:
        out.append((min(max(x, 0.0), max_x), min(max(y, 0.0), max_y)))
    return out


def _iter_building_polygons(label_path: Path) -> Iterable[List[List[Tuple[float, float]]]]:
    obj = json.loads(label_path.read_text(encoding="utf-8"))
    for feat in obj.get("features", {}).get("xy", []):
        props = feat.get("properties", {})
        if props.get("feature_type") != "building":
            continue
        rings = _parse_polygon_wkt(str(feat.get("wkt", "")))
        if rings:
            yield rings


def _metadata_size(label_path: Path) -> Tuple[int, int]:
    obj = json.loads(label_path.read_text(encoding="utf-8"))
    meta = obj.get("metadata", {})
    width = int(meta.get("width") or meta.get("original_width") or 1024)
    height = int(meta.get("height") or meta.get("original_height") or 1024)
    return width, height


def _draw_polygon_mask(
    polygons: Sequence[List[List[Tuple[float, float]]]], width: int, height: int, mask_mode: str
) -> Image.Image:
    if mask_mode == "binary":
        img = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(img)
        for rings in polygons:
            outer = _clip_points(rings[0], width, height)
            draw.polygon(outer, fill=255)
            for hole in rings[1:]:
                draw.polygon(_clip_points(hole, width, height), fill=0)
        return img

    mask = np.zeros((height, width), dtype=np.uint16)
    for idx, rings in enumerate(polygons, start=1):
        layer = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(layer)
        draw.polygon(_clip_points(rings[0], width, height), fill=255)
        for hole in rings[1:]:
            draw.polygon(_clip_points(hole, width, height), fill=0)
        layer_np = np.asarray(layer, dtype=np.uint8)
        mask[layer_np > 0] = idx
    return Image.fromarray(mask, mode="I;16")


def _build_preview(mask_img: Image.Image) -> Image.Image:
    arr = np.asarray(mask_img)
    preview = np.where(arr > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(preview, mode="L")


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    image_dir = data_root / args.images_subdir
    label_dir = data_root / args.labels_subdir
    out_dir = data_root / args.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = None
    if args.preview_subdir:
        preview_dir = data_root / args.preview_subdir
        preview_dir.mkdir(parents=True, exist_ok=True)

    if not image_dir.exists():
        raise FileNotFoundError(f"images directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"labels directory not found: {label_dir}")

    written = 0
    skipped_missing_image = 0
    skipped_no_polygons = 0

    label_paths = sorted(label_dir.glob(f"*{args.label_suffix}"))
    for label_path in label_paths:
        image_name = label_path.name.replace(".json", ".png")
        image_path = image_dir / image_name
        if not image_path.exists():
            skipped_missing_image += 1
            continue

        out_path = out_dir / image_name
        if out_path.exists() and not args.overwrite:
            written += 1
            continue

        polygons = list(_iter_building_polygons(label_path))
        if not polygons:
            skipped_no_polygons += 1
            continue

        width, height = _metadata_size(label_path)
        img = _draw_polygon_mask(polygons, width=width, height=height, mask_mode=args.mask_mode)
        img.save(out_path)
        if preview_dir is not None:
            _build_preview(img).save(preview_dir / image_name)
        written += 1

    print(
        f"building masks written: {written} output_dir={out_dir} "
        f"skipped_missing_image={skipped_missing_image} skipped_no_polygons={skipped_no_polygons}"
    )


if __name__ == "__main__":
    main()
