import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None


def parse_args():
    p = argparse.ArgumentParser(description="Quick visual checks for partially downloaded stage-1 raw datasets.")
    p.add_argument("--inria_root", default="/media/csudxy504/EXTERNAL_USB/stage1_building_raw/inria/hf_snapshot")
    p.add_argument("--zanzibar_root", default="/media/csudxy504/EXTERNAL_USB/stage1_building_raw/zanzibar/source_coop")
    p.add_argument("--output_dir", default="results/dataset_visualization/stage1_raw_partial")
    p.add_argument("--max_inria", type=int, default=6)
    p.add_argument("--max_zanzibar", type=int, default=4)
    return p.parse_args()


def label(img: Image.Image, text: str) -> Image.Image:
    h = 28
    out = Image.new("RGB", (img.width, img.height + h), "white")
    out.paste(img, (0, h))
    draw = ImageDraw.Draw(out)
    draw.text((8, 7), text[:120], fill=(0, 0, 0))
    return out


def contact_sheet(images, output: Path, cols: int = 2, thumb_width: int = 700):
    if not images:
        return
    thumbs = []
    for img in images:
        scale = thumb_width / img.width
        thumbs.append(img.resize((thumb_width, max(1, int(img.height * scale))), Image.Resampling.LANCZOS))
    rows = (len(thumbs) + cols - 1) // cols
    pad = 16
    cell_w = max(t.width for t in thumbs)
    cell_h = max(t.height for t in thumbs)
    out = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad), (245, 245, 245))
    for idx, thumb in enumerate(thumbs):
        r, c = divmod(idx, cols)
        out.paste(thumb, (pad + c * (cell_w + pad), pad + r * (cell_h + pad)))
    output.parent.mkdir(parents=True, exist_ok=True)
    out.save(output)


def make_inria_sheet(root: Path, output_dir: Path, max_count: int):
    files = sorted((root / "data/test/images").glob("*.tif"))[:max_count]
    panels = []
    for path in files:
        img = Image.open(path).convert("RGB")
        img.thumbnail((700, 700), Image.Resampling.LANCZOS)
        panels.append(label(img.copy(), f"INRIA test image | {path.name} | no mask downloaded yet"))
    contact_sheet(panels, output_dir / "inria_test_images_contact_sheet.png")
    return len(panels)


def _geojson_to_mask(geojson_path: Path, item_path: Path, width: int, height: int) -> np.ndarray:
    item = json.loads(item_path.read_text(encoding="utf-8"))
    bbox = item["bbox"]
    minx, miny, maxx, maxy = map(float, bbox)
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    mask = np.zeros((height, width), dtype=np.uint8)
    for feat in data.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        rings = []
        for ring in geom.get("coordinates", []):
            pts = []
            for lon, lat, *_ in ring:
                x = (float(lon) - minx) / max(maxx - minx, 1e-12) * (width - 1)
                y = (maxy - float(lat)) / max(maxy - miny, 1e-12) * (height - 1)
                pts.append((x, y))
            if len(pts) >= 3:
                rings.append(np.rint(np.asarray(pts, dtype=np.float32)).astype(np.int32))
        if not rings:
            continue
        cv2.fillPoly(mask, [rings[0]], 255)
        for hole in rings[1:]:
            cv2.fillPoly(mask, [hole], 0)
    return mask


def overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    alpha = (mask > 0)[..., None].astype(np.float32) * 0.4
    out = np.rint(out * (1 - alpha) + red * alpha).astype(np.uint8)
    return out


def make_zanzibar_sheet(root: Path, output_dir: Path, max_count: int):
    panels = []
    for tif_path in sorted(root.glob("**/*.tif"))[:max_count]:
        item_path = tif_path.with_suffix(".json")
        geojson_path = tif_path.with_suffix(".geojson")
        if not item_path.exists() or not geojson_path.exists():
            continue
        img = Image.open(tif_path)
        if getattr(img, "n_frames", 1) > 1:
            img.seek(img.n_frames - 1)
        rgb = np.asarray(img.convert("RGB"))
        mask = _geojson_to_mask(geojson_path, item_path, rgb.shape[1], rgb.shape[0])
        ov = overlay(rgb, mask)
        parts = [
            label(Image.fromarray(rgb, mode="RGB"), f"Zanzibar overview | {tif_path.stem}"),
            label(Image.fromarray(mask, mode="L").convert("RGB"), f"approx mask | pixels={int(np.count_nonzero(mask))}"),
            label(Image.fromarray(ov, mode="RGB"), "approx overlay"),
        ]
        panel = Image.new("RGB", (sum(p.width for p in parts), parts[0].height), "white")
        x = 0
        for part in parts:
            panel.paste(part, (x, 0))
            x += part.width
        panels.append(panel)
    contact_sheet(panels, output_dir / "zanzibar_overview_contact_sheet.png", cols=1, thumb_width=1400)
    return len(panels)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_inria = make_inria_sheet(Path(args.inria_root), output_dir, args.max_inria)
    n_znz = make_zanzibar_sheet(Path(args.zanzibar_root), output_dir, args.max_zanzibar)
    print(json.dumps({"inria_panels": n_inria, "zanzibar_panels": n_znz, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
