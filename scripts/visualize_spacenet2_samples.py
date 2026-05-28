import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


IMAGE_KEY_RE = re.compile(r"(AOI_\d+_[A-Za-z0-9-]+_img\d+)")


def parse_args():
    p = argparse.ArgumentParser(description="Visualize SpaceNet2 RGB images with building masks.")
    p.add_argument("--raw_root", default="data_store/external/spacenet/SN2_buildings/raw")
    p.add_argument("--output_dir", default="results/dataset_visualization/spacenet2_smoke")
    p.add_argument("--aois", nargs="+", default=["AOI_2_Vegas", "AOI_3_Paris"])
    p.add_argument("--samples_per_aoi", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--clip_max", type=int, default=2047)
    p.add_argument("--stretch", choices=["fixed", "percentile"], default="percentile")
    p.add_argument("--low_percentile", type=float, default=1.0)
    p.add_argument("--high_percentile", type=float, default=99.0)
    return p.parse_args()


def image_key(path: Path):
    m = IMAGE_KEY_RE.search(path.stem)
    return m.group(1) if m else None


def read_rgb(
    path: Path,
    clip_max: int,
    stretch: str,
    low_percentile: float,
    high_percentile: float,
) -> np.ndarray:
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[0] in {3, 4} and arr.shape[-1] not in {3, 4}:
        arr = np.moveaxis(arr, 0, -1)
    arr = arr[..., :3].astype(np.float32, copy=False)
    if stretch == "percentile":
        stretched = np.empty_like(arr, dtype=np.float32)
        for c in range(arr.shape[-1]):
            band = arr[..., c]
            lo, hi = np.percentile(band, [low_percentile, high_percentile])
            if hi <= lo:
                lo, hi = float(band.min()), float(band.max())
            if hi <= lo:
                stretched[..., c] = 0
            else:
                stretched[..., c] = np.clip((band - lo) / (hi - lo), 0, 1)
        arr = stretched
    else:
        arr = np.clip(arr, 0, float(clip_max)) / float(clip_max)
    return np.rint(arr * 255.0).astype(np.uint8)


def parse_wkt_pixel_rings(wkt: str):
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


def load_wkts(aoi_dir: Path):
    out = defaultdict(list)
    for csv_path in sorted((aoi_dir / "summaryData").glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = row.get("ImageId")
                wkt = row.get("PolygonWKT_Pix")
                if key and wkt and "EMPTY" not in wkt.upper():
                    out[key].append(wkt)
    return dict(out)


def rasterize(wkts, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for wkt in wkts:
        rings = parse_wkt_pixel_rings(wkt)
        if not rings:
            continue
        clipped = []
        for ring in rings:
            ring[:, 0] = np.clip(ring[:, 0], 0, width - 1)
            ring[:, 1] = np.clip(ring[:, 1], 0, height - 1)
            clipped.append(ring)
        cv2.fillPoly(mask, [clipped[0]], 255)
        for hole in clipped[1:]:
            cv2.fillPoly(mask, [hole], 0)
    return mask


def overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = rgb.copy()
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    alpha = (mask > 0)[..., None].astype(np.float32) * 0.45
    overlay = np.rint(overlay * (1 - alpha) + red * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 0), 1)
    return overlay


def label_panel(img: Image.Image, text: str) -> Image.Image:
    bar_h = 28
    out = Image.new("RGB", (img.width, img.height + bar_h), "white")
    out.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(out)
    draw.text((8, 7), text, fill=(0, 0, 0))
    return out


def make_triplet(rgb: np.ndarray, mask: np.ndarray, title: str) -> Image.Image:
    rgb_img = Image.fromarray(rgb, mode="RGB")
    mask_img = Image.fromarray(mask, mode="L").convert("RGB")
    ov_img = Image.fromarray(overlay_mask(rgb, mask), mode="RGB")
    panels = [
        label_panel(rgb_img, f"{title} | RGB"),
        label_panel(mask_img, "building mask"),
        label_panel(ov_img, "overlay"),
    ]
    out = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), "white")
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    return out


def main():
    args = parse_args()
    raw_root = ROOT / args.raw_root
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    triplets = []
    manifest = []
    for aoi in args.aois:
        aoi_dir = raw_root / f"{aoi}_Train"
        wkts_by_key = load_wkts(aoi_dir)
        images = []
        for p in sorted((aoi_dir / "RGB-PanSharpen").glob("*.tif")):
            key = image_key(p)
            if key in wkts_by_key:
                images.append(p)
        rng.shuffle(images)
        for img_path in images[: args.samples_per_aoi]:
            key = image_key(img_path)
            rgb = read_rgb(
                img_path,
                args.clip_max,
                args.stretch,
                args.low_percentile,
                args.high_percentile,
            )
            h, w = rgb.shape[:2]
            mask = rasterize(wkts_by_key[key], w, h)
            triplet = make_triplet(rgb, mask, key)
            out_path = output_dir / f"{key}_rgb_mask_overlay.png"
            triplet.save(out_path)
            triplets.append(triplet)
            manifest.append({"image_id": key, "path": str(out_path), "mask_pixels": int(np.count_nonzero(mask))})

    if triplets:
        width = max(t.width for t in triplets)
        height = sum(t.height for t in triplets)
        sheet = Image.new("RGB", (width, height), "white")
        y = 0
        for t in triplets:
            sheet.paste(t, (0, y))
            y += t.height
        sheet.save(output_dir / "contact_sheet.png")

    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(str(row) + "\n")
    print(f"wrote {len(manifest)} samples to {output_dir}")


if __name__ == "__main__":
    main()
