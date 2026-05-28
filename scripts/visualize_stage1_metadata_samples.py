import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description="Visualize stage-1 metadata samples as image/mask/overlay/masked panels.")
    p.add_argument("--data_root", required=True)
    p.add_argument("--metadata_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_samples", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--cols", type=int, default=2)
    p.add_argument("--thumb_width", type=int, default=1000)
    return p.parse_args()


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    alpha = (mask > 0)[..., None].astype(np.float32) * 0.45
    out = np.rint(out * (1 - alpha) + red * alpha).astype(np.uint8)
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    return out


def label(img: Image.Image, text: str) -> Image.Image:
    h = 28
    out = Image.new("RGB", (img.width, img.height + h), "white")
    out.paste(img, (0, h))
    draw = ImageDraw.Draw(out)
    draw.text((8, 7), text[:120], fill=(0, 0, 0))
    return out


def make_panel(data_root: Path, row: dict) -> Image.Image:
    rgb = Image.open(data_root / row["condition_image"]).convert("RGB")
    mask = Image.open(data_root / row["mask"]).convert("L")
    if mask.size != rgb.size:
        mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
    rgb_arr = np.asarray(rgb)
    mask_arr = np.asarray(mask)
    masked = rgb_arr.copy()
    masked[mask_arr > 0] = 0
    panels = [
        label(rgb, f"{row.get('dataset')} | {row.get('image_id')} | RGB"),
        label(mask.convert("RGB"), f"mask | pixels={row.get('mask_pixels')}"),
        label(Image.fromarray(overlay_mask(rgb_arr, mask_arr), mode="RGB"), "overlay"),
        label(Image.fromarray(masked, mode="RGB"), "masked image"),
    ]
    out = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), "white")
    x = 0
    for panel in panels:
        out.paste(panel, (x, 0))
        x += panel.width
    return out


def make_contact_sheet(images, output: Path, cols: int, thumb_width: int):
    thumbs = []
    for img in images:
        scale = thumb_width / img.width
        thumb = img.resize((thumb_width, max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
        thumbs.append(thumb)
    if not thumbs:
        return
    cols = max(1, cols)
    rows = (len(thumbs) + cols - 1) // cols
    pad = 16
    cell_w = max(t.width for t in thumbs)
    cell_h = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad), (245, 245, 245))
    for idx, thumb in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet.paste(thumb, (pad + c * (cell_w + pad), pad + r * (cell_h + pad)))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    metadata_path = Path(args.metadata_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(metadata_path)
    if args.datasets:
        allowed = set(args.datasets)
        rows = [row for row in rows if row.get("dataset") in allowed]

    grouped = defaultdict(list)
    for row in rows:
        grouped[row.get("dataset", "unknown")].append(row)

    rng = random.Random(args.seed)
    selected = []
    per_dataset = max(1, args.max_samples // max(1, len(grouped)))
    for dataset, ds_rows in sorted(grouped.items()):
        rng.shuffle(ds_rows)
        selected.extend(ds_rows[:per_dataset])
    if len(selected) < args.max_samples:
        remaining = [row for row in rows if row not in selected]
        rng.shuffle(remaining)
        selected.extend(remaining[: args.max_samples - len(selected)])
    selected = selected[: args.max_samples]

    panels = []
    manifest = []
    for idx, row in enumerate(selected, 1):
        panel = make_panel(data_root, row)
        out_path = output_dir / f"{idx:03d}_{row.get('dataset')}_{row.get('image_id')}_panel.png"
        panel.save(out_path)
        panels.append(panel)
        manifest.append({"panel": str(out_path), **row})

    make_contact_sheet(panels, output_dir / "contact_sheet.png", args.cols, args.thumb_width)
    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(panels)} panels to {output_dir}")


if __name__ == "__main__":
    main()
