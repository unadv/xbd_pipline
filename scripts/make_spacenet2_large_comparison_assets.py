#!/usr/bin/env python3
"""Build large cropped comparison panels for SpaceNet2 inpainting slides."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SAMPLES = [
    "AOI_2_Vegas_img1091_seed2030_panel.png",
    "AOI_2_Vegas_img1047_seed2028_panel.png",
    "AOI_2_Vegas_img1065_seed2029_panel.png",
]


def find_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def crop_from_mask(mask: Image.Image, pad: int = 72) -> tuple[int, int, int, int]:
    gray = mask.convert("L")
    pix = gray.load()
    w, h = gray.size
    xs = []
    ys = []
    for y in range(h):
        for x in range(w):
            if pix[x, y] > 127:
                xs.append(x)
                ys.append(y)
    if not xs:
        return (0, 0, w, h)
    left = max(0, min(xs) - pad)
    right = min(w, max(xs) + pad)
    top = max(0, min(ys) - pad)
    bottom = min(h, max(ys) + pad)

    crop_w = right - left
    crop_h = bottom - top
    side = max(crop_w, crop_h)
    cx = (left + right) // 2
    cy = (top + bottom) // 2
    left = max(0, cx - side // 2)
    top = max(0, cy - side // 2)
    right = min(w, left + side)
    bottom = min(h, top + side)
    left = max(0, right - side)
    top = max(0, bottom - side)
    return (left, top, right, bottom)


def split_panel(path: Path) -> list[Image.Image]:
    panel = Image.open(path).convert("RGB")
    w, h = panel.size
    col_w = w // 5
    return [panel.crop((i * col_w, 0, (i + 1) * col_w, h)) for i in range(5)]


def add_label(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, label: str, font) -> None:
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((x + (width - tw) // 2, y), label, fill=(30, 52, 78), font=font)


def build_sample(base_panel: Path, tuned_panel: Path, out_path: Path, sample_name: str) -> None:
    base_cols = split_panel(base_panel)
    tuned_cols = split_panel(tuned_panel)
    mask = tuned_cols[1]
    crop_box = crop_from_mask(mask)

    columns = [
        ("Reference", tuned_cols[0].crop(crop_box)),
        ("Masked Input", tuned_cols[2].crop(crop_box)),
        ("Base Inpaint", base_cols[3].crop(crop_box)),
        ("Step 7000", tuned_cols[3].crop(crop_box)),
    ]

    tile = 430
    label_h = 44
    gap = 18
    margin = 28
    title_h = 48
    canvas_w = margin * 2 + len(columns) * tile + (len(columns) - 1) * gap
    canvas_h = margin * 2 + title_h + label_h + tile
    canvas = Image.new("RGB", (canvas_w, canvas_h), (250, 251, 252))
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(24)
    label_font = find_font(20)
    small_font = find_font(14)

    title = sample_name.replace("_panel.png", "")
    draw.text((margin, margin - 4), title, fill=(30, 52, 78), font=title_font)
    draw.text(
        (margin, margin + 28),
        "Cropped around building mask: improvement is visible, but generated roof texture is still incomplete.",
        fill=(96, 103, 112),
        font=small_font,
    )

    y0 = margin + title_h + label_h
    for idx, (label, img) in enumerate(columns):
        x0 = margin + idx * (tile + gap)
        add_label(draw, x0, margin + title_h + 8, tile, label, label_font)
        img = img.resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))
        draw.rectangle((x0, y0, x0 + tile, y0 + tile), outline=(190, 198, 208), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=Path, default=ROOT / "results/evaluation/spacenet2_base_val414/panels")
    parser.add_argument("--tuned_dir", type=Path, default=ROOT / "results/evaluation/spacenet2_full_unet_7000_val414/panels")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "docs/assets/ppt_0518")
    parser.add_argument("--samples", nargs="*", default=DEFAULT_SAMPLES)
    args = parser.parse_args()

    for idx, sample in enumerate(args.samples, start=1):
        out_path = args.out_dir / f"spacenet2_large_comparison_{idx:02d}.png"
        build_sample(args.base_dir / sample, args.tuned_dir / sample, out_path, sample)
        print(out_path)


if __name__ == "__main__":
    main()
