import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import write_jsonl


DEFAULT_PROMPTS = {
    "no_damage": "high-resolution satellite image of intact urban buildings, intact rooftops, top-down nadir view, no damage, no debris",
    "minor_damage": "high-resolution satellite image of slightly damaged urban buildings, minor roof damage, light debris, top-down nadir view",
    "major_damage": "high-resolution satellite image of heavily damaged urban buildings, major roof collapse, heavy debris, top-down nadir view",
    "destroyed": "high-resolution satellite image of destroyed urban buildings, collapsed structures, severe debris, top-down nadir view",
}


def parse_args():
    p = argparse.ArgumentParser(description="Build multilevel stage2 metadata by cropping RGB damage masks")
    p.add_argument("--data_root", type=str, default="data_store/train", help="Source root containing images/masks")
    p.add_argument("--images_subdir", type=str, default="images")
    p.add_argument("--rgb_masks_subdir", type=str, default="masks")
    p.add_argument("--output_root", type=str, default="data_store/stage2_multilevel/train")
    p.add_argument("--output", type=str, default=None, help="Defaults to <output_root>/metadata.jsonl")
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--min_coverage", type=float, default=0.01)
    p.add_argument("--max_crops_per_image", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt_map", type=str, default=None, help="Optional JSONL mapping {label,prompt}")
    p.add_argument("--post_suffix", type=str, default="_post_disaster")
    p.add_argument("--pre_suffix", type=str, default="_pre_disaster")
    p.add_argument("--ext", type=str, default=".png")
    return p.parse_args()


def _load_prompt_map(path: str) -> Dict[str, str]:
    if not path:
        return dict(DEFAULT_PROMPTS)
    out = dict(DEFAULT_PROMPTS)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                import json

                row = json.loads(line)
            except Exception:
                continue
            label = row.get("label")
            prompt = row.get("prompt")
            if label and prompt:
                out[label] = prompt
    return out


# RGB colors for xBD damage mask
COLOR_MAP = {
    (180, 169, 150): "no_damage",
    (12, 185, 193): "minor_damage",
    (244, 137, 36): "major_damage",
    (248, 90, 64): "destroyed",
}


def _image_path(image_dir: Path, stem: str, suffix: str, ext: str) -> Path:
    return image_dir / f"{stem}{suffix}{ext}"


def _find_rgb_mask(mask_dir: Path, post_stem: str, pre_stem: str) -> Path:
    candidates = [
        mask_dir / f"{post_stem}_rgb.png",
        mask_dir / f"{pre_stem}_rgb.png",
        mask_dir / f"{post_stem}.png",
        mask_dir / f"{pre_stem}.png",
    ]
    for p in candidates:
        if p.exists() and _is_damage_rgb_mask(p):
            return p
    return None


def _is_damage_rgb_mask(path: Path) -> bool:
    img = Image.open(path).convert("RGB")
    cols = img.getcolors(maxcolors=2048)
    if cols is None:
        cols = [(1, c) for c in set(img.getdata())]
    colors = {c for _, c in cols}
    return any(c in COLOR_MAP for c in colors)


def _build_binary_mask(rgb_np: np.ndarray, label_color: Tuple[int, int, int]) -> np.ndarray:
    color = np.array(label_color, dtype=np.uint8)
    return np.all(rgb_np == color[None, None, :], axis=2)


def _find_bboxes(mask_np: np.ndarray) -> List[Tuple[int, int, int, int]]:
    # Return bounding boxes for connected components (simple scan)
    try:
        from skimage.measure import label, regionprops
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scikit-image is required for component extraction. Install the project environment first."
        ) from exc
    binary = mask_np.astype(bool)
    if not np.any(binary):
        return []
    labels = label(binary)
    bboxes = []
    for region in regionprops(labels):
        minr, minc, maxr, maxc = region.bbox
        bboxes.append((minc, minr, maxc, maxr))
    return bboxes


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


def _crop_with_context(
    pre: Image.Image,
    post: Image.Image,
    mask_np: np.ndarray,
    bbox: Tuple[int, int, int, int],
    crop_size: int,
) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    w, h = pre.size
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    if crop_size > w or crop_size > h:
        crop_size = min(w, h)
    left, top, right, bottom = _clamp_crop(cx, cy, crop_size, w, h)
    pre_c = pre.crop((left, top, right, bottom))
    post_c = post.crop((left, top, right, bottom))
    mask_c = mask_np[top:bottom, left:right]
    return pre_c, post_c, mask_c


def _coverage(mask_np: np.ndarray) -> float:
    # ratio of non-zero pixels
    total = mask_np.size
    if total == 0:
        return 0.0
    nz = int(np.count_nonzero(mask_np))
    return float(nz) / float(total)


def _build_composite(pre_img: Image.Image, post_img: Image.Image, mask: Image.Image) -> Image.Image:
    return Image.composite(post_img, pre_img, mask)


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    image_dir = data_root / args.images_subdir
    mask_dir = data_root / args.rgb_masks_subdir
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
    if not mask_dir.exists():
        raise FileNotFoundError(f"masks directory not found: {mask_dir}")

    prompt_map = _load_prompt_map(args.prompt_map)
    rng = random.Random(args.seed)

    rows = []
    total_skipped = 0

    post_images = sorted([p for p in image_dir.glob(f"*{args.post_suffix}{args.ext}") if p.is_file()])
    for post_path in post_images:
        pre_name = post_path.name.replace(args.post_suffix, args.pre_suffix)
        pre_path = image_dir / pre_name
        if not pre_path.exists():
            total_skipped += 1
            continue

        post_stem = post_path.stem
        pre_stem = pre_path.stem
        mask_path = _find_rgb_mask(mask_dir, post_stem, pre_stem)
        if mask_path is None:
            total_skipped += 1
            continue

        rgb_mask = Image.open(mask_path).convert("RGB")
        rgb_np = np.asarray(rgb_mask, dtype=np.uint8)
        pre_img = Image.open(pre_path).convert("RGB")
        post_img = Image.open(post_path).convert("RGB")

        # For each damage label, build binary mask
        for color, label in COLOR_MAP.items():
            bin_mask = _build_binary_mask(rgb_np, color)
            bboxes = _find_bboxes(bin_mask)
            if not bboxes:
                continue
            rng.shuffle(bboxes)
            bboxes = bboxes[: args.max_crops_per_image]

            for bi, bbox in enumerate(bboxes):
                pre_c, post_c, mask_c = _crop_with_context(pre_img, post_img, bin_mask, bbox, args.crop_size)
                if _coverage(mask_c) < args.min_coverage:
                    continue

                base = f"{post_stem}__{label}__{bi:03d}"
                pre_out = out_images / f"{base}{args.pre_suffix}{args.ext}"
                post_out = out_images / f"{base}{args.post_suffix}{args.ext}"
                mask_out = out_masks / f"{base}_mask.png"
                comp_out = out_comps / f"{base}_composite.png"

                pre_c.save(pre_out)
                post_c.save(post_out)
                mask_img = Image.fromarray((mask_c > 0).astype(np.uint8) * 255, mode="L")
                mask_img.save(mask_out)
                comp_img = _build_composite(pre_c, post_c, mask_img)
                comp_img.save(comp_out)

                condition_rel = f"images/{pre_out.name}"
                target_rel = f"images/{post_out.name}"
                mask_rel = f"masks/{mask_out.name}"
                comp_rel = f"target_composite/{comp_out.name}"

                prompt = prompt_map.get(label, DEFAULT_PROMPTS.get(label, ""))
                rows.append(
                    {
                        "condition_image": condition_rel,
                        "target_image": target_rel,
                        "mask": mask_rel,
                        "prompt": prompt,
                        "target_composite": comp_rel,
                        "damage_label": label,
                    }
                )

    n = write_jsonl(str(output_meta), rows)
    print(f"stage2 multilevel metadata written: {output_meta} ({n} samples, skipped={total_skipped})")


if __name__ == "__main__":
    main()
