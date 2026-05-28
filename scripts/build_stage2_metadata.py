import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Build stage2 metadata and target_composite")
    p.add_argument("--data_root", type=str, default="data_store/full/stage2/train")
    p.add_argument("--images_subdir", type=str, default="images")
    p.add_argument("--masks_subdir", type=str, default="masks")
    p.add_argument("--target_composite_subdir", type=str, default="target_composite")
    p.add_argument("--output", type=str, default="data_store/full/stage2/train/metadata.jsonl")
    p.add_argument("--default_prompt", type=str, default="high-resolution satellite image of urban buildings, rooftop structures, top-down nadir view, realistic texture")
    p.add_argument("--prompt_jsonl", type=str, default=None)
    p.add_argument("--post_suffix", type=str, default="_post_disaster")
    p.add_argument("--pre_suffix", type=str, default="_pre_disaster")
    p.add_argument("--ext", type=str, default=".png")
    return p.parse_args()


def resolve_mask_name(mask_dir: Path, post_stem: str, pre_stem: str):
    candidates = [
        f"{post_stem}_rgb.png",
        f"{post_stem}.png",
        f"{pre_stem}.png",
        f"{pre_stem}_rgb.png",
    ]
    for name in candidates:
        if (mask_dir / name).exists():
            return name
    return None


def build_composite(pre_path: Path, post_path: Path, mask_path: Path, out_path: Path):
    pre = Image.open(pre_path).convert("RGB")
    post = Image.open(post_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if pre.size != post.size:
        pre = pre.resize(post.size, Image.BILINEAR)
    if mask.size != post.size:
        mask = mask.resize(post.size, Image.NEAREST)
    pre_np = np.array(pre, dtype=np.uint8)
    post_np = np.array(post, dtype=np.uint8)
    mask_np = np.array(mask, dtype=np.uint8)
    mask01 = (mask_np > 0).astype(np.uint8)
    comp = np.where(mask01[:, :, None] > 0, post_np, pre_np).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp).save(out_path)


def main():
    args = parse_args()
    root = Path(args.data_root)
    image_dir = root / args.images_subdir
    mask_dir = root / args.masks_subdir
    composite_dir = root / args.target_composite_subdir
    if not image_dir.exists():
        raise FileNotFoundError(f"images directory not found: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"masks directory not found: {mask_dir}")

    prompt_map = {}
    if args.prompt_jsonl:
        for row in read_jsonl(args.prompt_jsonl):
            if "target_image" in row and "prompt" in row:
                prompt_map[row["target_image"]] = row["prompt"]
            if "file_name" in row and "prompt" in row:
                prompt_map[row["file_name"]] = row["prompt"]

    rows = []
    skipped = 0
    post_images = sorted([p for p in image_dir.glob(f"*{args.post_suffix}{args.ext}") if p.is_file()])
    for post_path in post_images:
        pre_name = post_path.name.replace(args.post_suffix, args.pre_suffix)
        pre_path = image_dir / pre_name
        if not pre_path.exists():
            skipped += 1
            continue
        mask_name = resolve_mask_name(mask_dir, post_path.stem, pre_path.stem)
        if mask_name is None:
            skipped += 1
            continue
        comp_name = f"{post_path.stem}_composite.png"
        comp_path = composite_dir / comp_name
        build_composite(pre_path, post_path, mask_dir / mask_name, comp_path)

        target_rel = f"{args.images_subdir}/{post_path.name}"
        condition_rel = f"{args.images_subdir}/{pre_path.name}"
        mask_rel = f"{args.masks_subdir}/{mask_name}"
        comp_rel = f"{args.target_composite_subdir}/{comp_name}"
        prompt = prompt_map.get(target_rel, prompt_map.get(post_path.name, args.default_prompt))
        rows.append(
            {
                "condition_image": condition_rel,
                "target_image": target_rel,
                "mask": mask_rel,
                "prompt": prompt,
                "target_composite": comp_rel,
            }
        )

    n = write_jsonl(args.output, rows)
    print(f"stage2 metadata written: {args.output} ({n} samples, skipped={skipped})")


if __name__ == "__main__":
    main()
