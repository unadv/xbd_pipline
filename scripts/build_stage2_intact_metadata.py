import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Build stage2 metadata for intact-building LoRA training")
    p.add_argument("--data_root", type=str, default="data_store/full/stage2/train")
    p.add_argument("--images_subdir", type=str, default="images")
    p.add_argument("--masks_subdir", type=str, default="masks")
    p.add_argument("--output", type=str, default="data_store/full/stage2/train/metadata_intact.jsonl")
    p.add_argument(
        "--default_prompt",
        type=str,
        default="high-resolution satellite image of intact urban buildings, intact rooftops, top-down nadir view, no damage, no debris",
    )
    p.add_argument("--prompt_jsonl", type=str, default=None)
    p.add_argument("--pre_suffix", type=str, default="_pre_disaster")
    p.add_argument("--ext", type=str, default=".png")
    return p.parse_args()


def resolve_mask_name(mask_dir: Path, pre_stem: str, pre_suffix: str):
    crop_stem = pre_stem
    if pre_suffix and pre_stem.endswith(pre_suffix):
        crop_stem = pre_stem[: -len(pre_suffix)]
    candidates = [
        f"{crop_stem}_mask.png",
        f"{pre_stem}.png",
        f"{pre_stem}_rgb.png",
        f"{pre_stem.replace('_pre_disaster', '_post_disaster')}.png",
        f"{pre_stem.replace('_pre_disaster', '_post_disaster')}_rgb.png",
    ]
    for name in candidates:
        if (mask_dir / name).exists():
            return name
    return None


def main():
    args = parse_args()
    root = Path(args.data_root)
    image_dir = root / args.images_subdir
    mask_dir = root / args.masks_subdir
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
    pre_images = sorted([p for p in image_dir.glob(f"*{args.pre_suffix}{args.ext}") if p.is_file()])
    for pre_path in pre_images:
        pre_stem = pre_path.stem
        mask_name = resolve_mask_name(mask_dir, pre_stem, args.pre_suffix)
        if mask_name is None:
            skipped += 1
            continue

        condition_rel = f"{args.images_subdir}/{pre_path.name}"
        target_rel = condition_rel
        mask_rel = f"{args.masks_subdir}/{mask_name}"
        prompt = prompt_map.get(target_rel, prompt_map.get(pre_path.name, args.default_prompt))

        rows.append(
            {
                "condition_image": condition_rel,
                "target_image": target_rel,
                "mask": mask_rel,
                "prompt": prompt,
            }
        )

    n = write_jsonl(args.output, rows)
    print(f"stage2 intact metadata written: {args.output} ({n} samples, skipped={skipped})")


if __name__ == "__main__":
    main()
