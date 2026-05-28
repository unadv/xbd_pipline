"""
Build Stage2 training metadata (v2) from raw xBD data.

For every (pre, post) image pair across selected xBD splits:
  - Extract per-level binary masks: minor / major / destroyed
  - Skip any level whose pixel count < --min_pixels
  - Save binary masks to <output_root>/masks/
  - Write <output_root>/metadata.jsonl with relative paths
  - Write <output_root>/summary.json with dataset counts
  - Keep paths compatible with Stage2InpaintDataset (data_root = output_root)

Output metadata fields:
  condition_image : relative path to pre-disaster image
  target_image    : relative path to post-disaster image
  mask            : relative path to binary mask (inside masks/)
  prompt          : "" (empty — no text conditioning)
  damage_level    : "minor" | "major" | "destroyed"
  xbd_split       : "train" | "test" | "hold" | "tier3"
  event_id        : disaster event name

Usage:
  python scripts/build_stage2_metadata_v2.py
  python scripts/build_stage2_metadata_v2.py --splits train hold tier3 --min_pixels 100
  python scripts/build_stage2_metadata_v2.py --overwrite
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DAMAGE_COLORS = {
    "minor":     (12,  185, 193),
    "major":     (244, 137,  36),
    "destroyed": (248,  90,  64),
}

SPLITS = ["train", "hold", "tier3"]


def find_mask_file(masks_dir: Path, post_stem: str) -> Path:
    """Find RGB damage mask for a given post-disaster stem.

    xBD stores masks as either *_rgb.png (train/test/tier3)
    or plain *.png (hold). Both use the same RGB color encoding.
    """
    for candidate in [f"{post_stem}_rgb.png", f"{post_stem}.png"]:
        p = masks_dir / candidate
        if p.exists():
            return p
    return None


def extract_binary(rgb_arr: np.ndarray, color: tuple) -> np.ndarray:
    r, g, b = color
    mask = (
        (rgb_arr[:, :, 0] == r) &
        (rgb_arr[:, :, 1] == g) &
        (rgb_arr[:, :, 2] == b)
    )
    return (mask.astype(np.uint8)) * 255


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xbd_root", default=str(ROOT / "data_store"),
                   help="Directory containing train/ test/ hold/ tier3/ splits")
    p.add_argument("--output_root", default=str(ROOT / "data_store/full/stage2_by_damage/train_all_levels"),
                   help="Output directory for masks/ and metadata.jsonl")
    p.add_argument("--min_pixels", type=int, default=50,
                   help="Min damaged pixels required to include a sample (default: 50)")
    p.add_argument("--splits", nargs="+", default=SPLITS,
                   help="Which xBD splits to include")
    p.add_argument("--overwrite", action="store_true",
                   help="Allow replacing existing metadata.jsonl and masks/ in output_root")
    return p.parse_args()


def main():
    args = parse_args()
    xbd_root  = Path(args.xbd_root).resolve()
    out_root  = Path(args.output_root).resolve()
    masks_out = out_root / "masks"

    print(f"xBD root : {xbd_root}")
    print(f"Output   : {out_root}")
    print(f"Min px   : {args.min_pixels}")
    print(f"Splits   : {args.splits}")

    meta_path = out_root / "metadata.jsonl"
    summary_path = out_root / "summary.json"

    if (masks_out.exists() or meta_path.exists()) and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing output: {out_root}\n"
            "Pass --overwrite to rebuild this dataset, or choose a new --output_root."
        )

    if masks_out.exists():
        shutil.rmtree(masks_out)
    masks_out.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped_no_px = 0
    skipped_no_mask = 0

    for split in args.splits:
        split_dir  = xbd_root / split
        images_dir = split_dir / "images"
        masks_dir  = split_dir / "masks"

        if not images_dir.exists():
            print(f"\n[{split}] images dir not found, skipping")
            continue

        pre_files = sorted(images_dir.glob("*_pre_disaster.png"))
        print(f"\n[{split}] {len(pre_files)} pairs")

        for pre_path in pre_files:
            stem = pre_path.stem.replace("_pre_disaster", "")  # e.g. hurricane-michael_00000001
            post_path = images_dir / f"{stem}_post_disaster.png"
            if not post_path.exists():
                continue

            post_stem   = f"{stem}_post_disaster"
            mask_src    = find_mask_file(masks_dir, post_stem)
            if mask_src is None:
                skipped_no_mask += 1
                continue

            rgb_arr = np.asarray(Image.open(mask_src).convert("RGB"), dtype=np.uint8)
            event_id = stem.rsplit("_", 2)[0]  # e.g. hurricane-michael

            for level, color in DAMAGE_COLORS.items():
                binary = extract_binary(rgb_arr, color)
                n_px = int(binary.sum()) // 255
                if n_px < args.min_pixels:
                    skipped_no_px += 1
                    continue

                mask_name = f"{stem}_{level}.png"
                Image.fromarray(binary, mode="L").save(masks_out / mask_name)

                rows.append({
                    "condition_image": os.path.relpath(pre_path,  out_root),
                    "target_image":    os.path.relpath(post_path, out_root),
                    "mask":            f"masks/{mask_name}",
                    "prompt":          "",
                    "damage_level":    level,
                    "xbd_split":       split,
                    "event_id":        event_id,
                })

        print(f"  running total: {len(rows)} samples")

    with open(meta_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Summary
    level_counts = Counter(r["damage_level"] for r in rows)
    split_counts = Counter(r["xbd_split"]    for r in rows)
    summary = {
        "total_samples": len(rows),
        "min_pixels": args.min_pixels,
        "splits": args.splits,
        "by_damage_level": {lvl: level_counts[lvl] for lvl in ["minor", "major", "destroyed"]},
        "by_xbd_split": {sp: split_counts[sp] for sp in args.splits},
        "skipped_below_min_pixels": skipped_no_px,
        "skipped_no_mask_file": skipped_no_mask,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 50)
    print(f"Total samples  : {len(rows)}")
    print(f"Skipped (< {args.min_pixels} px): {skipped_no_px}")
    print(f"Skipped (no mask file): {skipped_no_mask}")
    print(f"\nBy damage level:")
    for lvl in ["minor", "major", "destroyed"]:
        print(f"  {lvl:10s}: {level_counts[lvl]}")
    print(f"\nBy xBD split:")
    for sp in args.splits:
        print(f"  {sp:8s}: {split_counts[sp]}")
    print(f"\nMetadata : {meta_path}")
    print(f"Summary  : {summary_path}")
    print(f"Masks    : {masks_out}  ({len(rows)} files)")


if __name__ == "__main__":
    main()
