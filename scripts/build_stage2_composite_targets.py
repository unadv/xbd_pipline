"""Build composite targets for xBD by-damage Stage2 dataset.

For each sample (condition=pre, target=post, mask=binary damage mask), we
construct a composite target where:
  - mask region (1):  taken from post-disaster image (damage appearance)
  - non-mask region (0): taken from pre-disaster image (unchanged context)

This enforces the SD inpainting protocol `target_outside == condition_outside`,
eliminating the inconsistent training signal where the original post-disaster
target contains damage to OTHER buildings (not in the current sample's mask)
while the condition shows them intact.

Outputs:
  - targets_composite/<sample_stem>.png       (one composite per sample)
  - metadata.jsonl                              (same as input, plus target_composite field)
  - splits/metadata_{train,hold,tier3}.jsonl    (split versions)
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def join_path(base: Path, rel: str) -> Path:
    """Join base + rel using string-level normalization (no symlink resolution).
    This is critical when base is a symlink: Path.resolve() would resolve the
    symlink first, breaking relative paths like '../../../train/...'.
    """
    return Path(os.path.normpath(os.path.join(str(base), rel)))

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--data_root",
        default="data_store/stage2/processed/xbd_by_damage_all_levels",
        help="Root of the by-damage dataset (contains masks/, metadata.jsonl, splits/).",
    )
    p.add_argument("--composite_subdir", default="targets_composite")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify_only", action="store_true", help="Only verify a few samples without writing.")
    return p.parse_args()


def composite(pre_arr: np.ndarray, post_arr: np.ndarray, mask_arr: np.ndarray) -> np.ndarray:
    """Composite mask=1 region from post, mask=0 region from pre. All HWC uint8."""
    assert pre_arr.shape == post_arr.shape, f"pre/post shape mismatch: {pre_arr.shape} vs {post_arr.shape}"
    assert pre_arr.shape[:2] == mask_arr.shape, f"image/mask shape mismatch: {pre_arr.shape[:2]} vs {mask_arr.shape}"
    m = (mask_arr > 128).astype(np.uint8)[..., None]  # HxWx1
    return (post_arr * m + pre_arr * (1 - m)).astype(np.uint8)


def process_one(sample: dict, data_root: Path, out_dir: Path, overwrite: bool) -> dict:
    cond_p = join_path(data_root, sample["condition_image"])
    post_p = join_path(data_root, sample["target_image"])
    mask_p = join_path(data_root, sample["mask"])

    if not cond_p.exists():
        raise FileNotFoundError(f"condition not found: {cond_p}")
    if not post_p.exists():
        raise FileNotFoundError(f"target not found: {post_p}")
    if not mask_p.exists():
        raise FileNotFoundError(f"mask not found: {mask_p}")

    # use mask stem as composite name (already encodes damage_level)
    composite_name = Path(sample["mask"]).stem + "_composite.png"
    composite_path = out_dir / composite_name

    if composite_path.exists() and not overwrite:
        pass  # skip generation
    else:
        pre_arr = np.array(Image.open(cond_p).convert("RGB"))
        post_arr = np.array(Image.open(post_p).convert("RGB"))
        mask_arr = np.array(Image.open(mask_p).convert("L"))
        comp = composite(pre_arr, post_arr, mask_arr)
        Image.fromarray(comp).save(composite_path)

    new_sample = dict(sample)
    # target_composite relative to data_root
    new_sample["target_composite"] = f"{out_dir.relative_to(data_root)}/{composite_name}"
    return new_sample


def main():
    args = parse_args()
    data_root = ROOT / args.data_root   # do NOT resolve: data_root may be a symlink
    out_dir = data_root / args.composite_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # process global metadata
    meta_path = data_root / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata not found: {meta_path}")

    samples = [json.loads(l) for l in meta_path.open("r", encoding="utf-8") if l.strip()]
    print(f"loaded {len(samples)} samples from {meta_path}")

    if args.verify_only:
        # process first 3 samples for verification
        for s in samples[:3]:
            ns = process_one(s, data_root, out_dir, overwrite=True)
            print(f"  ok: {ns['target_composite']}")
        return

    # process all
    new_samples = []
    for i, s in enumerate(samples):
        ns = process_one(s, data_root, out_dir, overwrite=args.overwrite)
        new_samples.append(ns)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(samples)}")

    # write back metadata
    out_meta = data_root / "metadata.jsonl"
    with out_meta.open("w", encoding="utf-8") as f:
        for s in new_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"updated: {out_meta}")

    # update split metadata files
    splits_dir = data_root / "splits"
    if splits_dir.exists():
        # build lookup by (xbd_split, image_id-ish)
        for split_name in ["train", "hold", "tier3"]:
            split_meta = splits_dir / f"metadata_{split_name}.jsonl"
            if not split_meta.exists():
                continue
            split_samples = [json.loads(l) for l in split_meta.open("r", encoding="utf-8") if l.strip()]
            # match by mask path (unique key)
            comp_by_mask = {s["mask"]: s["target_composite"] for s in new_samples}
            updated = 0
            for ss in split_samples:
                if ss["mask"] in comp_by_mask:
                    ss["target_composite"] = comp_by_mask[ss["mask"]]
                    updated += 1
            with split_meta.open("w", encoding="utf-8") as f:
                for ss in split_samples:
                    f.write(json.dumps(ss, ensure_ascii=False) + "\n")
            print(f"updated: {split_meta} ({updated}/{len(split_samples)} samples)")

    print(f"\ncomposite images written to: {out_dir}")
    print(f"total: {len(new_samples)} composite targets")


if __name__ == "__main__":
    main()
