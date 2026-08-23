"""Build Stage3 manifests for ChangeOS training with synthetic augmentation.

Outputs manifests compatible with scripts/pack_stage3_xview2.py:
  - train_real.jsonl                : xBD train + tier3 real samples (5605→by unique image)
  - train_synth.jsonl               : counterfactual synthetic samples
  - train_real_plus_synth.jsonl     : E3 mix
  - train_real_fewshot_{1,5,10}.jsonl : G1/G2/G3 baselines
  - train_real_fewshot_{1,5,10}_plus_synth.jsonl : G1'/G2'/G3'
  - val.jsonl   : xBD hold (real only, never augmented)
  - test.jsonl  : xBD test (real only, never seen during training)

Each manifest row:
  {
    "sample_id":   "<event>_<id>",
    "split":       "train" | "val" | "test",
    "source_type": "real" | "synthetic",
    "synth_seed":  null | int,
    "pre_image":   "...",
    "post_image":  "...",
    "label_mask":  "...post_disaster_target.png"   # single-channel L mode
  }

For real tier3 / hold (RGB-encoded mask), this script also generates derived
single-channel target PNGs to a normalized location.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

COLOR_TO_CLS = {
    (0, 0, 0): 0,
    (180, 169, 150): 1,
    (12, 185, 193): 2,
    (244, 137, 36): 3,
    (248, 90, 64): 4,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--xbd_train_root", default="data_store/stage2/raw/xbd_train")
    p.add_argument("--xbd_tier3_root", default="data_store/stage2/raw/xbd_tier3")
    p.add_argument("--xbd_hold_root", default="data_store/stage2/raw/xbd_hold")
    p.add_argument("--xbd_test_root", default="data_store/stage2/raw/xbd_test")
    p.add_argument("--synth_manifest",
                   default="data_store/stage3/synthetic_counterfactual/manifest.jsonl")
    p.add_argument("--output_dir", default="data_store/stage3/manifests")
    p.add_argument("--normalized_targets_dir",
                   default="data_store/stage3/normalized_targets",
                   help="Where to write L-mode targets converted from RGB tier3/hold masks.")
    p.add_argument("--fewshot_levels", default="0.01,0.05,0.10")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def normalize_rgb_target(rgb_path: Path, out_path: Path):
    """Convert RGB-encoded xBD target to single-channel L mode (class IDs 0-4)."""
    if out_path.exists():
        return
    arr = np.array(Image.open(rgb_path).convert('RGB'), dtype=np.uint8)
    cls = np.zeros(arr.shape[:2], dtype=np.uint8)
    for color, c in COLOR_TO_CLS.items():
        m = np.all(arr == np.array(color), axis=2)
        cls[m] = c
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cls, mode='L').save(out_path)


def collect_real_split(split_name, split_root_rel, has_l_target, normalized_dir):
    """Return list of manifest rows for a real xBD split."""
    root = ROOT / split_root_rel
    img_dir = root / "images"
    if not img_dir.exists():
        print(f"  warn: {img_dir} missing, skip")
        return []

    rows = []
    for pre in sorted(img_dir.glob("*_pre_disaster.png")):
        image_id = pre.stem.replace("_pre_disaster", "")
        post = img_dir / f"{image_id}_post_disaster.png"
        if not post.exists():
            continue

        if has_l_target:
            # xbd_train: targets/<id>_post_disaster_target.png (already L mode)
            post_tgt = root / "targets" / f"{image_id}_post_disaster_target.png"
            pre_tgt = root / "targets" / f"{image_id}_pre_disaster_target.png"
            if not post_tgt.exists():
                continue
            # ensure pre_tgt exists (xBD train usually has both; if not, derive empty)
            if not pre_tgt.exists():
                # derive: pre target = all no_damage building pixels (same buildings, intact)
                # For simplicity: use post target with damage classes mapped to no_damage
                post_arr = np.array(Image.open(post_tgt).convert('L'))
                pre_arr = (post_arr > 0).astype(np.uint8)  # 0 or 1 (no_damage)
                pre_tgt_out = normalized_dir / split_name / "targets" / f"{image_id}_pre_disaster_target.png"
                pre_tgt_out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pre_arr, mode='L').save(pre_tgt_out)
                pre_tgt = pre_tgt_out
        else:
            # tier3/hold: masks/<id>_post_disaster_rgb.png (RGB-encoded) → convert
            rgb_post = root / "masks" / f"{image_id}_post_disaster_rgb.png"
            if not rgb_post.exists():
                continue
            post_tgt = normalized_dir / split_name / "targets" / f"{image_id}_post_disaster_target.png"
            normalize_rgb_target(rgb_post, post_tgt)
            # pre target: derived as all-no_damage version (buildings intact pre-disaster)
            pre_tgt = normalized_dir / split_name / "targets" / f"{image_id}_pre_disaster_target.png"
            if not pre_tgt.exists():
                post_arr = np.array(Image.open(post_tgt).convert('L'))
                pre_arr = (post_arr > 0).astype(np.uint8)
                Image.fromarray(pre_arr, mode='L').save(pre_tgt)

        rows.append({
            "sample_id": image_id,
            "source_type": "real",
            "synth_seed": None,
            "pre_image": str(pre.relative_to(ROOT)),
            "post_image": str(post.relative_to(ROOT)),
            "label_mask": str(post_tgt.relative_to(ROOT) if post_tgt.is_absolute()
                              else post_tgt.relative_to(ROOT)) if str(post_tgt).startswith(str(ROOT))
                              else str(post_tgt),
        })
    return rows


def collect_synth_rows(synth_manifest_path):
    """Read synthetic counterfactual manifest, convert to xView2 format."""
    out = []
    if not Path(synth_manifest_path).exists():
        print(f"  warn: synth manifest {synth_manifest_path} missing")
        return out
    for l in open(synth_manifest_path):
        r = json.loads(l)
        out.append({
            "sample_id": r["image_id"],
            "source_type": "synthetic",
            "synth_seed": 2026,
            "pre_image": r["pre_path"],
            "post_image": r["synthetic_post_path"],
            "label_mask": r["modified_target_path"],
        })
    return out


def write_manifest(out_path: Path, rows: list, split_name: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            r = dict(r, split=split_name)
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {len(rows):>6}  {out_path}")


def fewshot_sample(real_rows, frac, rng):
    """Stratified sample fraction × len(real_rows). Stratify by event_id (first token)."""
    by_event = {}
    for r in real_rows:
        ev = r["sample_id"].split("_")[0]
        by_event.setdefault(ev, []).append(r)
    out = []
    for ev, samples in by_event.items():
        rng.shuffle(samples)
        n = max(1, int(round(len(samples) * frac)))
        out.extend(samples[:n])
    rng.shuffle(out)
    return out


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir = ROOT / args.normalized_targets_dir

    print("=== collecting real splits ===")
    print("  xbd_train (L-target)...")
    train_real = collect_real_split("train", args.xbd_train_root, has_l_target=True, normalized_dir=normalized_dir)
    print(f"    {len(train_real)} images")

    print("  xbd_tier3 (RGB-target → normalize to L)...")
    tier3_real = collect_real_split("tier3", args.xbd_tier3_root, has_l_target=False, normalized_dir=normalized_dir)
    print(f"    {len(tier3_real)} images")

    print("  xbd_hold (L-target)...")
    hold_real = collect_real_split("hold", args.xbd_hold_root, has_l_target=True, normalized_dir=normalized_dir)
    print(f"    {len(hold_real)} images")

    # xbd_test: needs check — if it has targets/ directory (L mode) use that
    has_l = (ROOT / args.xbd_test_root / "targets").exists()
    print(f"  xbd_test ({'L-target' if has_l else 'RGB→L'})...")
    test_real = collect_real_split("test", args.xbd_test_root, has_l_target=has_l, normalized_dir=normalized_dir)
    print(f"    {len(test_real)} images")

    print("\n=== collecting synthetic ===")
    synth = collect_synth_rows(ROOT / args.synth_manifest)
    print(f"  {len(synth)} synthetic samples")

    # combine train + tier3 for training pool
    real_train_all = train_real + tier3_real

    # write manifests
    print("\n=== writing manifests ===")
    write_manifest(out_dir / "train_real.jsonl", real_train_all, "train")
    write_manifest(out_dir / "train_synth.jsonl", synth, "train")
    write_manifest(out_dir / "train_real_plus_synth.jsonl", real_train_all + synth, "train")

    # few-shot baselines and synth-augmented
    fewshot_levels = [float(x) for x in args.fewshot_levels.split(",")]
    for f in fewshot_levels:
        tag = f"{int(f*100):02d}pct"
        few_real = fewshot_sample(real_train_all, f, random.Random(args.seed))
        write_manifest(out_dir / f"train_real_fewshot_{tag}.jsonl", few_real, "train")
        write_manifest(out_dir / f"train_real_fewshot_{tag}_plus_synth.jsonl", few_real + synth, "train")

    # val / test (always real-only, never augmented)
    write_manifest(out_dir / "val.jsonl", hold_real, "val")
    write_manifest(out_dir / "test.jsonl", test_real, "test")

    print(f"\ndone. manifests in {out_dir}")


if __name__ == "__main__":
    main()
