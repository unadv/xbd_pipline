import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Validate stage datasets")
    p.add_argument("--stage", type=str, choices=["stage1", "stage2"], required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--metadata_path", type=str, required=True)
    return p.parse_args()


def validate_stage1(data_root: Path, rows):
    req = {"file_name", "text"}
    errs = []
    for i, row in enumerate(rows):
        miss = req - row.keys()
        if miss:
            errs.append(f"row {i}: missing {sorted(miss)}")
            continue
        if not (data_root / row["file_name"]).exists():
            errs.append(f"row {i}: missing image {(data_root / row['file_name'])}")
        if not str(row["text"]).strip():
            errs.append(f"row {i}: empty text")
    return errs


def validate_stage2(data_root: Path, rows):
    req = {"condition_image", "target_image", "mask", "prompt", "target_composite"}
    errs = []
    bg_l1 = []
    for i, row in enumerate(rows):
        miss = req - row.keys()
        if miss:
            errs.append(f"row {i}: missing {sorted(miss)}")
            continue
        cp = data_root / row["condition_image"]
        tp = data_root / row["target_image"]
        mp = data_root / row["mask"]
        gp = data_root / row["target_composite"]
        for p in [cp, tp, mp, gp]:
            if not p.exists():
                errs.append(f"row {i}: missing path {p}")
        if not str(row["prompt"]).strip():
            errs.append(f"row {i}: empty prompt")
            continue
        if not (cp.exists() and tp.exists() and mp.exists() and gp.exists()):
            continue
        c = np.array(Image.open(cp).convert("RGB"), dtype=np.float32)
        g = np.array(Image.open(gp).convert("RGB"), dtype=np.float32)
        m = np.array(Image.open(mp).convert("L"), dtype=np.uint8)
        if m.shape != g.shape[:2]:
            m = np.array(Image.fromarray(m).resize((g.shape[1], g.shape[0]), Image.NEAREST), dtype=np.uint8)
        if c.shape != g.shape:
            c = np.array(Image.fromarray(c.astype(np.uint8)).resize((g.shape[1], g.shape[0]), Image.BILINEAR), dtype=np.float32)
        mb = (m > 0).astype(np.float32)
        out_mask = (1.0 - mb)[:, :, None]
        denom = max(float(out_mask.sum()) * 3.0, 1.0)
        bg_l1.append(float(np.abs(g - c).sum() / denom))
        if np.unique((m > 0).astype(np.uint8)).tolist() not in ([0], [1], [0, 1]):
            errs.append(f"row {i}: mask is not binary")
    if bg_l1:
        print(f"stage2 background_l1_mean={float(np.mean(bg_l1)):.6f}")
    return errs


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    rows = read_jsonl(args.metadata_path)
    if not rows:
        raise SystemExit("metadata empty")
    if args.stage == "stage1":
        errs = validate_stage1(data_root, rows)
    else:
        errs = validate_stage2(data_root, rows)
    if errs:
        for e in errs[:100]:
            print(e)
        raise SystemExit(f"validation failed: {len(errs)} errors")
    print(f"validation passed: stage={args.stage}, samples={len(rows)}")


if __name__ == "__main__":
    main()

