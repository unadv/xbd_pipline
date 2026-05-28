import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _rel(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")


def _event_id(stem: str) -> str:
    return stem.split("_")[0]


def _damage_pixels(mask_path: Path) -> int:
    arr = np.asarray(Image.open(mask_path).convert("L"))
    return int(((arr >= 2) & (arr <= 4)).sum())


def _collect_rows(split_root: Path, split: str, project_root: Path) -> List[Dict]:
    rows = []
    for pre in sorted((split_root / "images").glob("*_pre_disaster.png")):
        pre_stem = pre.stem
        post_stem = pre_stem.replace("_pre_disaster", "_post_disaster")
        post = split_root / "images" / f"{post_stem}.png"
        label = split_root / "targets" / f"{post_stem}_target.png"
        if not post.exists() or not label.exists():
            continue
        rows.append(
            {
                "sample_id": post_stem,
                "pre_image": _rel(pre, project_root),
                "post_image": _rel(post, project_root),
                "label_mask": _rel(label, project_root),
                "split": split,
                "source_type": "real",
                "event_id": _event_id(post_stem),
                "fewshot_level": "smoke",
                "synth_seed": None,
                "stage2_route": "real-only",
                "damage_pixels": _damage_pixels(label),
            }
        )
    return rows


def _stratified_sample(rows: List[Dict], n: int, seed: int) -> List[Dict]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    damaged = [r for r in rows if int(r.get("damage_pixels", 0)) > 0]
    clean = [r for r in rows if int(r.get("damage_pixels", 0)) <= 0]
    n_damaged = min(len(damaged), max(1, int(round(n * 0.65))))
    n_clean = min(len(clean), n - n_damaged)
    if n_damaged + n_clean < n:
        n_damaged = min(len(damaged), n - n_clean)
    selected = rng.sample(damaged, n_damaged) + rng.sample(clean, n_clean)
    rng.shuffle(selected)
    return selected[:n]


def _split_train_val(rows: List[Dict], val_n: int, seed: int):
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    val = _stratified_sample(rows, val_n, seed + 17)
    val_ids = {r["sample_id"] for r in val}
    train_pool = [r for r in rows if r["sample_id"] not in val_ids]
    return train_pool, val


def _write_jsonl(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _with_split(rows: List[Dict], split: str) -> List[Dict]:
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = split
        out.append(item)
    return out


def main():
    p = argparse.ArgumentParser(description="Build Stage3 manifests from current xBD raw folders.")
    p.add_argument("--project_root", default=str(ROOT))
    p.add_argument("--raw_root", default="data_store/stage2/raw")
    p.add_argument("--output_root", default="data_store/stage3/processed/xbd_current")
    p.add_argument("--train_n", type=int, default=200)
    p.add_argument("--val_n", type=int, default=80)
    p.add_argument("--test_n", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    project_root = Path(args.project_root).resolve()
    raw_root = (project_root / args.raw_root).resolve()
    output_root = (project_root / args.output_root).resolve()

    train_all = _collect_rows(raw_root / "xbd_train", "train", project_root)
    hold_all = _collect_rows(raw_root / "xbd_hold", "test", project_root)
    train_pool, val_all = _split_train_val(train_all, args.val_n, args.seed)

    train_rows = _stratified_sample(train_pool, args.train_n, args.seed + 1)
    val_rows = _stratified_sample(val_all, args.val_n, args.seed + 2)
    test_rows = _stratified_sample(hold_all, args.test_n, args.seed + 3)

    train_rows = _with_split(train_rows, "train")
    val_rows = _with_split(val_rows, "val")
    test_rows = _with_split(test_rows, "test")

    _write_jsonl(output_root / "train_real_smoke.jsonl", train_rows)
    _write_jsonl(output_root / "val_real_smoke.jsonl", val_rows)
    _write_jsonl(output_root / "test_real_smoke.jsonl", test_rows)

    summary = {
        "train_all": len(train_all),
        "hold_all": len(hold_all),
        "train_smoke": len(train_rows),
        "val_smoke": len(val_rows),
        "test_smoke": len(test_rows),
        "train_damage_rows": sum(1 for r in train_rows if r["damage_pixels"] > 0),
        "val_damage_rows": sum(1 for r in val_rows if r["damage_pixels"] > 0),
        "test_damage_rows": sum(1 for r in test_rows if r["damage_pixels"] > 0),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
