import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl

REQUIRED_FIELDS = {
    "sample_id",
    "pre_image",
    "post_image",
    "label_mask",
    "split",
    "source_type",
}


def parse_args():
    p = argparse.ArgumentParser(description="Pack Stage3 manifests into xView2-compatible split folders")
    p.add_argument("--train_manifest", type=str, required=True)
    p.add_argument("--val_manifest", type=str, required=True)
    p.add_argument("--test_manifest", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--project_root", type=str, default=str(ROOT))
    p.add_argument("--link_mode", type=str, default="hardlink", choices=["hardlink", "copy", "symlink"])
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def _resolve(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (project_root / p).resolve()


def _derive_pre_target(post_target_path: Path) -> Path:
    name = post_target_path.name
    if "_post_disaster_target.png" in name:
        pre_name = name.replace("_post_disaster_target.png", "_pre_disaster_target.png")
        return post_target_path.with_name(pre_name)
    if "_post_" in name:
        pre_name = name.replace("_post_", "_pre_", 1)
        return post_target_path.with_name(pre_name)
    raise ValueError(f"cannot derive pre target from {post_target_path}")


def _ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def _link_or_copy(src: Path, dst: Path, mode: str):
    _ensure_parent(dst)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "symlink":
        rel = os.path.relpath(src, start=dst.parent)
        dst.symlink_to(rel)
        return

    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _validate_rows(rows: Iterable[Dict], split: str):
    for i, row in enumerate(rows):
        missing = [k for k in REQUIRED_FIELDS if k not in row]
        if missing:
            raise ValueError(f"{split}: row {i} missing fields {missing}")
        if row["split"] != split:
            raise ValueError(f"{split}: row {i} has split={row['split']}")
        if row["source_type"] not in {"real", "synthetic"}:
            raise ValueError(f"{split}: row {i} invalid source_type={row['source_type']}")


def _unique_stem(base_post_stem: str, used: Dict[str, int]) -> str:
    if base_post_stem not in used:
        used[base_post_stem] = 0
        return base_post_stem
    used[base_post_stem] += 1
    return f"{base_post_stem}__dup{used[base_post_stem]}"


def _normalize_post_stem(row: Dict) -> str:
    sid = str(row.get("sample_id", ""))
    post_stem = sid if sid else Path(str(row["post_image"])).stem
    if "_post_disaster" not in post_stem:
        post_stem = f"{post_stem}_post_disaster"

    if row.get("source_type") == "synthetic":
        seed = row.get("synth_seed")
        seed_tag = f"s{seed}" if seed is not None else "sunk"
        post_stem = post_stem.replace("_post_disaster", f"_synthetic_{seed_tag}_post_disaster")

    return post_stem


def _pack_split(
    rows: List[Dict],
    split: str,
    out_dir: Path,
    project_root: Path,
    link_mode: str,
):
    split_dir = out_dir / split
    img_dir = split_dir / "images"
    tgt_dir = split_dir / "targets"
    img_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    used: Dict[str, int] = {}
    packed = []

    for row in rows:
        pre_src = _resolve(row["pre_image"], project_root)
        post_src = _resolve(row["post_image"], project_root)
        post_tgt_src = _resolve(row["label_mask"], project_root)
        pre_tgt_src = _derive_pre_target(post_tgt_src)

        for p in [pre_src, post_src, post_tgt_src, pre_tgt_src]:
            if not p.exists():
                raise FileNotFoundError(f"{split}: missing file {p}")

        post_stem = _unique_stem(_normalize_post_stem(row), used)
        pre_stem = post_stem.replace("_post_disaster", "_pre_disaster")

        pre_img_dst = img_dir / f"{pre_stem}.png"
        post_img_dst = img_dir / f"{post_stem}.png"
        pre_tgt_dst = tgt_dir / f"{pre_stem}_target.png"
        post_tgt_dst = tgt_dir / f"{post_stem}_target.png"

        _link_or_copy(pre_src, pre_img_dst, link_mode)
        _link_or_copy(post_src, post_img_dst, link_mode)
        _link_or_copy(pre_tgt_src, pre_tgt_dst, link_mode)
        _link_or_copy(post_tgt_src, post_tgt_dst, link_mode)

        packed.append(
            {
                "source_sample_id": row["sample_id"],
                "source_type": row["source_type"],
                "synth_seed": row.get("synth_seed"),
                "packed_pre_image": str(pre_img_dst),
                "packed_post_image": str(post_img_dst),
                "packed_pre_target": str(pre_tgt_dst),
                "packed_post_target": str(post_tgt_dst),
            }
        )

    return {
        "split": split,
        "rows": len(rows),
        "packed": len(packed),
        "dir": str(split_dir),
        "records": packed,
    }


def _check_no_leakage(train_rows: List[Dict], val_rows: List[Dict], test_rows: List[Dict]):
    train_ids = {r["sample_id"] for r in train_rows}
    val_ids = {r["sample_id"] for r in val_rows}
    test_ids = {r["sample_id"] for r in test_rows}

    inter_train_val = sorted(train_ids & val_ids)
    inter_train_test = sorted(train_ids & test_ids)
    inter_val_test = sorted(val_ids & test_ids)

    if inter_train_val:
        raise ValueError(f"train/val leakage sample_ids={inter_train_val[:10]}")
    if inter_train_test:
        raise ValueError(f"train/test leakage sample_ids={inter_train_test[:10]}")
    if inter_val_test:
        raise ValueError(f"val/test leakage sample_ids={inter_val_test[:10]}")


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()

    train_rows = read_jsonl(args.train_manifest)
    val_rows = read_jsonl(args.val_manifest)
    test_rows = read_jsonl(args.test_manifest)

    _validate_rows(train_rows, "train")
    _validate_rows(val_rows, "val")
    _validate_rows(test_rows, "test")
    _check_no_leakage(train_rows, val_rows, test_rows)

    out_dir = Path(args.output_dir).resolve()
    if args.rebuild and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_info = _pack_split(train_rows, "train", out_dir, project_root, args.link_mode)
    val_info = _pack_split(val_rows, "val", out_dir, project_root, args.link_mode)
    test_info = _pack_split(test_rows, "test", out_dir, project_root, args.link_mode)

    summary = {
        "project_root": str(project_root),
        "output_dir": str(out_dir),
        "link_mode": args.link_mode,
        "splits": {
            "train": {k: v for k, v in train_info.items() if k != "records"},
            "val": {k: v for k, v in val_info.items() if k != "records"},
            "test": {k: v for k, v in test_info.items() if k != "records"},
        },
    }

    (out_dir / "pack_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "train_records.json").write_text(json.dumps(train_info["records"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_records.json").write_text(json.dumps(val_info["records"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "test_records.json").write_text(json.dumps(test_info["records"], indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"packed xView2 dataset: {out_dir}")
    print(f"train/val/test rows: {len(train_rows)}/{len(val_rows)}/{len(test_rows)}")


if __name__ == "__main__":
    main()
