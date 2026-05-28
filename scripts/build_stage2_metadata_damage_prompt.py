import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


PROMPTS = {
    "no_damage": "high-resolution satellite image of intact urban buildings, intact rooftops, top-down nadir view, no damage, no debris",
    "minor_damage": "high-resolution satellite image of slightly damaged urban buildings, minor roof damage, light debris, top-down nadir view",
    "major_damage": "high-resolution satellite image of heavily damaged urban buildings, major roof collapse, heavy debris, top-down nadir view",
    "destroyed": "high-resolution satellite image of destroyed urban buildings, collapsed structures, severe debris, top-down nadir view",
}

COLOR_MAP = {
    (180, 169, 150): "no_damage",
    (12, 185, 193): "minor_damage",
    (244, 137, 36): "major_damage",
    (248, 90, 64): "destroyed",
}

GRAY_LABEL_MAP = {
    1: "no_damage",
    2: "minor_damage",
    3: "major_damage",
    4: "destroyed",
}

SEVERITY_ORDER = ["no_damage", "minor_damage", "major_damage", "destroyed"]
SEVERITY_RANK = {name: i for i, name in enumerate(SEVERITY_ORDER)}


def parse_args():
    p = argparse.ArgumentParser(description="Build stage2 metadata with auto prompts from RGB damage masks")
    p.add_argument(
        "--metadata_in",
        type=str,
        default="data_store/full/stage2/train/metadata.jsonl",
    )
    p.add_argument(
        "--data_root",
        type=str,
        default="data_store/full/stage2/train",
    )
    p.add_argument(
        "--output",
        type=str,
        default="data_store/full/stage2/train/metadata_damage_prompt.jsonl",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="majority",
        choices=["majority", "damaged_majority", "max_severity"],
        help="Label selection strategy from per-image damage counts.",
    )
    p.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Optional JSON summary output.",
    )
    return p.parse_args()


def _count_rgb_labels(rgb_np: np.ndarray) -> Dict[str, int]:
    counts = {label: 0 for label in COLOR_MAP.values()}
    for color, label in COLOR_MAP.items():
        color_np = np.array(color, dtype=np.uint8)
        mask = np.all(rgb_np == color_np, axis=-1)
        counts[label] = int(mask.sum())
    return counts


def _count_gray_labels(gray_np: np.ndarray) -> Dict[str, int]:
    counts = {label: 0 for label in COLOR_MAP.values()}
    vals, cnts = np.unique(gray_np, return_counts=True)
    for v, c in zip(vals.tolist(), cnts.tolist()):
        label = GRAY_LABEL_MAP.get(int(v))
        if label:
            counts[label] += int(c)
    return counts


def _choose_label(counts: Dict[str, int], mode: str) -> str:
    total = sum(counts.values())
    if total <= 0:
        return "no_damage"

    if mode == "max_severity":
        for label in reversed(SEVERITY_ORDER):
            if counts.get(label, 0) > 0:
                return label

    if mode == "damaged_majority":
        damaged = {k: counts[k] for k in ("minor_damage", "major_damage", "destroyed")}
        if sum(damaged.values()) > 0:
            return max(damaged.items(), key=lambda kv: (kv[1], SEVERITY_RANK[kv[0]]))[0]
        return "no_damage"

    return max(counts.items(), key=lambda kv: (kv[1], SEVERITY_RANK[kv[0]]))[0]


def _resolve_path(root: Path, rel_path: str) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return root / p


def main():
    args = parse_args()
    meta_in = Path(args.metadata_in).resolve()
    data_root = Path(args.data_root).resolve()
    out_path = Path(args.output).resolve()

    rows = read_jsonl(str(meta_in))
    if not rows:
        raise SystemExit(f"no rows found in metadata: {meta_in}")

    summary = {
        "total": 0,
        "by_label": {k: 0 for k in COLOR_MAP.values()},
        "mode": args.mode,
        "missing_masks": 0,
        "fallback_gray": 0,
    }

    new_rows = []
    for row in rows:
        mask_rel = row.get("mask")
        if not mask_rel:
            summary["missing_masks"] += 1
            row["damage_label"] = "no_damage"
            row["prompt"] = PROMPTS["no_damage"]
            new_rows.append(row)
            continue

        mask_path = _resolve_path(data_root, mask_rel)
        if not mask_path.exists():
            summary["missing_masks"] += 1
            row["damage_label"] = "no_damage"
            row["prompt"] = PROMPTS["no_damage"]
            new_rows.append(row)
            continue

        rgb = Image.open(mask_path).convert("RGB")
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        counts = _count_rgb_labels(rgb_np)

        if sum(counts.values()) == 0:
            gray = rgb.convert("L")
            gray_np = np.asarray(gray, dtype=np.uint8)
            counts = _count_gray_labels(gray_np)
            summary["fallback_gray"] += 1

        label = _choose_label(counts, args.mode)
        summary["total"] += 1
        summary["by_label"][label] += 1

        row["damage_label"] = label
        row["prompt"] = PROMPTS.get(label, PROMPTS["no_damage"])
        new_rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = write_jsonl(str(out_path), new_rows)
    summary_path = args.summary or str(out_path).replace(".jsonl", ".summary.json")
    Path(summary_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"metadata written: {out_path} ({n} rows)")
    print(f"summary written: {summary_path}")


if __name__ == "__main__":
    main()
