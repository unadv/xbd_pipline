import argparse
import sys
from pathlib import Path
from typing import Dict

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Resize synthetic post images to match label mask size")
    p.add_argument(
        "--synthetic_index",
        type=str,
        default="data_store/full/stage3/synthetic/synthetic_index.jsonl",
    )
    p.add_argument("--stage2_route", type=str, required=True)
    p.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--max_items", type=int, default=None)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def _resolve(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return project_root / p


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    rows = read_jsonl(args.synthetic_index)

    stats: Dict[str, int] = {
        "total": 0,
        "matched": 0,
        "resized": 0,
        "missing": 0,
        "skipped": 0,
    }

    for row in rows:
        if row.get("source_type") != "synthetic":
            continue
        if row.get("stage2_route") != args.stage2_route:
            continue

        stats["total"] += 1
        if args.max_items and stats["total"] > args.max_items:
            break

        post_path = _resolve(row["post_image"], project_root)
        label_path = _resolve(row["label_mask"], project_root)
        if not post_path.exists() or not label_path.exists():
            stats["missing"] += 1
            continue

        post_img = Image.open(post_path).convert("RGB")
        label_img = Image.open(label_path).convert("L")
        if post_img.size == label_img.size:
            stats["matched"] += 1
            continue

        stats["resized"] += 1
        if not args.dry_run:
            resized = post_img.resize(label_img.size, Image.BILINEAR)
            resized.save(post_path)

    print(f"resize complete: {stats}")


if __name__ == "__main__":
    main()
