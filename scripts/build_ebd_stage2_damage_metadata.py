import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import write_jsonl


COLOR_TO_LEVEL = {
    (0, 0, 255): "no_damage",
    (0, 255, 0): "minor",
    (255, 255, 0): "major",
    (255, 0, 0): "destroyed",
}

GRAY_TO_LEVEL = {
    1: "no_damage",
    2: "minor",
    3: "major",
    4: "destroyed",
}

PROMPTS = {
    "minor": "high-resolution satellite image of buildings after disaster, minor building damage, light debris, top-down nadir view",
    "major": "high-resolution satellite image of buildings after disaster, major building damage, partial collapse, heavy debris, top-down nadir view",
    "destroyed": "high-resolution satellite image of buildings after disaster, destroyed buildings, collapsed structures, severe debris, top-down nadir view",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Build Stage2 damage-level metadata from EBD colored masks.")
    parser.add_argument("--raw_root", default="data_store/stage2/raw/ebd/EBD")
    parser.add_argument("--output_root", default="data_store/stage2/processed/ebd_by_damage_all_levels")
    parser.add_argument("--min_pixels", type=int, default=50)
    parser.add_argument("--hold_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["minor", "major", "destroyed"],
        choices=["no_damage", "minor", "major", "destroyed"],
    )
    parser.add_argument("--exclude_events", nargs="*", default=[])
    return parser.parse_args()


def _event_type(event_name: str) -> str:
    text = event_name.lower()
    if "hurricane" in text:
        return "hurricane"
    if "earthquake" in text:
        return "earthquake"
    if "flood" in text:
        return "flood"
    if "volcano" in text or "eruption" in text:
        return "volcano"
    if "tornado" in text:
        return "tornado"
    return "other"


def _base_id(path: Path) -> str:
    stem = path.stem
    for suffix in ("_post_disaster", "_pre_disaster"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _rel_from_output(output_root: Path, path: Path) -> str:
    return str(path.resolve().relative_to(output_root.resolve())).replace("\\", "/")


def _rel_to_output(output_root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(output_root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve().relative_to(output_root.resolve().parent).as_posix())


def _path_relative_to_output_root(raw_root: Path, path: Path) -> str:
    return str(Path("../../raw/ebd/EBD") / path.resolve().relative_to(raw_root.resolve())).replace("\\", "/")


def _binary_mask_from_color(mask_path: Path, color: tuple[int, int, int]) -> Image.Image:
    arr = np.asarray(Image.open(mask_path).convert("RGB"), dtype=np.uint8)
    color_np = np.array(color, dtype=np.uint8)
    binary = np.all(arr == color_np, axis=-1).astype(np.uint8) * 255
    return Image.fromarray(binary, mode="L")


def _binary_mask_from_gray(mask_path: Path, value: int) -> Image.Image:
    arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    binary = (arr == value).astype(np.uint8) * 255
    return Image.fromarray(binary, mode="L")


def _nonzero_pixels(img: Image.Image) -> int:
    return int(np.count_nonzero(np.asarray(img)))


def _write_rows_by_group(rows, output_root: Path):
    splits_dir = output_root / "splits"
    levels_dir = output_root / "by_damage_level"
    events_dir = output_root / "by_event"
    splits_dir.mkdir(parents=True, exist_ok=True)
    levels_dir.mkdir(parents=True, exist_ok=True)
    events_dir.mkdir(parents=True, exist_ok=True)

    by_split = defaultdict(list)
    by_level = defaultdict(list)
    by_event = defaultdict(list)
    for row in rows:
        by_split[row["ebd_split"]].append(row)
        by_level[row["damage_level"]].append(row)
        by_event[row["event_id"]].append(row)

    for split, split_rows in sorted(by_split.items()):
        write_jsonl(str(splits_dir / f"metadata_{split}.jsonl"), split_rows)
    for level, level_rows in sorted(by_level.items()):
        write_jsonl(str(levels_dir / f"metadata_{level}.jsonl"), level_rows)
    for event, event_rows in sorted(by_event.items()):
        safe = event.lower().replace(" ", "-")
        write_jsonl(str(events_dir / f"metadata_{safe}.jsonl"), event_rows)

    prompt_rows = []
    for row in rows:
        item = dict(row)
        item["prompt"] = PROMPTS.get(
            item["damage_level"],
            "high-resolution satellite image of buildings after disaster, damaged buildings, debris, top-down nadir view",
        )
        prompt_rows.append(item)
    write_jsonl(str(output_root / "metadata_damage_prompt.jsonl"), prompt_rows)

    for split, split_rows in sorted(by_split.items()):
        out = []
        for row in split_rows:
            item = dict(row)
            item["prompt"] = PROMPTS.get(item["damage_level"], item["prompt"])
            out.append(item)
        write_jsonl(str(splits_dir / f"metadata_{split}_damage_prompt.jsonl"), out)

    return by_split, by_level, by_event


def main():
    args = parse_args()
    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = ROOT / raw_root
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    mask_out_dir = output_root / "masks"
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    events = sorted([p for p in raw_root.iterdir() if p.is_dir() and p.name not in set(args.exclude_events)])
    rng = random.Random(args.seed)
    shuffled_events = list(events)
    rng.shuffle(shuffled_events)
    hold_count = max(1, round(len(shuffled_events) * args.hold_ratio)) if len(shuffled_events) > 1 else 0
    hold_events = {p.name for p in shuffled_events[:hold_count]}

    rows = []
    skipped_missing = 0
    skipped_small = 0
    skipped_level = Counter()
    by_event_pairs = Counter()
    levels = set(args.levels)

    for event_dir in events:
        event = event_dir.name
        event_type = _event_type(event)
        images_dir = event_dir / "images"
        masks_dir = event_dir / "masks"
        colored_dir = masks_dir / "colored_masks"
        if not images_dir.exists() or not masks_dir.exists():
            skipped_missing += 1
            continue

        split = "hold" if event in hold_events else "train"
        for post_img in sorted(images_dir.glob("*_post_disaster.png")):
            base = _base_id(post_img)
            pre_img = images_dir / f"{base}_pre_disaster.png"
            color_mask = colored_dir / f"{base}_post_disaster.png"
            gray_mask = masks_dir / f"{base}_post_disaster.png"
            if not pre_img.exists() or not (color_mask.exists() or gray_mask.exists()):
                skipped_missing += 1
                continue
            by_event_pairs[event] += 1

            if color_mask.exists():
                level_sources = [(level, lambda p=color_mask, c=color: _binary_mask_from_color(p, c)) for color, level in COLOR_TO_LEVEL.items()]
            else:
                level_sources = [(level, lambda p=gray_mask, v=value: _binary_mask_from_gray(p, v)) for value, level in GRAY_TO_LEVEL.items()]

            for level, mask_builder in level_sources:
                if level not in levels:
                    skipped_level[level] += 1
                    continue
                binary = mask_builder()
                mask_pixels = _nonzero_pixels(binary)
                if mask_pixels < args.min_pixels:
                    skipped_small += 1
                    continue
                out_name = f"{event}_{base}_{level}.png"
                out_mask = mask_out_dir / out_name
                binary.save(out_mask)
                rows.append(
                    {
                        "condition_image": _path_relative_to_output_root(raw_root, pre_img),
                        "target_image": _path_relative_to_output_root(raw_root, post_img),
                        "mask": _rel_from_output(output_root, out_mask),
                        "prompt": PROMPTS.get(level, "high-resolution satellite image of buildings after disaster"),
                        "damage_level": level,
                        "damage_label": level,
                        "source_dataset": "ebd",
                        "ebd_split": split,
                        "xbd_split": split,
                        "event_id": event,
                        "event_type": event_type,
                        "sample_id": f"ebd_{event}_{base}_{level}",
                        "mask_pixels": mask_pixels,
                    }
                )

    rows.sort(key=lambda r: (r["ebd_split"], r["event_id"], r["sample_id"]))
    write_jsonl(str(output_root / "metadata.jsonl"), rows)
    by_split, by_level, by_event = _write_rows_by_group(rows, output_root)

    summary = {
        "total_samples": len(rows),
        "min_pixels": args.min_pixels,
        "raw_root": str(raw_root.relative_to(ROOT)),
        "output_root": str(output_root.relative_to(ROOT)),
        "levels": sorted(levels),
        "hold_events": sorted(hold_events),
        "by_split": {k: len(v) for k, v in sorted(by_split.items())},
        "by_damage_level": dict(Counter(row["damage_level"] for row in rows)),
        "by_event_type": dict(Counter(row["event_type"] for row in rows)),
        "by_event": {k: len(v) for k, v in sorted(by_event.items())},
        "raw_pairs_by_event": dict(sorted(by_event_pairs.items())),
        "skipped_missing": skipped_missing,
        "skipped_below_min_pixels": skipped_small,
        "skipped_by_level": dict(skipped_level),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    split_summary = {
        split: {
            "count": len(split_rows),
            "by_damage_level": dict(Counter(row["damage_level"] for row in split_rows)),
            "by_event_type": dict(Counter(row["event_type"] for row in split_rows)),
        }
        for split, split_rows in sorted(by_split.items())
    }
    splits_dir = output_root / "splits"
    (splits_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
