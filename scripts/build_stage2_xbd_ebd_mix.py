import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _normalize_row(row, source: str):
    item = dict(row)
    item["source_dataset"] = source
    if source == "xbd":
        item["mask"] = str(Path("../xbd_by_damage_all_levels") / item["mask"]).replace("\\", "/")
    elif source == "ebd":
        item["mask"] = str(Path("../ebd_by_damage_all_levels") / item["mask"]).replace("\\", "/")
    item["damage_level"] = str(item.get("damage_level") or item.get("damage_label"))
    item["damage_label"] = item["damage_level"]
    return item


def _load_split(xbd_split_dir: Path, ebd_split_dir: Path, split: str):
    rows = []
    xbd_path = xbd_split_dir / f"metadata_{split}_damage_prompt.jsonl"
    if xbd_path.exists():
        rows.extend(_normalize_row(row, "xbd") for row in _read_jsonl(xbd_path))
    ebd_path = ebd_split_dir / f"metadata_{split}_damage_prompt.jsonl"
    if ebd_path.exists():
        rows.extend(_normalize_row(row, "ebd") for row in _read_jsonl(ebd_path))
    return rows


def _balanced_by_source_level(rows, max_per_source_level: int, seed: int):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("source_dataset", "unknown"), row.get("damage_level", "unknown"))].append(row)
    out = []
    for key in sorted(groups):
        group = list(groups[key])
        rng.shuffle(group)
        out.extend(group[:max_per_source_level])
    rng.shuffle(out)
    return out


def _summary(rows):
    return {
        "count": len(rows),
        "by_source": dict(Counter(row.get("source_dataset", "unknown") for row in rows)),
        "by_damage_level": dict(Counter(row.get("damage_level", "unknown") for row in rows)),
        "by_source_damage": {
            f"{source}/{level}": count
            for (source, level), count in sorted(Counter((row.get("source_dataset", "unknown"), row.get("damage_level", "unknown")) for row in rows).items())
        },
        "by_event_type": dict(Counter(row.get("event_type", row.get("xbd_split", "unknown")) for row in rows)),
    }


def main():
    parser = argparse.ArgumentParser(description="Build mixed xBD+EBD Stage2 metadata manifests.")
    parser.add_argument("--xbd_root", default="data_store/stage2/processed/xbd_by_damage_all_levels")
    parser.add_argument("--ebd_root", default="data_store/stage2/processed/ebd_by_damage_all_levels")
    parser.add_argument("--output_root", default="data_store/stage2/processed/xbd_ebd_by_damage_all_levels")
    parser.add_argument("--max_per_source_level", type=int, default=850)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    xbd_root = ROOT / args.xbd_root
    ebd_root = ROOT / args.ebd_root
    output_root = ROOT / args.output_root
    split_dir = output_root / "splits"

    xbd_split_dir = xbd_root / "splits"
    ebd_split_dir = ebd_root / "splits"

    train = _load_split(xbd_split_dir, ebd_split_dir, "train")
    hold = _load_split(xbd_split_dir, ebd_split_dir, "hold")
    tier3 = _load_split(xbd_split_dir, ebd_split_dir, "tier3")
    all_rows = train + hold + tier3
    balanced_train = _balanced_by_source_level(train, args.max_per_source_level, args.seed)

    _write_jsonl(output_root / "metadata.jsonl", all_rows)
    _write_jsonl(split_dir / "metadata_train_damage_prompt.jsonl", train)
    _write_jsonl(split_dir / "metadata_train_balanced_source_damage_prompt.jsonl", balanced_train)
    _write_jsonl(split_dir / "metadata_hold_damage_prompt.jsonl", hold)
    if tier3:
        _write_jsonl(split_dir / "metadata_tier3_damage_prompt.jsonl", tier3)

    summary = {
        "output_root": args.output_root,
        "train_full": _summary(train),
        "train_balanced_source_damage": _summary(balanced_train),
        "hold": _summary(hold),
        "tier3": _summary(tier3),
        "all": _summary(all_rows),
        "max_per_source_level": args.max_per_source_level,
        "notes": [
            "Use metadata_train_balanced_source_damage_prompt.jsonl for first Stage2 training.",
            "Full train manifest is kept but EBD dominates it, so it is not the recommended first run.",
        ],
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (split_dir / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
