import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import write_jsonl


PROMPTS = {
    "minor": "high-resolution satellite image of buildings after disaster, minor roof damage, light debris, top-down nadir view",
    "major": "high-resolution satellite image of buildings after disaster, major roof damage, partial roof collapse, heavy debris, top-down nadir view",
    "destroyed": "high-resolution satellite image of buildings after disaster, destroyed buildings, collapsed structures, severe debris, top-down nadir view",
}


def read_jsonl_sig(path: Path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Add damage-level prompts to xBD Stage2 split metadata.")
    parser.add_argument("--split_dir", default="data_store/stage2/processed/xbd_by_damage_all_levels/splits")
    parser.add_argument("--suffix", default="_damage_prompt")
    return parser.parse_args()


def main():
    args = parse_args()
    split_dir = Path(args.split_dir)
    summary = {}
    for path in sorted(split_dir.glob("metadata_*.jsonl")):
        if path.stem.endswith(args.suffix):
            continue
        rows = read_jsonl_sig(path)
        out_rows = []
        counts = {}
        for row in rows:
            item = dict(row)
            level = str(item.get("damage_level") or item.get("damage_label") or "unknown")
            item["damage_label"] = level
            item["prompt"] = PROMPTS.get(level, "high-resolution satellite image of buildings after disaster, damaged buildings, debris, top-down nadir view")
            counts[level] = counts.get(level, 0) + 1
            out_rows.append(item)
        out_path = path.with_name(f"{path.stem}{args.suffix}.jsonl")
        write_jsonl(str(out_path), out_rows)
        summary[out_path.name] = {"rows": len(out_rows), "by_damage_level": counts}
    summary_path = split_dir / f"damage_prompt_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
