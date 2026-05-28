import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Split xBD Stage2 metadata by xbd_split field.")
    p.add_argument("--metadata", required=True)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    metadata = Path(args.metadata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = {"train": [], "hold": [], "tier3": []}
    with metadata.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            split = row.get("xbd_split")
            if split in groups:
                groups[split].append(row)

    summary = {}
    for split, rows in groups.items():
        out = output_dir / f"metadata_{split}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[split] = {
            "count": len(rows),
            "by_damage_level": dict(Counter(row.get("damage_level", "unknown") for row in rows)),
            "path": str(out),
        }

    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
