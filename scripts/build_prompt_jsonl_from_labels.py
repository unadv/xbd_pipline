import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import write_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Build prompt JSONL from label file")
    p.add_argument("--labels_path", type=str, required=True)
    p.add_argument("--format", type=str, default="auto", choices=["auto", "jsonl", "csv"])
    p.add_argument("--file_key", type=str, default="file_name")
    p.add_argument("--label_key", type=str, default="label")
    p.add_argument(
        "--template",
        type=str,
        default=(
            "high-resolution satellite image of {label} buildings, "
            "rooftop structures, top-down nadir view, realistic texture"
        ),
    )
    p.add_argument("--out_key", type=str, default="text", choices=["text", "prompt"])
    p.add_argument("--map_json", type=str, default=None, help="Optional JSON mapping {label: prompt}")
    p.add_argument("--images_subdir", type=str, default=None, help="Optional prefix for file_name")
    p.add_argument("--drop_missing", action="store_true", help="Drop rows with missing file/label")
    p.add_argument("--output", type=str, required=True)
    return p.parse_args()


def _load_label_map(path: str):
    if not path:
        return {}
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("map_json must be a JSON object: {label: prompt}")
    return {str(k): str(v) for k, v in data.items()}


def _infer_format(path: Path, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    if path.suffix.lower() in {".jsonl"}:
        return "jsonl"
    if path.suffix.lower() in {".csv"}:
        return "csv"
    raise ValueError(f"could not infer format from suffix: {path.suffix}")


def _read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _read_csv(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _normalize_file_name(name: str, images_subdir: Optional[str]) -> str:
    name = str(name).strip()
    if not name:
        return ""
    if images_subdir and "/" not in name and "\\" not in name:
        return f"{images_subdir.rstrip('/')}/{name}"
    return name


def _build_prompt(label: str, template: str, mapping: dict) -> str:
    label = str(label).strip()
    if label in mapping:
        return mapping[label]
    if "{label}" in template:
        return template.format(label=label if label else "unknown")
    return template


def main():
    args = parse_args()
    labels_path = Path(args.labels_path).resolve()
    fmt = _infer_format(labels_path, args.format)
    rows = _read_jsonl(labels_path) if fmt == "jsonl" else _read_csv(labels_path)
    if not rows:
        raise SystemExit(f"no rows found in {labels_path}")

    mapping = _load_label_map(args.map_json)
    out_rows = []
    skipped = 0

    for row in rows:
        file_name = row.get(args.file_key, "")
        label = row.get(args.label_key, "")
        file_name = _normalize_file_name(file_name, args.images_subdir)
        label = str(label).strip()
        if not file_name or not label:
            if args.drop_missing:
                skipped += 1
                continue
        prompt = _build_prompt(label, args.template, mapping)
        out_rows.append({"file_name": file_name, args.out_key: prompt})

    n = write_jsonl(args.output, out_rows)
    print(f"prompt jsonl written: {args.output} ({n} rows, skipped={skipped})")


if __name__ == "__main__":
    main()
