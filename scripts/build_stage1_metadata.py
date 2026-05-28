import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Build stage1 metadata.jsonl (file_name,text)")
    p.add_argument("--data_root", type=str, default="data_store/full/stage1/train")
    p.add_argument("--images_subdir", type=str, default="images")
    p.add_argument("--output", type=str, default="data_store/full/stage1/train/metadata.jsonl")
    p.add_argument("--default_prompt", type=str, required=True)
    p.add_argument("--prompt_jsonl", type=str, default=None)
    p.add_argument("--extensions", type=str, default=".png,.jpg,.jpeg,.tif,.tiff")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.data_root)
    image_dir = root / args.images_subdir
    if not image_dir.exists():
        raise FileNotFoundError(f"images directory not found: {image_dir}")
    exts = [x.strip().lower() for x in args.extensions.split(",") if x.strip()]
    prompt_map = {}
    if args.prompt_jsonl:
        for row in read_jsonl(args.prompt_jsonl):
            if "file_name" in row and "text" in row:
                prompt_map[row["file_name"]] = row["text"]
            if "file_name" in row and "prompt" in row:
                prompt_map[row["file_name"]] = row["prompt"]

    rows = []
    for img in sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]):
        rel = f"{args.images_subdir}/{img.name}"
        text = prompt_map.get(rel, prompt_map.get(img.name, args.default_prompt))
        rows.append({"file_name": rel, "text": text})
    n = write_jsonl(args.output, rows)
    print(f"stage1 metadata written: {args.output} ({n} samples)")


if __name__ == "__main__":
    main()
