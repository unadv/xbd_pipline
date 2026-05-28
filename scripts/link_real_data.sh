#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <source_data_store_path>"
  exit 1
fi

SRC="$1"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

mkdir -p data_store/stage1/train data_store/stage1/val data_store/stage2/train data_store/stage2/val data_store/stage2/test

rm -rf data_store/stage1/train/images data_store/stage1/train/masks data_store/stage2/train/images data_store/stage2/train/masks data_store/stage2/test/images data_store/stage2/test/masks

mkdir -p data_store/stage1/train/images
for f in "$SRC/train/images"/*; do
  ln -f "$f" "data_store/stage1/train/images/$(basename "$f")"
done

ln -s "$SRC/train/images" data_store/stage2/train/images
ln -s "$SRC/train/masks" data_store/stage2/train/masks
ln -s "$SRC/test/images" data_store/stage2/test/images
ln -s "$SRC/test/masks" data_store/stage2/test/masks

if [[ -f "$SRC/test/image_list.txt" ]]; then
  ln -sfn "$SRC/test/image_list.txt" data_store/stage2/test/image_list.txt
fi

echo "linked data store from: $SRC"
