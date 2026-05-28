#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

"$PYTHON_BIN" stages/stage3_change_det/train.py \
  --config "${CONFIG:-configs/stage3/common.yaml}" \
  --train_manifest "${TRAIN_MANIFEST:-data_store/full/stage3/manifests/1pct/seed_42/train_real.jsonl}" \
  --val_manifest "${VAL_MANIFEST:-data_store/full/stage3/manifests/1pct/seed_42/val_real.jsonl}" \
  --output_dir "${OUTPUT_DIR:-output/stage3/stage3_change_det_legacy/1pct_seed42_real_only}" \
  --project_root "$PROJECT_ROOT" \
  --seed "${SEED:-42}"
