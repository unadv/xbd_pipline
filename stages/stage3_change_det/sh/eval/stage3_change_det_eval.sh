#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

"$PYTHON_BIN" stages/stage3_change_det/eval.py \
  --manifest_path "${MANIFEST_PATH:-data_store/full/stage3/manifests/1pct/seed_42/test_real.jsonl}" \
  --checkpoint "${CHECKPOINT:-output/stage3/stage3_change_det_legacy/1pct_seed42_real_only/final/model.pt}" \
  --output_dir "${OUTPUT_DIR:-results/stage3/stage3_change_det_legacy/1pct_seed42_real_only}" \
  --project_root "$PROJECT_ROOT" \
  --threshold "${THRESHOLD:-0.5}" \
  --experiment_id "${EXPERIMENT_ID:-1pct_seed42_real_only}" \
  --fewshot_level "${FEWSHOT_LEVEL:-1pct}" \
  --seed "${SEED:-42}" \
  --setting "${SETTING:-real_only}" \
  --synth_ratio "${SYNTH_RATIO:-0.0}"
