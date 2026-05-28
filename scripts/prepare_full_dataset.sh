#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
SOURCE_ROOT="${SOURCE_ROOT:-../data_store}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data_store/full}"
LINK_MODE="${LINK_MODE:-hardlink}"
DEFAULT_PROMPT="${DEFAULT_PROMPT:-high-resolution satellite image of urban buildings, rooftop structures, top-down nadir view, realistic texture}"

"$PYTHON_BIN" scripts/build_full_dataset.py \
  --source_root "$SOURCE_ROOT" \
  --output_root "$OUTPUT_ROOT" \
  --link_mode "$LINK_MODE" \
  --default_prompt "$DEFAULT_PROMPT" \
  --rebuild
