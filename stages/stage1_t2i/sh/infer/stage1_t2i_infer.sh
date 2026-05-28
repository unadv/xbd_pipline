#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

EXP_ID="${EXP_ID:-stage1-infer}"
LORA_PATH="${LORA_PATH:-$(layout_output_exp_dir stage1 stage1-t2i-lora)/final}"
OUTPUT_DIR="${OUTPUT_DIR:-$(layout_results_exp_dir stage1 "$EXP_ID")}"

"$PYTHON_BIN" stages/stage1_t2i/infer.py \
  --base_model "${BASE_MODEL:-weights/base/stable-diffusion-v1-5}" \
  --lora_path "$LORA_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --prompt "${PROMPT:-high-resolution satellite image of urban buildings, rooftop structures, top-down nadir view, realistic texture}" \
  --num_images "${NUM_IMAGES:-8}" \
  --seed "${SEED:-42}"
