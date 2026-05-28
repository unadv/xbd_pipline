#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

EXP_ID="${EXP_ID:-stage2-inpaint-panels}"
TEST_ROOT="${TEST_ROOT:-$(layout_data_stage_dir stage2)/test}"
IMAGE_LIST="${IMAGE_LIST:-$TEST_ROOT/image_list.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-$(layout_results_exp_dir stage2 "$EXP_ID")}"
LORA_PATH="${LORA_PATH:-}"
FULL_UNET_PATH="${FULL_UNET_PATH:-}"

ARGS=(
  --base_model "${BASE_MODEL:-weights/base/stable-diffusion-inpainting}"
  --test_root "$TEST_ROOT"
  --image_list "$IMAGE_LIST"
  --output_dir "$OUTPUT_DIR"
  --prompt "${PROMPT:-high-resolution satellite image of urban buildings, rooftop structures, top-down nadir view, realistic texture}"
  --panel_only "${PANEL_ONLY:-true}"
  --seed "${SEED:-42}"
)

if [[ -n "$LORA_PATH" ]]; then
  ARGS+=(--stage2_lora_path "$LORA_PATH")
fi

if [[ -n "$FULL_UNET_PATH" ]]; then
  ARGS+=(--stage2_full_unet_path "$FULL_UNET_PATH")
fi

"$PYTHON_BIN" stages/stage2_inpaint/infer.py "${ARGS[@]}"
