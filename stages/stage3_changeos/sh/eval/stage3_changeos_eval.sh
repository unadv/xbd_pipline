#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
RUN_GROUP="${RUN_GROUP:-stage3_changeos_ablation_v2}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

EXP_ID="${EXP_ID:-1pct_seed42_real_only}"
DATASET_DIR="${DATASET_DIR:-$PROJECT_ROOT/data_store/full/stage3/xview2_packs/$RUN_GROUP/$EXP_ID/test}"
RESULT_DIR="${OUTPUT_DIR:-$(layout_results_exp_dir stage3 "$EXP_ID")}"

mkdir -p "$RESULT_DIR"

if [[ -n "${CHECKPOINT:-}" ]]; then
  "$PYTHON_BIN" stages/stage3_changeos/eval.py \
    --dataset_dir "$DATASET_DIR" \
    --checkpoint "$CHECKPOINT" \
    --output_json "$RESULT_DIR/metrics.json" \
    --threshold "${THRESHOLD:-0.5}" \
    --experiment_id "$EXP_ID" \
    --fewshot_level "${FEWSHOT_LEVEL:-}" \
    --seed "${SEED:-}" \
    --setting "${SETTING:-}" \
    --synth_ratio "${SYNTH_RATIO:-}" \
    --split "${SPLIT:-test}"
else
  "$PYTHON_BIN" stages/stage3_changeos/eval.py \
    --dataset_dir "$DATASET_DIR" \
    --model_dir "${MODEL_DIR:-$(layout_output_exp_dir stage3 "$EXP_ID")}" \
    --candidate_steps "${CANDIDATE_STEPS:-2000,4000,6000,8000}" \
    --output_json "$RESULT_DIR/checkpoint_selection.json" \
    --threshold "${THRESHOLD:-0.5}" \
    --split "${SPLIT:-val}"
fi
