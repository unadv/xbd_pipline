#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
RUN_GROUP="${RUN_GROUP:-stage3_changeos_ablation_v2}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

EXP_ID="${EXP_ID:-1pct_seed42_real_only}"
TRAIN_DATASET_DIR="${TRAIN_DATASET_DIR:-$PROJECT_ROOT/data_store/full/stage3/xview2_packs/$RUN_GROUP/$EXP_ID/train}"
MODEL_DIR="${OUTPUT_DIR:-$(layout_output_exp_dir stage3 "$EXP_ID")}"
ARGS=(
  --config_path "${CONFIG_PATH:-configs/stage3/changeos_cos_r50.py}"
  --train_dataset_dir "$TRAIN_DATASET_DIR"
  --model_dir "$MODEL_DIR"
  --python_bin "$PYTHON_BIN"
  --trainer "${TRAINER:-th_ddp}"
  --mixed_precision "${MIXED_PRECISION:-fp16}"
  --seed "${SEED:-42}"
  --milestones "${MILESTONES:-2000,4000,6000,8000}"
  --master_port "${MASTER_PORT:-29500}"
  --init_source "${INIT_SOURCE:-imagenet}"
  --project_root "$PROJECT_ROOT"
)

if [[ -n "${BATCH_SIZE:-}" ]]; then
  ARGS+=(--batch_size "$BATCH_SIZE")
fi
if [[ -n "${NUM_WORKERS:-}" ]]; then
  ARGS+=(--num_workers "$NUM_WORKERS")
fi
if [[ -n "${VAL_DATASET_DIR:-}" ]]; then
  ARGS+=(--val_dataset_dir "$VAL_DATASET_DIR")
  ARGS+=(--eval_epoch_interval "${EVAL_EPOCH_INTERVAL:-10}")
  ARGS+=(--eval_inference_mode "${EVAL_INFERENCE_MODE:-object}")
fi
if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
  ARGS+=(--init_checkpoint "$INIT_CHECKPOINT")
fi
if [[ "${SKIP_EXISTING:-true}" == "true" ]]; then
  ARGS+=(--skip_existing)
fi

"$PYTHON_BIN" stages/stage3_changeos/train.py "${ARGS[@]}"
