#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

EXP_ID="${EXP_ID:-stage1-t2i-lora}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-$(layout_data_stage_dir stage1)/train}"
OUTPUT_DIR="${OUTPUT_DIR:-$(layout_output_exp_dir stage1 "$EXP_ID")}"

"$PYTHON_BIN" stages/stage1_t2i/train_lora.py \
  --pretrained_model_name_or_path "${BASE_MODEL:-weights/base/stable-diffusion-v1-5}" \
  --train_data_dir "$TRAIN_DATA_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --resolution "${RESOLUTION:-512}" \
  --train_batch_size "${TRAIN_BATCH_SIZE:-2}" \
  --gradient_accumulation_steps "${GRAD_ACC:-8}" \
  --max_train_steps "${MAX_TRAIN_STEPS:-10000}" \
  --num_train_epochs "${NUM_EPOCHS:-4}" \
  --learning_rate "${LR:-1e-4}" \
  --lr_scheduler "${LR_SCHED:-cosine}" \
  --lr_warmup_steps "${LR_WARMUP:-0}" \
  --checkpointing_steps "${CKPT_STEPS:-1000}" \
  --checkpoints_total_limit "${CKPT_LIMIT:-3}" \
  --mixed_precision "${MIXED_PRECISION:-fp16}" \
  --rank "${RANK:-8}" \
  --seed "${SEED:-42}"

"$PYTHON_BIN" scripts/normalize_stage_outputs.py \
  --mode stage1_lora \
  --output_dir "$OUTPUT_DIR"
