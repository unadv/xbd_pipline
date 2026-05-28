#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"
ACCELERATE_BIN="${ACCELERATE_BIN:-$PROJECT_ROOT/.venv/bin/accelerate}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

EXP_ID="${EXP_ID:-stage2-inpaint-stage1-full-to-lora}"
DATA_ROOT="${DATA_ROOT:-$(layout_data_stage_dir stage2)/train}"
METADATA_PATH="${METADATA_PATH:-$DATA_ROOT/metadata.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$(layout_output_exp_dir stage2 "$EXP_ID")}"
STAGE1_WEIGHTS_PATH="${STAGE1_WEIGHTS_PATH:-$(layout_output_exp_dir stage1 stage1-t2i-full)/final}"

"$ACCELERATE_BIN" launch \
  --num_processes "${NUM_PROCESSES:-1}" \
  --num_machines "${NUM_MACHINES:-1}" \
  --mixed_precision "${MIXED_PRECISION:-fp16}" \
  stages/stage2_inpaint/train_lora.py \
  --pretrained_model_name_or_path "${BASE_MODEL:-weights/base/stable-diffusion-inpainting}" \
  --data_root "$DATA_ROOT" \
  --metadata_path "$METADATA_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --train_mode lora \
  --init_mode stage1_full \
  --stage1_weights_path "$STAGE1_WEIGHTS_PATH" \
  --strict_load false \
  --resolution "${RESOLUTION:-512}" \
  --train_batch_size "${TRAIN_BATCH_SIZE:-2}" \
  --gradient_accumulation_steps "${GRAD_ACC:-8}" \
  --max_train_steps "${MAX_TRAIN_STEPS:-10000}" \
  --num_train_epochs "${NUM_EPOCHS:-4}" \
  --learning_rate "${LR:-1e-4}" \
  --lr_scheduler "${LR_SCHED:-cosine}" \
  --lr_warmup_steps "${LR_WARMUP:-0}" \
  --checkpointing_steps "${CKPT_STEPS:-1000}" \
  --save_total_limit "${CKPT_LIMIT:-3}" \
  --mixed_precision "${MIXED_PRECISION:-fp16}" \
  --rank "${RANK:-8}" \
  --seed "${SEED:-42}"
