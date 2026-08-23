#!/usr/bin/env bash
# Launch a single ChangeOS experiment group with safe defaults.
# Usage:
#   bash scripts/launch_changeos_exp.sh <EXP_ID> <DATASET_NAME> <MASTER_PORT>
# Example:
#   bash scripts/launch_changeos_exp.sh E2_synth_only xview2_E2_synth_only 29503
#
# CRITICAL: torchange xView2 caches valid_indices in cwd by split_name.
# All splits are named "train" → cross-experiment contamination!
# This script ALWAYS clears the cache before launch.

set -euo pipefail

EXP_ID="${1:-}"
DATASET_NAME="${2:-}"
MASTER_PORT="${3:-29502}"
MILESTONES_ARG="${4:-10000,20000,40000,60000}"
EVAL_INTERVAL="${5:-20}"

if [[ -z "$EXP_ID" || -z "$DATASET_NAME" ]]; then
  echo "Usage: $0 <EXP_ID> <DATASET_NAME> [MASTER_PORT]" >&2
  exit 1
fi

PROJECT_ROOT=/media/csudxy504/zl/xbd_pipeline_v4
cd "$PROJECT_ROOT"

# === CRITICAL: clear torchange cache to avoid cross-experiment contamination ===
rm -f "$PROJECT_ROOT"/xView2_*_valid_indices_*.npy
echo "[$EXP_ID] cleared torchange cache"

LOG="$PROJECT_ROOT/logs/stage3_${EXP_ID}.log"
mkdir -p "$(dirname "$LOG")"

PROJECT_ROOT="$PROJECT_ROOT" \
PYTHON_BIN=/media/csudxy504/zl/conda_envs/inpainting/bin/python3 \
RUN_GROUP=stage3_paper_strict \
EXP_ID="$EXP_ID" \
TRAIN_DATASET_DIR="$PROJECT_ROOT/data_store/stage3/${DATASET_NAME}/train" \
VAL_DATASET_DIR="$PROJECT_ROOT/data_store/stage3/${DATASET_NAME}/hold" \
CONFIG_PATH=configs/stage3/changeos_paper_strict_r50_1024.py \
INIT_SOURCE=imagenet \
TRAINER=th_ddp \
MILESTONES="$MILESTONES_ARG" \
EVAL_EPOCH_INTERVAL="$EVAL_INTERVAL" \
MASTER_PORT="$MASTER_PORT" \
nohup bash "$PROJECT_ROOT/stages/stage3_changeos/sh/train/stage3_changeos_train.sh" \
  > "$LOG" 2>&1 &

LAUNCHED_PID=$!
echo "[$EXP_ID] launched PID=$LAUNCHED_PID  log=$LOG"
