#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="lora_stage1_mix_rank64_balanced2500_24000steps"
CONFIG="configs/stage2/pretrain/lora_stage1_mix_rank64_balanced2500_24000steps.yaml"
OUTPUT_DIR="output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank64_24000steps"
CURVE_DIR="results/training_curves/${RUN_NAME}"
EVAL_DIR="results/evaluation/${RUN_NAME}_final_val300"
ASSET_DIR="docs/assets/stage1_lora_rank64"
VISUAL_DIR="${ASSET_DIR}/visuals"
REPORT_PATH="docs/experiments/${RUN_NAME}.md"
LOGS_DIR="logs/overnight"
MAIN_LOG="${LOGS_DIR}/${RUN_NAME}_pipeline.log"
TRAIN_LOG="${LOGS_DIR}/${RUN_NAME}_train.log"
PLOT_LOG="${LOGS_DIR}/${RUN_NAME}_plot.log"
EVAL_LOG="${LOGS_DIR}/${RUN_NAME}_checkpoint_eval.log"
WATCH_LOG="${LOGS_DIR}/${RUN_NAME}_watch_val300.log"
REPORT_LOG="${LOGS_DIR}/${RUN_NAME}_report.log"

mkdir -p "$LOGS_DIR" "$CURVE_DIR" "$ASSET_DIR" "$VISUAL_DIR"

run_logged() {
  local phase="$1"
  local logfile="$2"
  shift 2
  echo "[$(date -Is)] START ${phase}" | tee -a "$MAIN_LOG" "$logfile"
  "$@" 2>&1 | tee -a "$logfile"
  local status=${PIPESTATUS[0]}
  if [[ "$status" -ne 0 ]]; then
    echo "[$(date -Is)] FAILED ${phase} exit=${status}" | tee -a "$MAIN_LOG" "$logfile"
    exit "$status"
  fi
  echo "[$(date -Is)] DONE ${phase}" | tee -a "$MAIN_LOG" "$logfile"
}

if [[ -f "${OUTPUT_DIR}/final/pytorch_lora_weights.safetensors" ]]; then
  echo "Final LoRA already exists at ${OUTPUT_DIR}/final/pytorch_lora_weights.safetensors. Move it before rerunning." >&2
  exit 1
fi

echo "[$(date -Is)] START watcher val300" | tee -a "$MAIN_LOG"
"$PYTHON_BIN" scripts/watch_lora_checkpoint_eval.py \
  --run_name "$RUN_NAME" \
  --run_root "$OUTPUT_DIR" \
  --max_samples 300 \
  --poll_seconds 120 \
  --stop_step 24000 \
  --include_final \
  --compute_lpips \
  --compute_fid_kid \
  --compute_cmmd > "$WATCH_LOG" 2>&1 &
WATCH_PID=$!
echo "[$(date -Is)] WATCHER PID=${WATCH_PID}" | tee -a "$MAIN_LOG"

run_logged "train rank64" "$TRAIN_LOG" \
  "$PYTHON_BIN" scripts/run_stage2_train_from_config.py --config "$CONFIG"

echo "[$(date -Is)] WAIT watcher val300" | tee -a "$MAIN_LOG"
wait "$WATCH_PID"
echo "[$(date -Is)] DONE watcher val300" | tee -a "$MAIN_LOG"

run_logged "plot loss" "$PLOT_LOG" \
  "$PYTHON_BIN" scripts/plot_tensorboard_scalars.py --log_dir "${OUTPUT_DIR}/logs" --tag loss --output_dir "$CURVE_DIR" --name loss --smooth 50

run_logged "plot lr" "$PLOT_LOG" \
  "$PYTHON_BIN" scripts/plot_tensorboard_scalars.py --log_dir "${OUTPUT_DIR}/logs" --tag lr --output_dir "$CURVE_DIR" --name lr --smooth 1

run_logged "checkpoint sweep val300" "$EVAL_LOG" \
  "$PYTHON_BIN" scripts/run_lora_checkpoint_sweep.py \
    --run_name "$RUN_NAME" \
    --run_root "$OUTPUT_DIR" \
    --plot_dir "$ASSET_DIR" \
    --include_final

run_logged "make readable visual sheets" "$REPORT_LOG" \
  "$PYTHON_BIN" scripts/make_stage1_lora_dataset_contact_sheets.py \
    --eval_index "${EVAL_DIR}/eval_index.jsonl" \
    --output_dir "$VISUAL_DIR" \
    --samples_per_dataset 8 \
    --cell_width 260

run_logged "write markdown report" "$REPORT_LOG" \
  "$PYTHON_BIN" scripts/write_stage1_lora_rerun_report.py \
    --run_name "$RUN_NAME" \
    --config "$CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --curve_dir "$CURVE_DIR" \
    --eval_dir "$EVAL_DIR" \
    --convergence_dir "$ASSET_DIR" \
    --visual_dir "$VISUAL_DIR" \
    --report_path "$REPORT_PATH"

echo "[$(date -Is)] ALL DONE ${RUN_NAME}" | tee -a "$MAIN_LOG"
