#!/usr/bin/env bash
# Train full UNet on damage-only samples with damage-specific prompts.
# Compare against: full_unet (all samples, generic prompt) from full_4000/.
# Settings: 4000 steps, lr=1e-4, cosine, batch=2, grad_acc=8, seed=42
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

ACCELERATE="$PROJECT_ROOT/.venv/bin/accelerate"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="data_store/full/stage2/train"
META="$DATA_ROOT/metadata_damage_only.jsonl"
BASE_MODEL="weights/base/stable-diffusion-inpainting"
OUT_DIR="output/stage2/fullunet_damage_only/final_4000"
LOG_DIR="logs/stage2/fullunet_damage_only"

mkdir -p "$LOG_DIR"

if [ -d "$OUT_DIR/final" ]; then
    echo "SKIP: final/ already exists at $OUT_DIR"
    exit 0
fi

echo "=== Training full_unet on damage-only samples at $(date) ==="
"$ACCELERATE" launch \
    --num_processes 1 --mixed_precision fp16 \
    stages/stage2_inpaint/train_full.py \
    --pretrained_model_name_or_path "$BASE_MODEL" \
    --data_root "$DATA_ROOT" \
    --metadata_path "$META" \
    --output_dir "$OUT_DIR" \
    --train_mode full \
    --init_mode base \
    --resolution 512 \
    --train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --max_train_steps 4000 \
    --learning_rate 1e-4 \
    --lr_scheduler cosine \
    --lr_warmup_steps 0 \
    --checkpointing_steps 5000 \
    --save_total_limit 1 \
    --save_final true \
    --mixed_precision fp16 \
    --seed 42 \
    2>&1 | tee "$LOG_DIR/train.log"

echo "=== Done training at $(date) ==="
echo ""
echo "=== Running evaluation ==="
"$PYTHON" scripts/eval_stage2_rank_ablation.py \
    --output_json results/stage2/fullunet_damage_only/metrics.json \
    --max_samples 200 \
    2>&1 | tee "$LOG_DIR/eval.log"

echo "Done. Results: results/stage2/fullunet_damage_only/metrics.json"
