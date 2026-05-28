#!/usr/bin/env bash
# Train LoRA at rank 4/8/16/32 on damage-only samples, then run eval.
# All ranks share: 4000 steps, lr=1e-4, cosine, batch=2, grad_acc=8, seed=42
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

ACCELERATE="$PROJECT_ROOT/.venv/bin/accelerate"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="data_store/full/stage2/train"
META="$DATA_ROOT/metadata_damage_only.jsonl"
BASE_MODEL="weights/base/stable-diffusion-inpainting"
OUT_ROOT="output/stage2/rank_ablation"
LOG_ROOT="logs/stage2/rank_ablation"
mkdir -p "$LOG_ROOT"

train_rank() {
    local RANK=$1
    local OUT_DIR="$OUT_ROOT/rank${RANK}"
    local LOG="$LOG_ROOT/rank${RANK}.log"

    if [ -d "$OUT_DIR/final" ]; then
        echo "SKIP rank=${RANK}: final/ already exists"
        return
    fi

    echo "=== Training rank=${RANK} at $(date) ==="
    "$ACCELERATE" launch \
        --num_processes 1 --mixed_precision fp16 \
        stages/stage2_inpaint/train_full.py \
        --pretrained_model_name_or_path "$BASE_MODEL" \
        --data_root "$DATA_ROOT" \
        --metadata_path "$META" \
        --output_dir "$OUT_DIR" \
        --train_mode lora \
        --init_mode base \
        --resolution 512 \
        --train_batch_size 2 \
        --gradient_accumulation_steps 8 \
        --max_train_steps 4000 \
        --learning_rate 1e-4 \
        --lr_scheduler cosine \
        --lr_warmup_steps 0 \
        --rank "$RANK" \
        --checkpointing_steps 5000 \
        --save_total_limit 1 \
        --save_final true \
        --mixed_precision fp16 \
        --seed 42 \
        2>&1 | tee "$LOG"

    echo "=== Done rank=${RANK} at $(date) ==="
}

train_rank 4
train_rank 8
train_rank 16
train_rank 32

echo ""
echo "=== All ranks trained. Running evaluation... ==="
"$PYTHON" scripts/eval_stage2_rank_ablation.py \
    --output_json results/stage2/rank_ablation/metrics.json \
    --max_samples 200 \
    2>&1 | tee "$LOG_ROOT/eval.log"

echo "Done. Results: results/stage2/rank_ablation/metrics.json"
