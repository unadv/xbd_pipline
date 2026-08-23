#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/DiffSynth-Studio
ENV=/media/csudxy504/zl/conda_envs/zimage
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
TGT=$(cat /tmp/flux2_tgt.txt)
OUT=$ROOT/models/train/flux2_tier3_cont
INIT=$ROOT/models/train/flux2_tier3/step-16390.safetensors
EPOCHS=${1:-3}
rm -rf "$OUT"
{
echo "=== [$(date +%H:%M:%S)] 续训: 从 step-16390 加载, +${EPOCHS}轮, 每2000步存 ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $ENV/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  examples/flux2/model_training/train.py \
  --dataset_base_path $ROOT/data_store/flux2_tier3 \
  --dataset_metadata_path $ROOT/data_store/flux2_tier3/metadata_tier3.csv \
  --data_file_keys "image,edit_image" --extra_inputs "edit_image" \
  --max_pixels 262144 --dataset_repeat 1 \
  --model_id_with_origin_paths "black-forest-labs/FLUX.2-klein-4B:text_encoder/*.safetensors,black-forest-labs/FLUX.2-klein-base-4B:transformer/*.safetensors,black-forest-labs/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors" \
  --tokenizer_path "black-forest-labs/FLUX.2-klein-4B:tokenizer/" \
  --learning_rate 1e-4 --num_epochs $EPOCHS --remove_prefix_in_ckpt "pipe.dit." \
  --output_path $OUT --lora_base_model "dit" --lora_target_modules "$TGT" --lora_rank 32 \
  --lora_checkpoint "$INIT" \
  --fp8_models "dit" --use_gradient_checkpointing --enable_tensorboard_log \
  --save_steps 2000 --find_unused_parameters --dataset_num_workers 4 2>&1
echo "=== [$(date +%H:%M:%S)] FLUX2-CONT-DONE ==="
} > $ROOT/logs/flux2_tier3_cont.log 2>&1
