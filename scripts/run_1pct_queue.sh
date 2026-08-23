#!/usr/bin/env bash
# 1% 行实验队列:等 G3cp 跑完 → 依次 G1(真实) → G1cp(copy-paste)
# 每个 run 前清 torchange valid_indices 缓存(按 split 名缓存,会跨实验污染)
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4

echo "[queue] $(date) 等待 G3cp 结束..."
while pgrep -f "G3cp_917" >/dev/null; do sleep 60; done
echo "[queue] $(date) GPU 空闲,开始 1% 行"

run_one () {
  local EXP="$1" DS="$2" PORT="$3"
  echo "[queue] $(date) >>> $EXP ($DS)"
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy
  rm -rf "output/stage3/stage3_paper_strict_bn/$EXP"
  "$PY" stages/stage3_changeos/train.py \
    --config_path "$CFG" \
    --train_dataset_dir "data_store/stage3/$DS/train" \
    --val_dataset_dir "data_store/stage3/$DS/hold" \
    --model_dir "output/stage3/stage3_paper_strict_bn/$EXP" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 30000 --eval_epoch_interval 20 --eval_inference_mode object \
    --init_source imagenet --master_port "$PORT" \
    --project_root "$ROOT" \
    > "logs/stage3_${EXP}_bn.log" 2>&1
  local best=$(grep -ai "best scores" "logs/stage3_${EXP}_bn.log" | tail -1 | grep -aoE "0\.[0-9]+")
  echo "[queue] $(date) <<< $EXP done, best=${best:-NA}"
}

run_one G1_real_1pct  xview2_G1_real_1pct  29517
run_one G1cp_89       xview2_G1cp_89        29518

echo "[queue] $(date) === 1% 行全部完成 ==="
echo "对照: 10% 档 G3=0.6164 / G3cp=0.6460 (+0.030)"
grep -aH "best scores" logs/stage3_G1_real_1pct_bn.log logs/stage3_G1cp_89_bn.log 2>/dev/null | grep -aoE "stage3_[A-Za-z0-9_]+|0\.[0-9]+" | paste - -
