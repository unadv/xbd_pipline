#!/usr/bin/env bash
# 混合实验队列:G1cp2x(89真+178cp) → G1mix(89真+89cp+89neds),依次跑
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4

# 等任何在跑的训练结束
while pgrep -f ever_train_entry >/dev/null; do sleep 60; done

run_one () {
  local EXP="$1" DS="$2" PORT="$3"
  echo "[hybrid] $(date) >>> $EXP"
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy
  rm -rf "output/stage3/stage3_paper_strict_bn/$EXP"
  "$PY" stages/stage3_changeos/train.py \
    --config_path "$CFG" \
    --train_dataset_dir "data_store/stage3/$DS/train" \
    --val_dataset_dir "data_store/stage3/$DS/hold" \
    --model_dir "output/stage3/stage3_paper_strict_bn/$EXP" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 30000 --eval_epoch_interval 20 --eval_inference_mode object \
    --init_source imagenet --master_port "$PORT" --project_root "$ROOT" \
    > "logs/stage3_${EXP}_bn.log" 2>&1
  local best=$(grep -ai "best scores" "logs/stage3_${EXP}_bn.log" | tail -1 | grep -aoE "0\.[0-9]+")
  echo "[hybrid] $(date) <<< $EXP best=${best:-NA}"
}

run_one G1cp2x_267 xview2_G1cp2x 29521
run_one G1mix_267  xview2_G1mix  29522

echo "[hybrid] === 完成 ==="
echo "对照: G1=0.2713 G1neds=0.3261 G1cp(178)=0.4095"
