#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=weights/changeos/changeos_r50_official_statedict.pth
FS=data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test
run_conv() {
  local synth=$1 name=$2
  local id=turkey_conv_${name}
  rm -rf "output/stage3/conv/$id"; rm -f xView2_*_valid_indices_*.npy
  echo "[$(date +%H:%M:%S)] >>> 收敛 $name (train=$synth, 4000步, 频评)"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$FS/$synth" --val_dataset_dir "$TEST" \
    --model_dir "output/stage3/conv/$id" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 4000 --eval_epoch_interval 10 --eval_inference_mode object \
    --init_checkpoint "$INIT" --master_port 29572 --project_root "$(pwd)" \
    > logs/conv_${name}.log 2>&1
  echo "[$(date +%H:%M:%S)] <<< $name best=$(grep -ai 'best scores' logs/conv_${name}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
}
run_conv synth_neds neds
run_conv synth_flux flux
echo "===== best 刷新轨迹(判断收敛)====="
for n in neds flux; do
  echo "--- $n ---"
  grep -aE "best scores" logs/conv_${n}.log | grep -aoE "0\.[0-9]{4,}, at step: [0-9]+" | awk '!seen[$0]++'
done
echo "TURKEY-CONV-DONE"
