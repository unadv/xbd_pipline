#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=weights/changeos/changeos_r50_official_statedict.pth
FS=data_store/stage3/fewshot/PAKISTAN-FLOODING
TEST=$FS/test
run() {
  local traindir=$1 name=$2
  rm -rf "output/stage3/mix_pk/$name"; rm -f xView2_*_valid_indices_*.npy
  echo "[$(date +%H:%M:%S)] >>> $name (train=$traindir)"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$FS/$traindir" --val_dataset_dir "$TEST" \
    --model_dir "output/stage3/mix_pk/$name" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 4000 --eval_epoch_interval 10 --eval_inference_mode object \
    --init_checkpoint "$INIT" --master_port 29574 --project_root "$(pwd)" \
    > logs/mixpk_${name}.log 2>&1
  local best=$(grep -ai 'best scores' logs/mixpk_${name}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)
  echo "[$(date +%H:%M:%S)] <<< $name best_overall=$best"
}
run source_real srconly
run _mix_neds mixneds
run _mix_flux mixflux
echo "===== 混合版对比(overall / loc / dam)====="
for n in srconly mixneds mixflux; do
  best=$(grep -ai 'best scores' logs/mixpk_${n}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)
  brk=$(grep -aA1 "Overall F1, Localization F1, Damage F1" logs/mixpk_${n}.log|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  dam=$(grep -aA1 "dam f1 per class" logs/mixpk_${n}.log|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  echo "$n: best_overall=$best | 末评(O,Loc,Dam)=$brk | dam逐类=$dam"
done
echo "PAKISTAN-MIX-DONE"
