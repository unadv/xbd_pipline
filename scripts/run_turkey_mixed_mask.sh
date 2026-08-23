#!/usr/bin/env bash
# B 下游受控对比: 只换生成器(NeDS / FLUX融合 / FLUX-mask直注), 其余同协议。
# 前置: synth_flux_mask 已由 flux2_mask_gen.py batch 生成(120张, 复用synth_neds同批mask)。
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=weights/changeos/changeos_r50_official_statedict.pth
FS=data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test

# ---- 建 _mix_flux_mask = source_real + synth_flux_mask (1:1) ----
MIX=$FS/_mix_flux_mask
if [ ! -d "$MIX/images" ] || [ $(ls $MIX/images/*_post_disaster.png 2>/dev/null|wc -l) -lt 200 ]; then
  echo "[build] _mix_flux_mask = source_real + synth_flux_mask"
  rm -rf "$MIX"; mkdir -p "$MIX/images" "$MIX/targets"
  cp $FS/source_real/images/* "$MIX/images/"; cp $FS/source_real/targets/* "$MIX/targets/"
  cp $FS/synth_flux_mask/images/* "$MIX/images/"; cp $FS/synth_flux_mask/targets/* "$MIX/targets/"
fi
echo "[build] _mix_flux_mask: img=$(ls $MIX/images/*_post_disaster.png 2>/dev/null|wc -l) (应=240)"

run() {
  local traindir=$1 name=$2
  rm -rf "output/stage3/mix/$name"; rm -f xView2_*_valid_indices_*.npy
  echo "[$(date +%H:%M:%S)] >>> $name (train=$traindir)"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$FS/$traindir" --val_dataset_dir "$TEST" \
    --model_dir "output/stage3/mix/$name" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 4000 --eval_epoch_interval 10 --eval_inference_mode object \
    --init_checkpoint "$INIT" --master_port 29574 --project_root "$(pwd)" \
    > logs/mix_${name}.log 2>&1
  local best=$(grep -ai 'best scores' logs/mix_${name}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)
  echo "[$(date +%H:%M:%S)] <<< $name best_overall=$best"
}

# 三方受控(同session同seed): NeDS / FLUX融合 / FLUX-mask
run _mix_neds      mixneds
run _mix_flux      mixflux
run _mix_flux_mask mixflux_mask

echo "===== B 受控对比(Turkey混训, 只换生成器)====="
for n in mixneds mixflux mixflux_mask; do
  best=$(grep -ai 'best scores' logs/mix_${n}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)
  brk=$(grep -aA1 "Overall F1, Localization F1, Damage F1" logs/mix_${n}.log|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  dam=$(grep -aA1 "dam f1 per class" logs/mix_${n}.log|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  echo "$n: best_overall=$best | 末评(O,Loc,Dam)=$brk | dam逐类(nodmg,minor,major,destroyed)=$dam"
done
echo "TURKEY-MIX-MASK-DONE"
