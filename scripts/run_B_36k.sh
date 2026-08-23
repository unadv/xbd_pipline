#!/usr/bin/env bash
# B on 续训 ckpt_36000: 生成Turkey合成 -> 建mix -> 训练 -> 四方逐类对表(NeDS/融合/mask-20k/mask-36k)。
# 预注册: 36k>0.296=续训红利迁移到OOD灾种; 36k≈/<0.296=挤占在下游复现, 架构改动优先级上调。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage/bin/python
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CK=$ROOT/models/train/flux2_tier3_mask_cont/ckpt_36000.pt
FS=$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY
SRC=$FS/synth_neds; SYN=$FS/synth_flux_mask_36k; MIX=$FS/_mix_flux_mask_36k
TEST=$FS/test
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth

# ---- 0) 等 GPU 空闲(>17GB) ----
echo "[B36k] 等 GPU 空闲(>17GB free)..."
for i in $(seq 1 720); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  [ "${free:-0}" -gt 17000 ] && { echo "[B36k] GPU 空闲 ${free}MiB $(date +%H:%M)"; break; }
  sleep 60
done

# ---- 1) 生成 Turkey 合成(ckpt_36000, 复用synth_neds同批mask保公平)----
echo "[B36k] 生成 synth_flux_mask_36k $(date +%H:%M)"
cd /media/csudxy504/zl/DiffSynth-Studio
$ZENV $ROOT/scripts/flux2_mask_gen.py "$CK" batch "$SRC" "$SYN" 120 "aerial satellite image of Turkey after an earthquake" 2>&1 | grep -avE "Loading checkpoint|Fetching"
[ $(ls $SYN/images/*_post_disaster.png 2>/dev/null | wc -l) -ge 100 ] || { echo "[B36k] 生成不足, 终止"; exit 1; }

# ---- 2) 建 _mix_flux_mask_36k = source_real + synth_flux_mask_36k ----
rm -rf "$MIX"; mkdir -p "$MIX/images" "$MIX/targets"
cp $FS/source_real/images/* "$MIX/images/"; cp $FS/source_real/targets/* "$MIX/targets/"
cp $SYN/images/* "$MIX/images/"; cp $SYN/targets/* "$MIX/targets/"
echo "[B36k] mix: img=$(ls $MIX/images/*_post_disaster.png 2>/dev/null|wc -l)(应240)"

# ---- 3) 训练 mixflux_mask_36k ----
cd $ROOT
rm -rf output/stage3/mix/mixflux_mask_36k; rm -f xView2_*_valid_indices_*.npy
echo "[B36k] 训练 mixflux_mask_36k $(date +%H:%M)"
$IENV stages/stage3_changeos/train.py --config_path "$CFG" \
  --train_dataset_dir "$MIX" --val_dataset_dir "$TEST" \
  --model_dir output/stage3/mix/mixflux_mask_36k \
  --trainer th_ddp --mixed_precision fp16 --seed 42 \
  --milestones 4000 --eval_epoch_interval 10 --eval_inference_mode object \
  --init_checkpoint "$INIT" --master_port 29575 --project_root "$(pwd)" \
  > logs/mix_mixflux_mask_36k.log 2>&1

# ---- 4) 四方逐类对表 ----
echo ""
echo "===== B 受控对比(Turkey地震混训, 只换生成器)- 预注册锚: NeDS0.323/融合0.304/mask20k0.296 ====="
printf "%-18s %-9s %-8s %-8s | %-7s %-7s %-7s %-7s\n" "版本" "overall" "loc" "dam" "nodmg" "minor" "major" "destroy"
for n in mixneds mixflux mixflux_mask mixflux_mask_36k; do
  L=logs/mix_${n}.log
  [ -f "$L" ] || { printf "%-18s (无日志)\n" "$n"; continue; }
  best=$(grep -ai 'best scores' "$L"|tail -1|grep -aoE '0\.[0-9]+'|head -1)
  brk=$(grep -aA1 "Overall F1, Localization F1, Damage F1" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  dam=$(grep -aA1 "dam f1 per class" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  o=$(echo $brk|cut -d, -f1); lo=$(echo $brk|cut -d, -f2); da=$(echo $brk|cut -d, -f3)
  nd=$(echo $dam|cut -d, -f1); mi=$(echo $dam|cut -d, -f2); ma=$(echo $dam|cut -d, -f3); de=$(echo $dam|cut -d, -f4)
  printf "%-18s %-9s %-8s %-8s | %-7s %-7s %-7s %-7s\n" "$n" "${best:-?}" "$lo" "$da" "$nd" "$mi" "$ma" "$de"
done
echo "B-36K-DONE"
