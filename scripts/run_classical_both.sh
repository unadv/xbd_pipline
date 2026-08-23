#!/usr/bin/env bash
# 经典增强档:k真实 + 经典增广合成 → ChangeOS(imagenet init, 2000 iter),Turkey+Pakistan 串跑
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
K=10; S=0; ITERS=2000

mk_link() {
  mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done
}

for EV in EARTHQUAKE-TURKEY PAKISTAN-FLOODING; do
  FS="$ROOT/data_store/stage3/fewshot/$EV"
  echo "########## [$(date +%H:%M:%S)] $EV 经典增强 ##########"
  $PY stages/stage_neds/gen_classical_aug.py "$EV" $K $S 120
  C6="$FS/_c6_k${K}_s${S}_classical"
  rm -rf "$C6"; mkdir -p "$C6/train"
  mk_link "$FS/k${K}_s${S}"     "$C6/train"
  mk_link "$FS/synth_classical" "$C6/train"
  echo "classical pairs: $(ls $C6/train/targets/*post_disaster_target.png|wc -l)"
  id=${EV}_k${K}_s${S}_classical
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy; rm -rf "output/stage3/fewshot/$id"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$C6/train" --val_dataset_dir "$FS/test" \
    --model_dir "output/stage3/fewshot/$id" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones $ITERS --eval_epoch_interval 30 --eval_inference_mode object \
    --init_source imagenet --master_port 29555 --project_root "$ROOT" \
    > "logs/adapt_${id}.log" 2>&1
  echo "[$(date +%H:%M:%S)] $EV classical best=$(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
done
echo "CLASSICAL-ALLDONE"
