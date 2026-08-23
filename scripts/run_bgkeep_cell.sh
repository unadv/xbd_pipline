#!/usr/bin/env bash
# 背景保留对比:① 只k真实  vs ③ k+整图重生成  vs ④ k+背景保留合成
# 用法: bash run_bgkeep_cell.sh <event> <k> <seed>
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
EV="${1:-mexico-earthquake}"; K="${2:-10}"; S="${3:-0}"
FS="$ROOT/data_store/stage3/fewshot/$EV"
ITERS=2000

mk_link() {
  mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done
}

C3="$FS/_c3_k${K}_s${S}_whole"; C4="$FS/_c4_k${K}_s${S}_bgkeep"
rm -rf "$C3" "$C4"; mkdir -p "$C3/train" "$C4/train"
mk_link "$FS/k${K}_s${S}" "$C3/train"; mk_link "$FS/synth_neds"        "$C3/train"
mk_link "$FS/k${K}_s${S}" "$C4/train"; mk_link "$FS/synth_neds_bgkeep" "$C4/train"
echo "③whole pairs: $(ls $C3/train/targets/*post_disaster_target.png|wc -l)  ④bgkeep pairs: $(ls $C4/train/targets/*post_disaster_target.png|wc -l)"

run() {
  echo "[$(date +%H:%M:%S)] >>> $1"
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy
  rm -rf "output/stage3/fewshot/$1"
  "$PY" stages/stage3_changeos/train.py \
    --config_path "$CFG" --train_dataset_dir "$2" \
    --val_dataset_dir "$FS/test" \
    --model_dir "output/stage3/fewshot/$1" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones $ITERS --eval_epoch_interval 30 --eval_inference_mode object \
    --init_source imagenet --master_port 29533 --project_root "$ROOT" \
    > "logs/bgkeep_${1}.log" 2>&1
  local b=$(grep -ai "best scores" "logs/bgkeep_${1}.log" | tail -1 | grep -aoE "0\.[0-9]+")
  echo "[$(date +%H:%M:%S)] <<< $1 best=${b:-NA}"
}

run "${EV}_k${K}_s${S}_real"   "$FS/k${K}_s${S}"   # ① 只真实
run "${EV}_k${K}_s${S}_whole"  "$C3/train"         # ③ +整图重生成
run "${EV}_k${K}_s${S}_bgkeep" "$C4/train"         # ④ +背景保留

echo "=== 对比 (event=$EV k=$K seed=$S) ==="
echo "① 只真实:       $(grep -ai 'best scores' logs/bgkeep_${EV}_k${K}_s${S}_real.log  |tail -1|grep -aoE '0\.[0-9]+')"
echo "③ +整图重生成:  $(grep -ai 'best scores' logs/bgkeep_${EV}_k${K}_s${S}_whole.log |tail -1|grep -aoE '0\.[0-9]+')"
echo "④ +背景保留:    $(grep -ai 'best scores' logs/bgkeep_${EV}_k${K}_s${S}_bgkeep.log|tail -1|grep -aoE '0\.[0-9]+')"
