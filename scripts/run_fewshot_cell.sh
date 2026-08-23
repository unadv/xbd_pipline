#!/usr/bin/env bash
# few-shot 单事件验证:cell① 只k真实  vs  cell③ k真实+NeDS合成
# 用法: bash run_fewshot_cell.sh <event> <k> <seed>
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
EV="${1:-santa-rosa-wildfire}"; K="${2:-5}"; S="${3:-0}"
FS="$ROOT/data_store/stage3/fewshot/$EV"
ITERS=2000   # few-shot: 数据极少,2000步足够(best来得早)

mk_link() { # $1 src_split  $2 dst_split
  mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done
}

# cell③ 目录 = k真实 + synth
CELL3="$FS/_cell3_k${K}_s${S}_neds"
rm -rf "$CELL3"; mkdir -p "$CELL3/train"
mk_link "$FS/k${K}_s${S}" "$CELL3/train"
mk_link "$FS/synth_neds"  "$CELL3/train"
echo "cell③ train pairs: $(ls $CELL3/train/targets/*post_disaster_target.png 2>/dev/null | wc -l)"

run() { # $1 exp_id  $2 train_dir
  echo "[$(date +%H:%M:%S)] >>> $1"
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy
  rm -rf "output/stage3/fewshot/$1"
  "$PY" stages/stage3_changeos/train.py \
    --config_path "$CFG" --train_dataset_dir "$2" \
    --val_dataset_dir "$FS/test" \
    --model_dir "output/stage3/fewshot/$1" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones $ITERS --eval_epoch_interval 30 --eval_inference_mode object \
    --init_source imagenet --master_port 29531 --project_root "$ROOT" \
    > "logs/fewshot_${1}.log" 2>&1
  local b=$(grep -ai "best scores" "logs/fewshot_${1}.log" | tail -1 | grep -aoE "0\.[0-9]+")
  echo "[$(date +%H:%M:%S)] <<< $1 best=${b:-NA}"
}

run "${EV}_k${K}_s${S}_real"     "$FS/k${K}_s${S}"     # cell① 只真实
run "${EV}_k${K}_s${S}_neds"     "$CELL3/train"        # cell③ 真实+NeDS

echo "=== 对比 ==="
echo "cell① 只${K}真实:   $(grep -ai 'best scores' logs/fewshot_${EV}_k${K}_s${S}_real.log | tail -1 | grep -aoE '0\.[0-9]+')"
echo "cell③ ${K}真实+NeDS: $(grep -ai 'best scores' logs/fewshot_${EV}_k${K}_s${S}_neds.log | tail -1 | grep -aoE '0\.[0-9]+')"
