#!/usr/bin/env bash
# Copy-paste 增强档:k真实 + copy-paste合成 → ChangeOS(与③④同口径:imagenet init, 2000 iter)
# 用法: bash run_copypaste_cell.sh <event> <k> <seed>
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
EV="${1:-EARTHQUAKE-TURKEY}"; K="${2:-10}"; S="${3:-0}"
FS="$ROOT/data_store/stage3/fewshot/$EV"
ITERS=2000

mk_link() {
  mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done
}

# 1) 生成 copy-paste 合成(若已存在会覆盖)
if [ ! -d "$FS/synth_copypaste/images" ] || [ "$(ls $FS/synth_copypaste/images 2>/dev/null | wc -l)" -lt 200 ]; then
  $PY stages/stage_neds/gen_copypaste_synth.py "$EV" "$K" "$S" 120
fi

# 2) 链接 k + copy-paste
C5="$FS/_c5_k${K}_s${S}_copypaste"
rm -rf "$C5"; mkdir -p "$C5/train"
mk_link "$FS/k${K}_s${S}"     "$C5/train"
mk_link "$FS/synth_copypaste" "$C5/train"
echo "copy-paste pairs: $(ls $C5/train/targets/*post_disaster_target.png|wc -l)"

# 3) 训练 + eval
id=${EV}_k${K}_s${S}_copypaste
rm -f "$ROOT"/xView2_*_valid_indices_*.npy
rm -rf "output/stage3/fewshot/$id"
$PY stages/stage3_changeos/train.py --config_path "$CFG" \
  --train_dataset_dir "$C5/train" --val_dataset_dir "$FS/test" \
  --model_dir "output/stage3/fewshot/$id" \
  --trainer th_ddp --mixed_precision fp16 --seed 42 \
  --milestones $ITERS --eval_epoch_interval 30 --eval_inference_mode object \
  --init_source imagenet --master_port 29553 --project_root "$ROOT" \
  > "logs/adapt_${id}.log" 2>&1
echo "copy-paste best=$(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "CP-DONE-$EV"
