#!/usr/bin/env bash
# 用 xBD 预训练 ChangeOS 初始化重跑增强档(③④ + copy-paste + classical),与 ②/STCA 同起点。
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
K=10; S=0; ITERS=2000

mk_link() {
  mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done
}

run_cell() {
  local ev=$1 synth=$2 name=$3
  local FS=$ROOT/data_store/stage3/fewshot/$ev
  local C=$FS/_xbd_${name}
  rm -rf "$C"; mkdir -p "$C/train"
  mk_link "$FS/k${K}_s${S}" "$C/train"
  mk_link "$FS/$synth"      "$C/train"
  local id=${ev}_k${K}_s${S}_${name}_xbdinit
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy; rm -rf "output/stage3/fewshot/$id"
  echo "[$(date +%H:%M:%S)] >>> $id (synth=$synth, xBD init)"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$C/train" --val_dataset_dir "$FS/test" \
    --model_dir "output/stage3/fewshot/$id" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones $ITERS --eval_epoch_interval 30 --eval_inference_mode object \
    --init_source xbd_pretrained --init_checkpoint "$INIT" \
    --master_port 29561 --project_root "$ROOT" > "logs/adapt_${id}.log" 2>&1
  echo "[$(date +%H:%M:%S)] <<< $id best=$(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
}

# ③④ 优先(两个事件)
run_cell EARTHQUAKE-TURKEY  synth_neds             frozen
run_cell EARTHQUAKE-TURKEY  synth_neds_adapted_r8  adapted
run_cell PAKISTAN-FLOODING  synth_neds             frozen
run_cell PAKISTAN-FLOODING  synth_neds_adapted     adapted
# 一致性:copy-paste + classical 也换 xBD 初始化
run_cell EARTHQUAKE-TURKEY  synth_copypaste        copypaste
run_cell EARTHQUAKE-TURKEY  synth_classical        classical
run_cell PAKISTAN-FLOODING  synth_copypaste        copypaste
run_cell PAKISTAN-FLOODING  synth_classical        classical

echo "===== xBD-init 汇总 ====="
for ev in EARTHQUAKE-TURKEY PAKISTAN-FLOODING; do
  for c in frozen adapted copypaste classical; do
    echo "$ev $c: $(grep -ai 'best scores' logs/adapt_${ev}_k10_s0_${c}_xbdinit.log 2>/dev/null|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
  done
done
echo "XBDINIT-ALLDONE"
