#!/usr/bin/env bash
# 随机灾种(对齐 NeDS 原文)重跑 Turkey ③冻结 / ④适配(r=2),与固定label=2对比
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
EV=EARTHQUAKE-TURKEY; FS=$ROOT/data_store/stage3/fewshot/$EV
LORA=output/neds_lora/${EV}_k10_s0_both_r2_rand

echo "===== [$(date +%H:%M:%S)] 1 随机灾种 冻结合成 ====="
$PY stages/stage_neds/gen_fewshot_synth.py $EV -1 120 "0.1,0.3,0.3,0.3" synth_neds_rand 2>&1 | tail -2
echo "===== [$(date +%H:%M:%S)] 2 随机灾种 适配NeDS (r=2) ====="
$PY stages/stage_neds/train_neds_lora.py --event $EV --k 10 --seed 0 --lora-target both --rank 2 --steps 800 --event-label -1 --out $LORA 2>&1 | tail -3
echo "===== [$(date +%H:%M:%S)] 3 随机灾种 适配合成 ====="
$PY stages/stage_neds/gen_neds_adapted.py $EV $LORA -1 120 2 synth_neds_adapted_rand 2>&1 | tail -2

mk_link() { mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done; }
run() {  # $1 id  $2 synth_dir
  local id=${EV}_k10_s0_$1 C=$FS/_c_$1
  rm -rf "$C"; mkdir -p "$C/train"; mk_link "$FS/k10_s0" "$C/train"; mk_link "$FS/$2" "$C/train"
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy; rm -rf "output/stage3/fewshot/$id"
  $PY stages/stage3_changeos/train.py --config_path $CFG \
    --train_dataset_dir "$C/train" --val_dataset_dir "$FS/test" \
    --model_dir output/stage3/fewshot/$id --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 2000 --eval_epoch_interval 30 --eval_inference_mode object \
    --init_source imagenet --master_port 29553 --project_root $ROOT > logs/adapt_${id}.log 2>&1
  echo "[$(date +%H:%M:%S)] $id best=$(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
}
echo "===== [$(date +%H:%M:%S)] 4 下游 ③_rand / ④_rand ====="
run frozen_rand  synth_neds_rand
run adapted_rand synth_neds_adapted_rand

echo "===== 对比 (Turkey k=10 s0) ====="
echo "③ 冻结(固定label2): $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_frozen.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "③ 冻结(随机灾种):   $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_frozen_rand.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "④ 适配r2(固定label2):$(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_adapted_r2.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "④ 适配r2(随机灾种):  $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_adapted_rand.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
