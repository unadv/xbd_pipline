#!/usr/bin/env bash
# EBD-Turkey 路B链:① 冻结合成  ② k=10 LoRA适配NeDS  ③ 适配合成
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
EV=EARTHQUAKE-TURKEY; EVLAB=2
LORA=output/neds_lora/${EV}_k10_s0_both_r8
echo "===== [$(date +%H:%M:%S)] 1/3 冻结 NeDS 合成 ====="
$PY stages/stage_neds/gen_fewshot_synth.py $EV $EVLAB 120 2>&1 | tail -3
echo "===== [$(date +%H:%M:%S)] 2/3 k=10 LoRA 适配 NeDS ====="
$PY stages/stage_neds/train_neds_lora.py --event $EV --k 10 --seed 0 --lora-target both --rank 8 --steps 800 2>&1 | tail -4
echo "===== [$(date +%H:%M:%S)] 3/3 适配 NeDS 合成 ====="
$PY stages/stage_neds/gen_neds_adapted.py $EV $LORA $EVLAB 120 2>&1 | tail -3
echo "===== [$(date +%H:%M:%S)] 链完成 ====="
echo "frozen=$(ls data_store/stage3/fewshot/$EV/synth_neds/images/*_post_disaster.png 2>/dev/null|wc -l) adapted=$(ls data_store/stage3/fewshot/$EV/synth_neds_adapted/images/*_post_disaster.png 2>/dev/null|wc -l)"
