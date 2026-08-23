#!/usr/bin/env bash
# P1-3: 新 EBD 事件全链 —— 转换→切分→冻结合成→适配NeDS→适配合成→四档(①/②/③/④)
# 用法: bash run_p13_event.sh <EVENT> <N_convert> <event_label>
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
INIT=weights/changeos/changeos_r50_official_statedict.pth
EV="${1:-PAKISTAN-FLOODING}"; N="${2:-800}"; EVLAB="${3:-2}"
FS=$ROOT/data_store/stage3/fewshot/$EV

echo "===== [$(date +%H:%M:%S)] 1 转换 $EV ($N 对) ====="
$PY stages/stage_neds/convert_ebd_event.py $EV $N 2>&1 | tail -2
echo "===== [$(date +%H:%M:%S)] 2 切 few-shot ====="
$PY stages/stage3_changeos/prepare_fewshot.py $EV 2>&1 | tail -2
echo "===== [$(date +%H:%M:%S)] 3 冻结合成 ====="
$PY stages/stage_neds/gen_fewshot_synth.py $EV $EVLAB 120 2>&1 | tail -2
echo "===== [$(date +%H:%M:%S)] 4 适配 NeDS (k=10) ====="
$PY stages/stage_neds/train_neds_lora.py --event $EV --k 10 --seed 0 --lora-target both --rank 8 --steps 800 2>&1 | tail -3
echo "===== [$(date +%H:%M:%S)] 5 适配合成 ====="
$PY stages/stage_neds/gen_neds_adapted.py $EV output/neds_lora/${EV}_k10_s0_both_r8 $EVLAB 120 2>&1 | tail -2

echo "===== [$(date +%H:%M:%S)] 6 四档下游 (k=10 s0) ====="
# ② 判别式 DA(官方权重初始化)
id=${EV}_k10_s0_discrim
rm -f "$ROOT"/xView2_*_valid_indices_*.npy; rm -rf "output/stage3/fewshot/$id"
$PY stages/stage3_changeos/train.py --config_path $CFG \
  --train_dataset_dir $FS/k10_s0 --val_dataset_dir $FS/test \
  --model_dir output/stage3/fewshot/$id --trainer th_ddp --mixed_precision fp16 --seed 42 \
  --milestones 2000 --eval_epoch_interval 30 --eval_inference_mode object \
  --init_source xbd_pretrained --init_checkpoint $INIT \
  --master_port 29547 --project_root $ROOT > logs/adapt_${id}.log 2>&1
echo "② discrim best=$(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
# ①/③/④
bash scripts/run_adapt_cell.sh $EV 10 0

echo "===== [$(date +%H:%M:%S)] $EV 完成,汇总 ====="
echo "① real:    $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_real.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "② discrim: $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_discrim.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "③ frozen:  $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_frozen.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "④ adapted: $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_adapted.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
