#!/usr/bin/env bash
# A: Turkey 判别式DA基线②(官方ChangeOS初始化+微调同k) ; B: 近域santa-rosa ①/③/④
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
INIT=weights/changeos/changeos_r50_official_statedict.pth

echo "===== [$(date +%H:%M:%S)] B0: 生成 santa-rosa 适配合成 ====="
$PY stages/stage_neds/gen_neds_adapted.py santa-rosa-wildfire \
  output/neds_lora/santa-rosa-wildfire_k10_s0_both_r8 2 120 2>&1 | tail -2

# A: Turkey 判别式 DA 基线 ②(官方权重初始化,在同 k=10 上微调),seed 0/1/2
run_discrim() { # $1=event $2=seed
  local EV=$1 S=$2 FS=$ROOT/data_store/stage3/fewshot/$1
  local id=${EV}_k10_s${S}_discrim
  echo "[$(date +%H:%M:%S)] >>> ② $id (官方权重初始化微调)"
  rm -f "$ROOT"/xView2_*_valid_indices_*.npy; rm -rf "output/stage3/fewshot/$id"
  $PY stages/stage3_changeos/train.py --config_path $CFG \
    --train_dataset_dir $FS/k10_s${S} --val_dataset_dir $FS/test \
    --model_dir output/stage3/fewshot/$id --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones 2000 --eval_epoch_interval 30 --eval_inference_mode object \
    --init_source xbd_pretrained --init_checkpoint $INIT \
    --master_port 29543 --project_root $ROOT > logs/adapt_${id}.log 2>&1
  echo "[$(date +%H:%M:%S)] <<< $id best=$(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
}
echo "===== [$(date +%H:%M:%S)] A: Turkey 判别式基线 ② (seed0/1/2) ====="
for s in 0 1 2; do run_discrim EARTHQUAKE-TURKEY $s; done

echo "===== [$(date +%H:%M:%S)] B: 近域 santa-rosa ①/③/④ (seed0) ====="
bash scripts/run_adapt_cell.sh santa-rosa-wildfire 10 0

echo "===== [$(date +%H:%M:%S)] 全部完成 ====="
echo "--- Turkey ② 判别式 ---"
for s in 0 1 2; do echo "s$s discrim: $(grep -ai 'best scores' logs/adapt_EARTHQUAKE-TURKEY_k10_s${s}_discrim.log 2>/dev/null|tail -1|grep -aoE '0\.[0-9]+'|head -1)"; done
echo "--- santa-rosa 近域 ---"
for t in real frozen adapted; do echo "$t: $(grep -ai 'best scores' logs/adapt_santa-rosa-wildfire_k10_s0_$t.log 2>/dev/null|tail -1|grep -aoE '0\.[0-9]+'|head -1)"; done
