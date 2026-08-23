#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=weights/changeos/changeos_r50_official_statedict.pth
FS=data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test
ITERS=${1:-2000}
run_train() {
  local synth=$1 name=$2
  local id=turkey_cmp_${name}
  rm -rf "output/stage3/cmp/$id"; rm -f xView2_*_valid_indices_*.npy
  echo "[$(date +%H:%M:%S)] >>> ② ③ $name (train=$synth)"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$FS/$synth" --val_dataset_dir "$TEST" \
    --model_dir "output/stage3/cmp/$id" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 \
    --milestones $ITERS --eval_epoch_interval 30 --eval_inference_mode object \
    --init_checkpoint "$INIT" --master_port 29571 --project_root "$(pwd)" \
    > logs/cmp_${name}.log 2>&1
  echo "[$(date +%H:%M:%S)] <<< $name best=$(grep -ai 'best scores' logs/cmp_${name}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
}
echo "===== ① source-only (eval xbd预训练 on 土耳其test) ====="
$PY stages/stage3_changeos/eval.py --config_path "$CFG" --dataset_dir "$TEST" \
  --checkpoint "$INIT" --output_json output/stage3/cmp/source_only.json \
  > logs/cmp_source_only.log 2>&1 || echo "① eval.py 失败,稍后单独处理"
echo "① best=$(grep -aiE 'f1|score' logs/cmp_source_only.log|tail -1)"
run_train synth_neds neds
run_train synth_flux flux
echo "===== 对比汇总 (final_f1, 越高越好) ====="
echo "① source-only: $(grep -aiE 'final_f1|f1' logs/cmp_source_only.log|grep -aoE '0\.[0-9]+'|head -1)"
echo "② +NeDS合成 : $(grep -ai 'best scores' logs/cmp_neds.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "③ +FLUX合成 : $(grep -ai 'best scores' logs/cmp_flux.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "TURKEY-CMP-DONE"
