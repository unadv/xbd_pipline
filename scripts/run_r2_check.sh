#!/usr/bin/env bash
# r=2 下游验证:生成 r2 适配合成 → 训 ④_r2 → 对比 ③冻结 / ④_r8
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
EV=EARTHQUAKE-TURKEY; FS=$ROOT/data_store/stage3/fewshot/$EV

echo "===== [$(date +%H:%M:%S)] 1 备份 r8 适配合成 ====="
[ -d "$FS/synth_neds_adapted_r8" ] || mv "$FS/synth_neds_adapted" "$FS/synth_neds_adapted_r8"
echo "r8 备份: $(ls $FS/synth_neds_adapted_r8/images/*_post_disaster.png 2>/dev/null|wc -l) 张"

echo "===== [$(date +%H:%M:%S)] 2 生成 r2 适配合成 ====="
rm -rf "$FS/synth_neds_adapted"
$PY stages/stage_neds/gen_neds_adapted.py $EV output/neds_lora/${EV}_k10_s0_both_r2 2 120 2 2>&1 | tail -2
mv "$FS/synth_neds_adapted" "$FS/synth_neds_adapted_r2"
echo "r2 合成: $(ls $FS/synth_neds_adapted_r2/images/*_post_disaster.png 2>/dev/null|wc -l) 张"

echo "===== [$(date +%H:%M:%S)] 3 训下游 ④_r2 ====="
mk_link() { mkdir -p "$2/images" "$2/targets"
  for f in "$1/images/"*; do ln -sf "$(readlink -f "$f")" "$2/images/$(basename "$f")"; done
  for f in "$1/targets/"*; do ln -sf "$(readlink -f "$f")" "$2/targets/$(basename "$f")"; done; }
C=$FS/_c4_r2; rm -rf "$C"; mkdir -p "$C/train"
mk_link "$FS/k10_s0" "$C/train"; mk_link "$FS/synth_neds_adapted_r2" "$C/train"
id=${EV}_k10_s0_adapted_r2
rm -f "$ROOT"/xView2_*_valid_indices_*.npy; rm -rf "output/stage3/fewshot/$id"
$PY stages/stage3_changeos/train.py --config_path $CFG \
  --train_dataset_dir "$C/train" --val_dataset_dir "$FS/test" \
  --model_dir output/stage3/fewshot/$id --trainer th_ddp --mixed_precision fp16 --seed 42 \
  --milestones 2000 --eval_epoch_interval 30 --eval_inference_mode object \
  --init_source imagenet --master_port 29551 --project_root $ROOT > logs/adapt_${id}.log 2>&1

echo "===== [$(date +%H:%M:%S)] 完成,对比 (土耳其 k=10 s0) ====="
echo "③ 冻结合成:    $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_frozen.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "④ 适配 r=8:    $(grep -ai 'best scores' logs/adapt_${EV}_k10_s0_adapted.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
echo "④ 适配 r=2:    $(grep -ai 'best scores' logs/adapt_${id}.log|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
