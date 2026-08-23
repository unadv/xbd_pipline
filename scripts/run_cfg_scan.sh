#!/usr/bin/env bash
# CFG 多样性扫描: 融合24390(峰值ckpt), CFG∈{2,3,6}各1 seed扫描, 对锚 cfg4=0.305±0.005(已有3seed)。
# 假设: 过拟合病根=背下tier3 post风格; 低CFG=更多样性=可能松动过拟合→下游升。便宜(不重训)。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage/bin/python
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
FS=$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test
CFGF=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
LORA=$ROOT/models/train/flux2_tier3_cont/step-8000.safetensors  # 24390峰值
RES=$ROOT/logs/cfg_scan_results.csv
gpu_wait(){ for i in $(seq 1 720); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
record(){ local L=$3
  local o=$(grep -aA1 "Overall F1, Localization F1, Damage F1" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1|cut -d, -f1)
  local dam=$(grep -aA1 "dam f1 per class" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  echo "cfg$1,$2,$o,$(echo $dam|cut -d, -f2),$(echo $dam|cut -d, -f3),$(echo $dam|cut -d, -f4)" >> "$RES"
  echo "[rec] cfg$1 seed$2: overall=$o"; }
train(){ gpu_wait; rm -rf output/stage3/mix/$2; rm -f xView2_*_valid_indices_*.npy
  $IENV stages/stage3_changeos/train.py --config_path "$CFGF" --train_dataset_dir "$1" --val_dataset_dir "$TEST" \
    --model_dir output/stage3/mix/$2 --trainer th_ddp --mixed_precision fp16 --seed $3 --milestones 4000 \
    --eval_epoch_interval 10 --eval_inference_mode object --init_checkpoint "$INIT" \
    --master_port $((29650+RANDOM%50)) --project_root "$(pwd)" > logs/mix_$2.log 2>&1; }
cd $ROOT
[ -f "$RES" ] || echo "cfg,seed,overall,minor,major,destroyed" > "$RES"
# 锚: cfg4 = 24390 已有3 seed
grep -q "^cfg4," "$RES" || grep "^24390," logs/fused_trend_results.csv 2>/dev/null | sed 's/^24390,/cfg4,/' >> "$RES"

for cfg in 2 3 6; do
  SYN=$FS/synth_flux_cfg${cfg}; MIX=$FS/_mix_cfg${cfg}
  if [ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -lt 100 ]; then
    gpu_wait; echo "[gen] 融合 CFG=$cfg $(date +%H:%M)"
    cd /media/csudxy504/zl/DiffSynth-Studio
    CFG=$cfg $ZENV $ROOT/scripts/build_fused_synth.py "$LORA" "$SYN" 2>&1 | grep -aE "FUSED-SYNTH-DONE|loaded|/120"
    cd $ROOT
  fi
  rm -rf "$MIX"; mkdir -p "$MIX/images" "$MIX/targets"
  cp $FS/source_real/images/* "$MIX/images/"; cp $FS/source_real/targets/* "$MIX/targets/"
  cp $SYN/images/* "$MIX/images/"; cp $SYN/targets/* "$MIX/targets/"
  train "$MIX" "cfg${cfg}_s42" 42; record $cfg 42 logs/mix_cfg${cfg}_s42.log
done

echo ""; echo "===== CFG 扫描(overall F1, 锚 cfg4=0.305±0.005)====="
$ZENV - <<PY
import csv,statistics as st
rows=list(csv.DictReader(open("$RES")))
for c in ["2","3","4","6"]:
    v=[float(r["overall"]) for r in rows if r["cfg"]==f"cfg{c}"]
    if v: print(f"  CFG{c}: overall {st.mean(v):.4f}"+(f"±{st.pstdev(v):.4f}(n={len(v)})" if len(v)>1 else f" (n=1)"))
print("  判读: 有CFG明显>0.305(超1σ≈0.005)则值得加方差确认; 否则CFG杠杆无效, 以0.305定稿")
PY
echo "CFG-SCAN-DONE"
