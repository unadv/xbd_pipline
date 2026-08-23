set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
FS=$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY
CFGF=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
MIX=$FS/_mix_cfg6; RES=$ROOT/logs/cfg_scan_results.csv
gpu_wait(){ for i in $(seq 1 900); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|head -1); [ "${f:-0}" -gt 17000 ] && return; sleep 60; done; }
echo "[cfg6var] 等 r128 完成..."; for i in $(seq 1 900); do grep -aq "R128-DONE" $ROOT/logs/r128_chain.log 2>/dev/null && break; sleep 60; done
echo "[cfg6var] r128 完成, 跑 cfg6 seed43/44 $(date +%H:%M)"
cd $ROOT
for s in 43 44; do
  gpu_wait; rm -rf output/stage3/mix/cfg6_s${s}; rm -f xView2_*_valid_indices_*.npy
  $IENV stages/stage3_changeos/train.py --config_path "$CFGF" --train_dataset_dir "$MIX" --val_dataset_dir "$FS/test" \
    --model_dir output/stage3/mix/cfg6_s${s} --trainer th_ddp --mixed_precision fp16 --seed $s --milestones 4000 \
    --eval_epoch_interval 10 --eval_inference_mode object --init_checkpoint "$INIT" --master_port $((29750+RANDOM%50)) --project_root "$(pwd)" > logs/mix_cfg6_s${s}.log 2>&1
  o=$(grep -aA1 "Overall F1, Localization F1, Damage F1" logs/mix_cfg6_s${s}.log|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1|cut -d, -f1)
  dam=$(grep -aA1 "dam f1 per class" logs/mix_cfg6_s${s}.log|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  echo "cfg6,$s,$o,$(echo $dam|cut -d, -f2),$(echo $dam|cut -d, -f3),$(echo $dam|cut -d, -f4)" >> "$RES"
  echo "[cfg6var] seed$s: overall=$o"
done
echo "===== CFG6 三seed定论 ====="
/media/csudxy504/zl/conda_envs/zimage/bin/python - <<PY
import csv,statistics as st
r=[x for x in csv.DictReader(open("$RES")) if x["cfg"]=="cfg6"]
v=[float(x["overall"]) for x in r]
print(f"  CFG6: {st.mean(v):.4f}±{st.pstdev(v):.4f} (n={len(v)}) vs cfg4=0.305, NeDS=0.314")
PY
echo "CFG6-VAR-DONE"
