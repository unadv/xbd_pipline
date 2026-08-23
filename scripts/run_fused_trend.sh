#!/usr/bin/env bash
# 融合版下游三点趋势判别: 20390/24390/26224 有效步, 各≥2 seed, ±std。
# 预注册判据(默认保守, 三分支两个不发车):
#   仍在爬(20k<24k<26k, gap>±std) -> 欠训练成立, 发多日续训;
#   平台/回落(26k≤24k) -> 生成器过拟合(+LPIPS U形互证), 续训腿废, 换杠杆;
#   乱序无趋势 -> 分辨率不够+噪声主导, 期望收益撑不起4-5天, 不发车。
# 以下游F1为准, LPIPS只做旁证; 若两者矛盾信F1。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage/bin/python
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
FS=$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
RES=$ROOT/logs/fused_trend_results.csv
CKDIR=$ROOT/models/train/flux2_tier3_cont

gpu_wait(){ for i in $(seq 1 720); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
record(){ local L=$3
  local o=$(grep -aA1 "Overall F1, Localization F1, Damage F1" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1|cut -d, -f1)
  local dam=$(grep -aA1 "dam f1 per class" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  echo "$1,$2,$o,$(echo $dam|cut -d, -f2),$(echo $dam|cut -d, -f3),$(echo $dam|cut -d, -f4)" >> "$RES"
  echo "[rec] $1 seed$2: overall=$o"
}
train(){ gpu_wait; rm -rf output/stage3/mix/$2; rm -f xView2_*_valid_indices_*.npy
  $IENV stages/stage3_changeos/train.py --config_path "$CFG" --train_dataset_dir "$1" --val_dataset_dir "$TEST" \
    --model_dir output/stage3/mix/$2 --trainer th_ddp --mixed_precision fp16 --seed $3 --milestones 4000 \
    --eval_epoch_interval 10 --eval_inference_mode object --init_checkpoint "$INIT" \
    --master_port $((29600+RANDOM%50)) --project_root "$(pwd)" > logs/mix_$2.log 2>&1; }

cd $ROOT
[ -f "$RES" ] || echo "point,seed,overall,minor,major,destroyed" > "$RES"
# 复用 24390(已有3 seed, 从 multiseed csv 抽)
grep -q "^24390," "$RES" || grep "^fused," logs/B_multiseed_results.csv | sed 's/^fused,/24390,/' >> "$RES"

# 两个新点: step-4000=20390, step-9834=26224
declare -A CK=( [20390]=step-4000 [26224]=step-9834 )
for eff in 20390 26224; do
  SYN=$FS/synth_flux_${eff}; MIX=$FS/_mix_flux_${eff}
  if [ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -lt 100 ]; then
    gpu_wait; echo "[gen] 融合合成 eff=$eff ($CKDIR/${CK[$eff]}.safetensors) $(date +%H:%M)"
    cd /media/csudxy504/zl/DiffSynth-Studio
    $ZENV $ROOT/scripts/build_fused_synth.py "$CKDIR/${CK[$eff]}.safetensors" "$SYN" 2>&1 | grep -aE "FUSED-SYNTH-DONE|loaded|/120"
    cd $ROOT
  fi
  rm -rf "$MIX"; mkdir -p "$MIX/images" "$MIX/targets"
  cp $FS/source_real/images/* "$MIX/images/"; cp $FS/source_real/targets/* "$MIX/targets/"
  cp $SYN/images/* "$MIX/images/"; cp $SYN/targets/* "$MIX/targets/"
  for s in 42 43; do train "$MIX" "fused_${eff}_s${s}" $s; record $eff $s logs/mix_fused_${eff}_s${s}.log; done
done

echo ""; echo "===== 融合三点趋势(mean±std, 以下游overall F1为准)====="
$ZENV - <<PY
import csv,statistics as st
rows=list(csv.DictReader(open("$RES")))
pts={}
for p in ["20390","24390","26224"]:
    vals=[float(r["overall"]) for r in rows if r["point"]==p]
    if vals: pts[p]=(st.mean(vals), st.pstdev(vals) if len(vals)>1 else 0, len(vals))
for p in ["20390","24390","26224"]:
    if p in pts: m,s,n=pts[p]; print(f"  eff{p}: overall {m:.4f}±{s:.4f} (n={n})")
# 预注册判据
if all(p in pts for p in ["20390","24390","26224"]):
    a,b,c=pts["20390"][0],pts["24390"][0],pts["26224"][0]
    sd=max(pts["24390"][1],pts["26224"][1],0.003)
    print(f"\n  [判据] 20390={a:.3f} 24390={b:.3f} 26224={c:.3f}, 参考σ≈{sd:.3f}, NeDS锚0.314")
    if c>b+sd and b>=a-sd:  print("  → 仍在爬: 欠训练成立, 发多日续训冲NeDS")
    elif c<=b+sd:           print("  → 平台/回落: 生成器过拟合(+LPIPS U形), 续训腿废, 换杠杆(多样性: 早停选点+CFG)")
    else:                   print("  → 乱序/噪声主导: 分辨率不够, 期望收益撑不起4-5天, 不发车")
PY
echo "FUSED-TREND-DONE"
