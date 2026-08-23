#!/usr/bin/env bash
# 多seed B 方差实验: mask-36k换3个生成seed + 基线换训练seed, 拿 mean±std 判"mask是否稳定低于融合"。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage/bin/python
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CK=$ROOT/models/train/flux2_tier3_mask_cont/ckpt_36000.pt
FS=$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
RES=$ROOT/logs/B_multiseed_results.csv
PROMPT="aerial satellite image of Turkey after an earthquake"

gpu_wait(){ for i in $(seq 1 720); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|grep -oE "[0-9]+"|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
record(){ # $1 version $2 seed $3 logfile
  local L=$3
  local brk=$(grep -aA1 "Overall F1, Localization F1, Damage F1" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  local dam=$(grep -aA1 "dam f1 per class" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  local o=$(echo $brk|cut -d, -f1); local mi=$(echo $dam|cut -d, -f2); local ma=$(echo $dam|cut -d, -f3); local de=$(echo $dam|cut -d, -f4)
  echo "$1,$2,$o,$mi,$ma,$de" >> "$RES"
  echo "[rec] $1 seed$2: overall=$o minor=$mi major=$ma destroyed=$de"
}
train(){ # $1 traindir $2 modelname $3 seed
  gpu_wait; rm -rf output/stage3/mix/$2; rm -f xView2_*_valid_indices_*.npy
  $IENV stages/stage3_changeos/train.py --config_path "$CFG" --train_dataset_dir "$1" --val_dataset_dir "$TEST" \
    --model_dir output/stage3/mix/$2 --trainer th_ddp --mixed_precision fp16 --seed $3 \
    --milestones 4000 --eval_epoch_interval 10 --eval_inference_mode object --init_checkpoint "$INIT" \
    --master_port $((29580+RANDOM%50)) --project_root "$(pwd)" > logs/mix_$2.log 2>&1
}

cd $ROOT
[ -f "$RES" ] || echo "version,seed,overall,minor,major,destroyed" > "$RES"
# 预置已知单点: 从现成 log 用同一 record() 抽末评(与新点口径一致)
grep -q "^neds,42,"    "$RES" || record neds  42 logs/mix_mixneds.log
grep -q "^fused,42,"   "$RES" || record fused 42 logs/mix_mixflux.log
grep -q "^mask36k,0,"  "$RES" || record mask36k 0 logs/mix_mixflux_mask_36k.log

# ---- mask-36k: 3 个生成 seed ----
for gs in 1 2 3; do
  SYN=$FS/synth_flux_mask_36k_s${gs}; MIX=$FS/_mix_36k_s${gs}
  if [ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -lt 100 ]; then
    gpu_wait; echo "[gen] mask36k gen_seed=$gs $(date +%H:%M)"
    cd /media/csudxy504/zl/DiffSynth-Studio
    GEN_SEED=$gs $ZENV $ROOT/scripts/flux2_mask_gen.py "$CK" batch "$FS/synth_neds" "$SYN" 120 "$PROMPT" 2>&1 | grep -aE "BATCH-DONE|batch\] done"
    cd $ROOT
  fi
  rm -rf "$MIX"; mkdir -p "$MIX/images" "$MIX/targets"
  cp $FS/source_real/images/* "$MIX/images/"; cp $FS/source_real/targets/* "$MIX/targets/"
  cp $SYN/images/* "$MIX/images/"; cp $SYN/targets/* "$MIX/targets/"
  train "$MIX" "mask36k_s${gs}" 42
  record mask36k $gs logs/mix_mask36k_s${gs}.log
done

# ---- 基线训练seed方差(复用现成 synth, 不重生成)----
for ts in 43 44; do
  train "$FS/_mix_neds"  "neds_s${ts}"  $ts; record neds  $ts logs/mix_neds_s${ts}.log
  train "$FS/_mix_flux"  "fused_s${ts}" $ts; record fused $ts logs/mix_fused_s${ts}.log
done

# ---- 汇总 mean±std ----
echo ""; echo "===== 多seed汇总(mean±std)====="
$ZENV - <<PY
import csv,statistics as st
rows=list(csv.DictReader(open("$RES")))
for v in ["neds","fused","mask36k"]:
    r=[x for x in rows if x["version"]==v]
    def ms(k):
        vals=[float(x[k]) for x in r]
        return (st.mean(vals), st.pstdev(vals) if len(vals)>1 else 0, len(vals))
    o=ms("overall"); mi=ms("minor"); ma=ms("major"); de=ms("destroyed")
    print(f"{v:10s} n={o[2]} | overall {o[0]:.3f}±{o[1]:.3f} | minor {mi[0]:.3f}±{mi[1]:.3f} | major {ma[0]:.3f}±{ma[1]:.3f} | destroyed {de[0]:.3f}±{de[1]:.3f}")
PY
echo "B-MULTISEED-DONE"
