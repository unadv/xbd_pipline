#!/usr/bin/env bash
# 增益vs数据量曲线 G2/G3(5%/10%): FLUX融合合成1:1 × 3seed, 对 real-only锚。1%已有(0.447 vs 0.271)。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage/bin/python
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT_CO=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
RES=$ROOT/logs/curve_results.csv
gpu_wait(){ for i in $(seq 1 900); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|grep -oE "[0-9]+"|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
cd $ROOT
[ -f "$RES" ] || echo "ratio,arm,seed,overall" > "$RES"
# 记 1% 已有结果
grep -q "^1,flux," "$RES" || { for r in $(grep -v '^seed' logs/fewshot_flux_results.csv 2>/dev/null); do echo "1,flux,${r%,*},${r#*,}" >> "$RES"; done; }

# 比例表: name real_split N_synth
run_ratio(){
  local RN="$1" RSPLIT="$2" N="$3"
  local G=$ROOT/data_store/stage3/$RSPLIT
  local SYN=$ROOT/data_store/stage3/curve_${RN}/synth_flux
  local DS=$ROOT/data_store/stage3/curve_${RN}_mix
  # 1) 生成 N 张 FLUX 合成
  if [ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -lt $((N*8/10)) ]; then
    gpu_wait; echo "[curve] $RN 生成 $N 张 FLUX合成 $(date +%H:%M)"
    cd /media/csudxy504/zl/DiffSynth-Studio
    $ZENV $ROOT/scripts/gen_fewshot_flux.py $N "$SYN" 2>&1 | grep -aE "FEWSHOT-FLUX-DONE|/$N|loaded|Error"
    cd $ROOT
  fi
  # 2) 组装 real + FLUX synth
  for sp in train hold test; do mkdir -p $DS/$sp/images $DS/$sp/targets; done
  ln -sf $G/train/images/* $DS/train/images/ 2>/dev/null; ln -sf $G/train/targets/* $DS/train/targets/ 2>/dev/null
  cp $SYN/images/* $DS/train/images/ 2>/dev/null; cp $SYN/targets/* $DS/train/targets/ 2>/dev/null
  ln -sf $G/hold/images/* $DS/hold/images/ 2>/dev/null; ln -sf $G/hold/targets/* $DS/hold/targets/ 2>/dev/null
  ln -sf $G/test/images/* $DS/test/images/ 2>/dev/null; ln -sf $G/test/targets/* $DS/test/targets/ 2>/dev/null
  echo "[curve] $RN mix: train=$(ls $DS/train/images/*_post_disaster.png 2>/dev/null|wc -l)"
  # 3) FLUX 3 seed
  for s in 42 43 44; do
    grep -q "^${RN%pct},flux,$s," "$RES" && continue
    gpu_wait; rm -f $ROOT/xView2_*_valid_indices_*.npy; rm -rf output/stage3/curve_${RN}_s${s}
    echo "[curve] $RN flux seed$s $(date +%H:%M)"
    $IENV stages/stage3_changeos/train.py --config_path "$CFG" --train_dataset_dir "$DS/train" --val_dataset_dir "$DS/hold" \
      --model_dir "output/stage3/curve_${RN}_s${s}" --trainer th_ddp --mixed_precision fp16 --seed $s \
      --milestones 30000 --eval_epoch_interval 20 --eval_inference_mode object --init_source imagenet \
      --master_port $((29850+RANDOM%50)) --project_root "$ROOT" > logs/curve_${RN}_s${s}.log 2>&1
    o=$(grep -ai "best scores" logs/curve_${RN}_s${s}.log|tail -1|grep -aoE "0\.[0-9]+"|head -1)
    echo "${RN%pct},flux,$s,$o" >> "$RES"; echo "[curve] $RN flux seed$s: $o"
  done
}
run_ratio 5pct  xview2_G2_real_5pct  457
run_ratio 10pct xview2_G3_real_10pct 917

echo ""; echo "===== 增益 vs 数据量曲线(FLUX synth) ====="
$IENV - <<PY
import csv,statistics as st
rows=list(csv.DictReader(open("$RES")))
real={"1":0.271,"5":None,"10":None}
# real-only锚从已有log(n=1)
import glob,re
for lg,rt in [("logs/stage3_G2_real_5pct*.log","5"),("logs/stage3_G3_real_10pct*.log","10")]:
    fs=glob.glob(lg)
    if fs:
        m=re.findall(r"best scores: (0\.[0-9]+)",open(fs[0]).read())
        if m: real[rt]=float(m[-1])
for rt in ["1","5","10"]:
    fv=[float(r["overall"]) for r in rows if r["ratio"]==rt and r["arm"]=="flux"]
    if fv:
        r0=real.get(rt); g=f"+{st.mean(fv)-r0:.3f}" if r0 else "?"
        print(f"  {rt}%: real-only={r0} | FLUX={st.mean(fv):.4f}±{st.pstdev(fv):.4f}(n={len(fv)}) | 增益={g}")
print("  判读: 增益随真实数据量单调衰减(健康) vs 某处转负(病态/合成有毒)")
PY
echo "CURVE-DONE"
