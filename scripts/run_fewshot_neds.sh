#!/usr/bin/env bash
# NeDS few-shot 锚(paper-grade, 匹配FLUX同源瓦片+同命令, 3seed): 做实"FLUX超NeDS"。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
G1=$ROOT/data_store/stage3/xview2_G1_real_1pct
SYN=$ROOT/data_store/stage3/fewshot_flux_g1/synth_neds
DS=$ROOT/data_store/stage3/fewshot_neds_g1
RES=$ROOT/logs/fewshot_neds_results.csv
gpu_wait(){ for i in $(seq 1 720); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|grep -oE "[0-9]+"|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
cd $ROOT
# 1) 生成 89 NeDS 合成
if [ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -lt 80 ]; then
  gpu_wait; echo "[neds] 生成 NeDS few-shot 合成 $(date +%H:%M)"
  $IENV $ROOT/scripts/gen_fewshot_neds.py 89 2>&1 | grep -aE "FEWSHOT-NEDS-DONE|事件|/89|Error|Traceback"
fi
[ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -ge 80 ] || { echo "[neds] 生成不足, 终止"; exit 1; }
# 2) 组装 fewshot_neds_g1 = 89 real + 89 NeDS synth; hold/test 同 G1
for sp in train hold test; do mkdir -p $DS/$sp/images $DS/$sp/targets; done
ln -sf $G1/train/images/* $DS/train/images/ 2>/dev/null; ln -sf $G1/train/targets/* $DS/train/targets/ 2>/dev/null
cp $SYN/images/* $DS/train/images/ 2>/dev/null; cp $SYN/targets/* $DS/train/targets/ 2>/dev/null
ln -sf $G1/hold/images/* $DS/hold/images/ 2>/dev/null; ln -sf $G1/hold/targets/* $DS/hold/targets/ 2>/dev/null
ln -sf $G1/test/images/* $DS/test/images/ 2>/dev/null; ln -sf $G1/test/targets/* $DS/test/targets/ 2>/dev/null
echo "[neds] fewshot_neds_g1: train=$(ls $DS/train/images/*_post_disaster.png 2>/dev/null|wc -l)(应178)"
# 3) 3 seed 训练(同锚命令)
[ -f "$RES" ] || echo "seed,overall" > "$RES"
for s in 42 43 44; do
  grep -q "^$s," "$RES" && continue
  gpu_wait; rm -f $ROOT/xView2_*_valid_indices_*.npy; rm -rf output/stage3/fewshot_neds_g1_s${s}
  echo "[neds] seed$s 训练 $(date +%H:%M)"
  $IENV stages/stage3_changeos/train.py --config_path "$CFG" --train_dataset_dir "$DS/train" --val_dataset_dir "$DS/hold" \
    --model_dir "output/stage3/fewshot_neds_g1_s${s}" --trainer th_ddp --mixed_precision fp16 --seed $s \
    --milestones 30000 --eval_epoch_interval 20 --eval_inference_mode object --init_source imagenet \
    --master_port $((29820+RANDOM%50)) --project_root "$ROOT" > logs/fewshot_neds_g1_s${s}.log 2>&1
  o=$(grep -ai "best scores" logs/fewshot_neds_g1_s${s}.log|tail -1|grep -aoE "0\.[0-9]+"|head -1)
  echo "$s,$o" >> "$RES"; echo "[neds] seed$s: best=$o"
done
echo ""; echo "===== few-shot 1% 完整对比(paper-grade)====="
$IENV - <<PY
import csv,statistics as st
def ms(p):
    try:
        v=[float(r["overall"]) for r in csv.DictReader(open(p))]
        return f"{st.mean(v):.4f}±{st.pstdev(v):.4f}(n={len(v)})" if v else "?"
    except: return "?"
print(f"  real-only     : 0.271 (n=1锚)")
print(f"  SD-inpaint    : 0.306 (n=1锚)")
print(f"  NeDS合成      : {ms('logs/fewshot_neds_results.csv')}  (8×H100)")
print(f"  FLUX融合合成  : {ms('logs/fewshot_flux_results.csv')}  (单卡)")
PY
echo "FEWSHOT-NEDS-CHAIN-DONE"
