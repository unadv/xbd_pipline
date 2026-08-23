#!/usr/bin/env bash
# FLUX few-shot 存在性判别(修正口径版): 用与锚(0.271/0.306)完全相同的命令重训 fewshot_flux_g1。
# 锚命令: config r50_512_bs8_iter30k + --milestones 30000 + eval_epoch_interval 20 + init imagenet。
# FLUX ×3 seed(42/43/44) 拿 mean±std, 对 real-only 0.271 / 旧合成 0.306。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
DS=$ROOT/data_store/stage3/fewshot_flux_g1
RES=$ROOT/logs/fewshot_flux_results.csv
gpu_wait(){ for i in $(seq 1 720); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
cd $ROOT
[ -f "$RES" ] || echo "seed,overall" > "$RES"
for s in 42 43 44; do
  grep -q "^$s," "$RES" && continue
  gpu_wait; rm -f $ROOT/xView2_*_valid_indices_*.npy; rm -rf output/stage3/fewshot_flux_g1_s${s}
  echo "[fx] seed$s 训练(匹配锚命令) $(date +%H:%M)"
  $PY stages/stage3_changeos/train.py --config_path "$CFG" \
    --train_dataset_dir "$DS/train" --val_dataset_dir "$DS/hold" \
    --model_dir "output/stage3/fewshot_flux_g1_s${s}" \
    --trainer th_ddp --mixed_precision fp16 --seed $s \
    --milestones 30000 --eval_epoch_interval 20 --eval_inference_mode object \
    --init_source imagenet --master_port $((29770+RANDOM%50)) --project_root "$ROOT" \
    > logs/fewshot_flux_g1_s${s}.log 2>&1
  o=$(grep -ai "best scores" logs/fewshot_flux_g1_s${s}.log|tail -1|grep -aoE "0\.[0-9]+"|head -1)
  echo "$s,$o" >> "$RES"; echo "[fx] seed$s: best=$o"
done
echo ""; echo "===== FLUX few-shot 存在性判别(修正口径, 3seed)====="
$PY - <<PY
import csv,statistics as st
v=[float(r["overall"]) for r in csv.DictReader(open("$RES"))]
m=st.mean(v); s=st.pstdev(v) if len(v)>1 else 0
print(f"  real-only(G1)   : 0.271 (n=1锚)")
print(f"  +旧合成(hq89)   : 0.306 (n=1锚)")
print(f"  +FLUX融合合成   : {m:.4f}±{s:.4f} (n={len(v)})")
if m>0.29:   print("  → 存在: FLUX few-shot正增益, 逼近旧合成 → 扩全G系列")
elif m>0.271+s: print("  → 弱正: >real-only但未及旧合成")
elif m>0.271-s: print("  → 持平: 与real-only在噪声带内, 无明确增益")
else:        print("  → 负: <real-only, 合成有害 → 转负结果写作")
PY
echo "FLUX-FEWSHOT-DONE"
