#!/usr/bin/env bash
# Split稳健性: 2新split(B/C)×两臂(real-only/FLUX-mix), seed42同锚命令。判"10%转负"是否扛得住换real抽样。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
RES=$ROOT/logs/split_robust_results.csv
gpu_wait(){ for i in $(seq 1 900); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|grep -oE "[0-9]+"|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
cd $ROOT
[ -f "$RES" ] || echo "split,arm,seed,overall" > "$RES"
run(){ local SP="$1" ARM="$2" DS="$3"
  grep -q "^$SP,$ARM," "$RES" && { echo "[skip] $SP/$ARM 已完成"; return; }
  gpu_wait; rm -f $ROOT/xView2_*_valid_indices_*.npy; rm -rf output/stage3/sr_${SP}_${ARM}
  echo "[sr] $SP/$ARM seed42 $(date +%H:%M)"
  $IENV stages/stage3_changeos/train.py --config_path "$CFG" --train_dataset_dir "$ROOT/data_store/stage3/split_robust/$DS/train" \
    --val_dataset_dir "$ROOT/data_store/stage3/split_robust/$DS/hold" --model_dir "output/stage3/sr_${SP}_${ARM}" \
    --trainer th_ddp --mixed_precision fp16 --seed 42 --milestones 30000 --eval_epoch_interval 20 \
    --eval_inference_mode object --init_source imagenet --master_port $((29910+RANDOM%50)) --project_root "$ROOT" \
    > logs/sr_${SP}_${ARM}.log 2>&1
  o=$(grep -ai "best scores" logs/sr_${SP}_${ARM}.log|tail -1|grep -aoE "0\.[0-9]+"|head -1)
  echo "$SP,$ARM,42,$o" >> "$RES"; echo "[sr] $SP/$ARM: $o"
}
run splitB real real_splitB
run splitB flux mix_splitB
run splitC real real_splitC
run splitC flux mix_splitC

echo ""; echo "===== Split稳健性: 10%转负是否扛得住换real抽样 ====="
$IENV - <<PY
import csv
rows={ (r["split"],r["arm"]):float(r["overall"]) for r in csv.DictReader(open("$RES")) }
# splitA = 原曲线10%三seed均值
A_real, A_flux = 0.598, 0.541
print(f"  splitA(原,3seed): real 0.598 | flux 0.541 | 增益 {A_flux-A_real:+.3f}")
for sp in ["splitB","splitC"]:
    r=rows.get((sp,"real")); f=rows.get((sp,"flux"))
    if r and f: print(f"  {sp}(seed42): real {r:.3f} | flux {f:.3f} | 增益 {f-r:+.3f}")
gains=[A_flux-A_real]+[rows[(sp,"flux")]-rows[(sp,"real")] for sp in ["splitB","splitC"] if (sp,"real") in rows and (sp,"flux") in rows]
if len(gains)==3:
    allneg=all(g<0 for g in gains)
    print(f"  三split增益: {['%+.3f'%g for g in gains]}")
    print(f"  判读: {'★全负→转负稳健, 主线可写转负' if allneg else '⚠有非负→转负不稳, 主线收缩为(1%大增益+衰减), 去掉转负'}")
PY
echo "SPLIT-ROBUST-DONE"
