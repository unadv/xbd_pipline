#!/usr/bin/env bash
# real-only 锚 3seed × 1/5/10%(同FLUX曲线命令): 补匹配口径增益曲线 + 锚方差 + 降方差对比。排FLUX曲线后。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
RES=$ROOT/logs/real_anchor_results.csv
gpu_wait(){ for i in $(seq 1 900); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|grep -oE "[0-9]+"|head -1); [ "${f:-0}" -gt 17000 ] && return; sleep 60; done; }
cd $ROOT
echo "[real] 等 FLUX 曲线完成..."; for i in $(seq 1 900); do grep -aq "CURVE-DONE" $ROOT/logs/curve_chain.log 2>/dev/null && break; sleep 120; done
echo "[real] FLUX曲线完成, 跑 real-only 锚 $(date +%H:%M)"
[ -f "$RES" ] || echo "ratio,seed,overall" > "$RES"
run(){ local RT="$1" DS="$2"
  for s in 42 43 44; do
    grep -q "^$RT,$s," "$RES" && continue
    gpu_wait; rm -f $ROOT/xView2_*_valid_indices_*.npy; rm -rf output/stage3/real_${RT}_s${s}
    echo "[real] ${RT}% seed$s $(date +%H:%M)"
    $IENV stages/stage3_changeos/train.py --config_path "$CFG" --train_dataset_dir "$ROOT/data_store/stage3/$DS/train" \
      --val_dataset_dir "$ROOT/data_store/stage3/$DS/hold" --model_dir "output/stage3/real_${RT}_s${s}" \
      --trainer th_ddp --mixed_precision fp16 --seed $s --milestones 30000 --eval_epoch_interval 20 \
      --eval_inference_mode object --init_source imagenet --master_port $((29880+RANDOM%50)) --project_root "$ROOT" \
      > logs/real_${RT}_s${s}.log 2>&1
    o=$(grep -ai "best scores" logs/real_${RT}_s${s}.log|tail -1|grep -aoE "0\.[0-9]+"|head -1)
    echo "$RT,$s,$o" >> "$RES"; echo "[real] ${RT}% seed$s: $o"
  done
}
run 5  xview2_G2_real_5pct
run 1  xview2_G1_real_1pct
run 10 xview2_G3_real_10pct

echo ""; echo "===== 完整增益曲线(匹配口径, 3seed 双臂)====="
$IENV - <<PY
import csv,statistics as st
def load(p,key):
    d={}
    for r in csv.DictReader(open(p)):
        d.setdefault(r[key],[]).append(float(r['overall']))
    return d
flux=load("$ROOT/logs/curve_results.csv","ratio")  # 注: curve用arm列, 需过滤
frows=list(csv.DictReader(open("$ROOT/logs/curve_results.csv")))
real=load("$RES","ratio")
def fm(rt):
    v=[float(r['overall']) for r in frows if r['ratio']==rt and r['arm']=='flux']; return (st.mean(v),st.pstdev(v),len(v)) if v else None
for rt in ['1','5','10']:
    r=real.get(rt); f=fm(rt)
    if r and f:
        rm,rs=st.mean(r),st.pstdev(r)
        print(f"  {rt}%: real {rm:.3f}±{rs:.3f} | FLUX {f[0]:.3f}±{f[1]:.3f} | 增益 {f[0]-rm:+.3f} | 方差 real{rs:.3f}→flux{f[1]:.3f}")
print("  判读: 增益单调衰减=健康; FLUX std<real std=降方差卖点成立")
PY
echo "REAL-ANCHOR-DONE"
