#!/usr/bin/env bash
# few-shot 存在性判别: FLUX融合合成能否在1% few-shot给正增益(> real-only 0.271)。
# 用同一 launcher(锁死config/val/init) 保证口径匹配 real-only(0.271)/旧合成(0.306)。
# 预注册: FLUX>0.271=这条路存在→扩展; ≈/<0.271=合成在本管线无益→转负结果写作。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage/bin/python
G1=$ROOT/data_store/stage3/xview2_G1_real_1pct
DSDIR=$ROOT/data_store/stage3/fewshot_flux_g1
SYN=$DSDIR/synth_flux
gpu_wait(){ for i in $(seq 1 720); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
cd $ROOT

# 1) 生成 89 FLUX融合合成(1:1, 同hq89协议)
if [ $(ls $SYN/images/*_post_disaster.png 2>/dev/null|wc -l) -lt 80 ]; then
  gpu_wait; echo "[fs] 生成 FLUX few-shot 合成 $(date +%H:%M)"
  cd /media/csudxy504/zl/DiffSynth-Studio
  $ZENV $ROOT/scripts/gen_fewshot_flux.py 89 2>&1 | grep -aE "FEWSHOT-FLUX-DONE|loaded|事件|/89"
  cd $ROOT
fi

# 2) 组装 fewshot_flux_g1 = 89 real(软链) + 89 FLUX synth; hold/test 软链 G1(同val)
for sp in train hold test; do mkdir -p $DSDIR/$sp/images $DSDIR/$sp/targets; done
ln -sf $G1/train/images/* $DSDIR/train/images/ 2>/dev/null; ln -sf $G1/train/targets/* $DSDIR/train/targets/ 2>/dev/null
cp $SYN/images/* $DSDIR/train/images/ 2>/dev/null; cp $SYN/targets/* $DSDIR/train/targets/ 2>/dev/null
ln -sf $G1/hold/images/* $DSDIR/hold/images/ 2>/dev/null; ln -sf $G1/hold/targets/* $DSDIR/hold/targets/ 2>/dev/null
ln -sf $G1/test/images/* $DSDIR/test/images/ 2>/dev/null; ln -sf $G1/test/targets/* $DSDIR/test/targets/ 2>/dev/null
echo "[fs] fewshot_flux_g1: train=$(ls $DSDIR/train/images/*_post_disaster.png 2>/dev/null|wc -l)(应178) hold=$(ls $DSDIR/hold/images/*_post_disaster.png 2>/dev/null|wc -l)"

# 3) 同 launcher 训练(锁死config/val/init) —— 与 0.271/0.306 同口径
gpu_wait; rm -f $ROOT/xView2_*_valid_indices_*.npy
echo "[fs] 训练 fewshot_flux_g1 $(date +%H:%M)"
bash scripts/launch_changeos_exp.sh fewshot_flux_g1 fewshot_flux_g1 29760
# launcher 后台nohup; 等它出 best scores
for i in $(seq 1 300); do grep -aq "best scores" logs/stage3_fewshot_flux_g1.log 2>/dev/null && sleep 30 && break; sleep 60; done

# 4) 对锚
FLUX=$(grep -ai "best scores" logs/stage3_fewshot_flux_g1.log 2>/dev/null|tail -1|grep -aoE "0\.[0-9]+"|head -1)
echo ""; echo "===== few-shot 1% 存在性判别 ====="
echo "  real-only(G1)      : 0.271"
echo "  +旧合成(G1p_hq89)  : 0.306"
echo "  +FLUX融合合成      : ${FLUX:-?}"
$ZENV - <<PY
f="${FLUX:-0}"; f=float(f) if f and f!="?" else 0
print(f"  [判据] FLUX={f:.4f} vs real-only 0.271")
if f>0.29:   print("  → 存在(明显>0.271且逼近旧合成): FLUX合成在few-shot给正增益, 路存在 → 扩全G系列+3seed")
elif f>0.271:print("  → 弱正(>0.271但未及0.306): 有增益但弱, 加seed确认再定")
else:        print("  → 不存在(≤0.271): 合成在本管线无正增益, 转负结果写作(省3-4天)")
PY
echo "FEWSHOT-EXIST-DONE"
