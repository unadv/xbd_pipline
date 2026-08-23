#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/DiffSynth-Studio
ZENV=/media/csudxy504/zl/conda_envs/zimage
IENV=/media/csudxy504/zl/conda_envs/inpainting
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
CKDIR=$ROOT/models/train/flux2_tier3
LIM=40
$IENV/bin/pip install --quiet torch-fidelity lpips 2>&1 | tail -1
echo "=== [$(date +%H:%M:%S)] 生成 baseline ==="
$ZENV/bin/python $ROOT/scripts/flux2_tier3_gen.py baseline none $LIM 2>&1 | grep -vE "Loading|Fetching|%\|" | tail -2
for s in 2000 6000 10000 14000 16390; do
  ck=$CKDIR/step-$s.safetensors
  [ -f "$ck" ] || continue
  echo "=== [$(date +%H:%M:%S)] 生成 step-$s ==="
  $ZENV/bin/python $ROOT/scripts/flux2_tier3_gen.py "step-$s" "$ck" $LIM 2>&1 | grep -vE "Loading|Fetching|%\|" | tail -2
done
echo "=== [$(date +%H:%M:%S)] LPIPS+FID+IS+KID+loss 评测 ==="
$IENV/bin/python $ROOT/scripts/flux2_tier3_eval.py 2>&1 | grep -vE "%\|" | tail -40
echo "=== [$(date +%H:%M:%S)] TIER3-EVAL-ALLDONE ==="
