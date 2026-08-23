#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/DiffSynth-Studio
ZENV=/media/csudxy504/zl/conda_envs/zimage
IENV=/media/csudxy504/zl/conda_envs/inpainting
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
CK=$ROOT/models/train/flux2_tier3_cont
LIM=40
# cont step -> 有效步 (16390 + cont)
declare -A MAP=( [4000]=20390 [8000]=24390 [9834]=26224 )
for cs in 4000 8000 9834; do
  eff=${MAP[$cs]}; ckpt=$CK/step-$cs.safetensors
  [ -f "$ckpt" ] || continue
  echo "=== [$(date +%H:%M:%S)] 生成 step-$eff (cont-$cs) ==="
  $ZENV/bin/python $ROOT/scripts/flux2_tier3_gen.py "step-$eff" "$ckpt" $LIM 2>&1 | grep -vE "Loading|Fetching|%\|" | tail -2
done
echo "=== [$(date +%H:%M:%S)] 重跑 LPIPS+FID+IS+KID(含全部checkpoint) ==="
$IENV/bin/python $ROOT/scripts/flux2_tier3_eval.py 2>&1 | grep -vE "%\|" | tail -40
echo "=== [$(date +%H:%M:%S)] CONT-EVAL-ALLDONE ==="
