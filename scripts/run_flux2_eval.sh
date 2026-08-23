#!/usr/bin/env bash
# 训练完后跑:baseline + 各epoch 从融合条件生成灾后 → FID + loss + 样例四联
set -uo pipefail
cd /media/csudxy504/zl/DiffSynth-Studio
ENV=/media/csudxy504/zl/conda_envs/zimage
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
OUT=$ROOT/models/train/flux2_bda_overnight
N=${1:-100}

$ENV/bin/pip install --quiet pytorch-fid matplotlib 2>&1 | tail -1

echo "=== [$(date +%H:%M:%S)] 生成 baseline(无LoRA)==="
$ENV/bin/python $ROOT/scripts/flux2_gen.py baseline none $N 2>&1 | grep -vE "Loading|Fetching|%\|" | tail -3
for e in 0 1 2; do
  ck=$OUT/epoch-$e.safetensors
  if [ -f "$ck" ]; then
    echo "=== [$(date +%H:%M:%S)] 生成 epoch$e ==="
    $ENV/bin/python $ROOT/scripts/flux2_gen.py epoch$e "$ck" $N 2>&1 | grep -vE "Loading|Fetching|%\|" | tail -3
  fi
done

echo "=== [$(date +%H:%M:%S)] FID + loss + 画图 ==="
$ENV/bin/python $ROOT/scripts/flux2_metrics_plot.py 2>&1 | grep -vE "%\|" | tail -30
echo "=== [$(date +%H:%M:%S)] FLUX2-EVAL-ALLDONE ==="
