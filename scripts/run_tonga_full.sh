#!/usr/bin/env bash
# Tonga 火山新事件全链 + source-only 地板
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3

echo "########## [$(date +%H:%M:%S)] Tonga 全流程开始 ##########"
bash scripts/run_p13_event.sh TONGA-VOLCANO 0 2

echo "########## [$(date +%H:%M:%S)] source-only 地板 ##########"
$PY scripts/eval_official_changeos.py \
  --hold_dir data_store/stage3/fewshot/TONGA-VOLCANO/test 2>&1 \
  | grep -E "Overall F1|Localization F1|Damage F1|per-class"

echo "########## [$(date +%H:%M:%S)] 汇总 ##########"
for c in real discrim frozen adapted; do
  echo "$c: $(grep -ai 'best scores' logs/adapt_TONGA-VOLCANO_k10_s0_${c}.log 2>/dev/null|tail -1|grep -aoE '0\.[0-9]+'|head -1)"
done
echo "TONGA-ALLDONE"
