#!/usr/bin/env bash
# 一条命令对任意 checkpoint 跑选型三件套。用法: run_mask_select.sh <ckpt.pt> <pakistan|turkey> [tag] [LIM]
# 产出: 生成图(xView2) + 服从性F1_dam(a) + 布局护栏F1_loc(b) + minor抽查crop(c) + 选型行json
set -uo pipefail
CKPT="$1"; DOMAIN="$2"; TAG="${3:-$(basename $CKPT .pt)_$DOMAIN}"; LIM="${4:-100000}"
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ENV=/media/csudxy504/zl/conda_envs/zimage
cd /media/csudxy504/zl/DiffSynth-Studio

case "$DOMAIN" in
  pakistan) SRC="$ROOT/data_store/stage3/fewshot/PAKISTAN-FLOODING/synth_neds"; PROMPT="aerial satellite image of Pakistan after a flood";;
  turkey)   SRC="$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY/synth_neds";  PROMPT="aerial satellite image of Turkey after an earthquake";;
  *) echo "未知域 $DOMAIN"; exit 1;;
esac
GEN="$ROOT/data_store/stage3/select_gen/${TAG}"

echo "=== [1/2] batch 生成 ($TAG) ==="
$ENV/bin/python $ROOT/scripts/flux2_mask_gen.py "$CKPT" batch "$SRC" "$GEN" "$LIM" "$PROMPT" || { echo "生成失败"; exit 1; }

echo "=== [2/2] 选型三件套 ($TAG) ==="
$ENV/bin/python $ROOT/scripts/flux2_mask_select.py "$GEN" "$TAG"
echo "=== DONE: $TAG ==="
