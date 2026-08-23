#!/usr/bin/env bash
# 无人值守:等 pip 装完 → 验证 → 续传 13GB FLUX 权重
cd /media/csudxy504/zl/xbd_pipeline_v4
VENV=/media/csudxy504/zl/flux_venv/bin
log(){ echo "[$(date +%H:%M:%S)] $*"; }

log "等 pip 安装结束..."
while pgrep -f "flux_venv/bin/pip" >/dev/null; do sleep 15; done
log "pip 结束。验证 FluxFillPipeline:"
if $VENV/python -c "from diffusers import FluxFillPipeline" 2>/dev/null; then
  log "✅ FluxFillPipeline OK ($($VENV/python -c 'import diffusers;print(diffusers.__version__)'))"
else
  log "❌ FluxFillPipeline 仍不可用,退出(需人工查 diffusers 版本)"; exit 1
fi

log "续传 13GB FLUX 权重(独占带宽)..."
HF_HUB_DOWNLOAD_TIMEOUT=60 HF_ENDPOINT=https://hf-mirror.com \
$VENV/python - <<'PY'
import os,time
from huggingface_hub import snapshot_download
for a in range(1,20):
    try:
        snapshot_download("diffusers/FLUX.1-Fill-dev-nf4", local_dir="weights/flux_fill_nf4", max_workers=3)
        print("[OK] FLUX weights done"); break
    except Exception as e:
        print("retry",a,type(e).__name__,str(e)[:80]); time.sleep(8)
PY
log "=== 编排完成 ==="
du -sh weights/flux_fill_nf4
