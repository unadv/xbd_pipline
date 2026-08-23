#!/usr/bin/env bash
# 升级 flux2 env 的 torch(2.4.1→2.6.0 cu124)修复 FLUX.2 VAE 自定义算子,
# 然后端到端加载 Flux2KleinInpaintPipeline + 本地权重,确认能跑通。
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
LOG=logs/flux2_torch_fix.log
PY=/media/csudxy504/zl/conda_envs/flux2/bin/python
exec > >(tee -a "$LOG") 2>&1
echo "===== [$(date +%H:%M:%S)] torch 升级开始 ====="
"$PY" -m pip install --no-cache-dir \
  torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
echo ">>> 升级后版本:"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())"

echo ">>> 探测 import ..."
"$PY" - <<'PY'
import diffusers
print("diffusers", diffusers.__version__)
from diffusers import Flux2KleinInpaintPipeline
print("Flux2KleinInpaintPipeline import OK")
PY

echo ">>> 端到端加载本地权重(仅加载,不生成)..."
"$PY" - <<'PY'
import torch, traceback
from diffusers import Flux2KleinInpaintPipeline
try:
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        "weights/base/flux2-klein-4b", torch_dtype=torch.bfloat16)
    print(">>> 加载成功. components:", list(pipe.components.keys()))
    print(">>> call 签名参数:", [p for p in __import__('inspect').signature(pipe.__call__).parameters])
except Exception as e:
    print(">>> 加载失败:", repr(e)); traceback.print_exc()
PY
echo "===== [$(date +%H:%M:%S)] 结束 ====="
