#!/usr/bin/env bash
# 建 flux2 专用 env + 等模型下完 + 装依赖 + 探测 FLUX.2 inpaint 管线。
# 全程写 logs/flux2_env_setup.log,不碰 inpainting 现有环境。
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
LOG=logs/flux2_env_setup.log
CONDA=/home/csudxy504/miniconda3/bin/conda
ENVDIR=/media/csudxy504/zl/conda_envs/flux2
exec > >(tee -a "$LOG") 2>&1
echo "===== [$(date +%H:%M:%S)] setup 开始 ====="

# 1) 建 env(conda 渠道,与 HF 下载基本不互抢)
if [ ! -x "$ENVDIR/bin/python" ]; then
  echo ">>> 创建 conda env: $ENVDIR (python 3.11)"
  "$CONDA" create -y -p "$ENVDIR" python=3.11
else
  echo ">>> env 已存在,跳过创建"
fi
PY="$ENVDIR/bin/python"

# 2) 等模型下载结束(避免带宽互抢)
echo ">>> 等 FLUX.2 模型下载结束..."
while pgrep -f "hf download black-forest-labs/FLUX.2-klein-4B" >/dev/null; do sleep 30; done
echo ">>> 模型下载进程已结束,目录大小: $(du -sh weights/base/flux2-klein-4b 2>/dev/null | cut -f1)"

# 3) 装依赖(torch cu121 对齐系统;diffusers/transformers 取新版)
echo ">>> pip 安装 torch cu121 ..."
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
echo ">>> pip 安装 diffusers/transformers/配套 ..."
"$PY" -m pip install "transformers>=4.49" accelerate safetensors sentencepiece protobuf pillow scipy numpy einops
# FLUX.2 很新:先装最新 release,若无 Flux2 再退 git main
"$PY" -m pip install "diffusers>=0.36" || true

# 4) 探测 FLUX.2 管线
echo ">>> 探测 diffusers FLUX.2 管线 ..."
"$PY" - <<'PY'
import diffusers
print("diffusers", diffusers.__version__)
flux2 = [n for n in dir(diffusers) if "Flux2" in n]
print("Flux2 类:", flux2)
for n in ["Flux2Pipeline","Flux2InpaintPipeline","Flux2FillPipeline","Flux2Img2ImgPipeline","Flux2KontextPipeline"]:
    print(f"  {n}:", hasattr(diffusers, n))
PY
echo "===== [$(date +%H:%M:%S)] setup 结束 ====="
