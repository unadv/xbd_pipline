#!/bin/bash
set -euo pipefail

module purge || true
module load anaconda3/2024

source "$(dirname "$(which conda)")/../etc/profile.d/conda.sh"

conda create -y -n xbd python=3.10
conda activate xbd

python -m pip install -U pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple

# CUDA 12.1 wheels run on the cluster's 545 driver and CUDA 12.3-capable nodes.
python -m pip install \
  torch torchvision --index-url https://download.pytorch.org/whl/cu121

python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  accelerate diffusers transformers peft safetensors \
  numpy pandas pillow opencv-python tqdm pyyaml tensorboard \
  scikit-image scipy matplotlib einops lpips torchmetrics clean-fid \
  datasets huggingface-hub

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
PY
