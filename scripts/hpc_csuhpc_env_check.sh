#!/bin/bash
set -euo pipefail

echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Node: $(hostname)"
echo "Workdir: $(pwd)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
date

module purge || true
module load anaconda3/2024
module load CUDA/12.1.0 || module load CUDA/12.3.1 || true

source "$(dirname "$(which conda)")/../etc/profile.d/conda.sh"
conda activate xbd

echo "python: $(which python)"
python --version

echo "nvidia-smi:"
nvidia-smi || true

python - <<'PY'
import importlib
mods = ["torch", "torchvision", "diffusers", "accelerate", "transformers", "peft", "safetensors"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "ok"))
    except Exception as exc:
        print(m, "MISSING", repr(exc))

try:
    import torch
    print("torch.cuda.is_available =", torch.cuda.is_available())
    print("torch.cuda.device_count =", torch.cuda.device_count())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(i, torch.cuda.get_device_name(i))
except Exception as exc:
    print("torch cuda check failed:", repr(exc))
PY
