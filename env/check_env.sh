#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

echo "== rocminfo =="
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo | grep -Ei 'Marketing Name|Device Type|gfx' | head -n 30
else
  echo "rocminfo not found"
fi

echo "== python packages =="
"$PYTHON_BIN" - <<'PY'
import importlib.util
import torch, diffusers, transformers, tokenizers, accelerate, peft, timm
import ever
print("torch", torch.__version__)
print("hip", getattr(torch.version, "hip", None))
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("accelerate", accelerate.__version__)
print("peft", peft.__version__)
print("timm", timm.__version__)
print("ever", getattr(ever, "__version__", "unknown"))
print("lpips_installed", bool(importlib.util.find_spec("lpips")))
print("torchmetrics_installed", bool(importlib.util.find_spec("torchmetrics")))
print("torch_fidelity_installed", bool(importlib.util.find_spec("torch_fidelity")))
PY
