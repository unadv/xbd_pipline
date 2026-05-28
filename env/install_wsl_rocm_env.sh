#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN="python3.10"
  else
    PYTHON_BIN="python3"
  fi
fi
VENV_DIR="${VENV_DIR:-.venv}"

"$PYTHON_BIN" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install --index-url https://download.pytorch.org/whl/rocm7.1 torch torchvision torchaudio
python -m pip install -r env/requirements.lock.txt

TORCH_LIB_DIR="$("$VENV_DIR/bin/python" - <<'PY'
from pathlib import Path
import torch
print((Path(torch.__file__).resolve().parent / "lib").as_posix())
PY
)"
rm -f "$TORCH_LIB_DIR/libhsa-runtime64.so"
ln -s /opt/rocm/lib/libhsa-runtime64.so "$TORCH_LIB_DIR/libhsa-runtime64.so"

if [[ ! -f env/accelerate_config_rocm.yaml ]]; then
  accelerate config default
fi

echo "env install done: $PROJECT_ROOT/$VENV_DIR"
