#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

"$PYTHON_BIN" scripts/verify_vendor_repos.py
"$PYTHON_BIN" scripts/check_upstream_integrity.py

echo "vendor integrity checks passed"
