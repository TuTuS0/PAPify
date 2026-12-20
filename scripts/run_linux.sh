#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Detect compute backend (CUDA / Apple MPS / CPU)
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  echo "[PAPify] CUDA GPU detected: ${GPU_INFO:-NVIDIA GPU}"
elif [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  echo "[PAPify] Apple Silicon (MPS) detected."
else
  echo "[PAPify] No GPU detected. Falling back to CPU mode."
fi

VENV_DIR=".venv"
VENV_PY="${VENV_DIR}/bin/python"

if command -v uv >/dev/null 2>&1; then
  HAS_UV=1
else
  HAS_UV=0
fi

if [[ ! -x "${VENV_PY}" ]]; then
  echo "[PAPify] Creating virtual environment in ${VENV_DIR}..."
  if [[ "${HAS_UV}" -eq 1 ]]; then
    uv venv "${VENV_DIR}"
  else
    python3 -m venv "${VENV_DIR}"
  fi
fi

if ! "${VENV_PY}" -c "import papify, gradio" >/dev/null 2>&1; then
  echo "[PAPify] Installing PAPify with Web UI dependencies..."
  if [[ "${HAS_UV}" -eq 1 ]]; then
    uv pip install --python "${VENV_PY}" -e .
  else
    "${VENV_PY}" -m pip install --upgrade pip
    "${VENV_PY}" -m pip install -e .
  fi
fi

echo "[PAPify] Launching Web UI (opening http://127.0.0.1:7860 in your browser)..."
exec "${VENV_PY}" app.py "$@"
