#!/usr/bin/env bash
# Create the project venv pinned to the Codabench worker image.
#
#   scripts/setup_env.sh cpu         # local box, no GPU          -> .venv
#   scripts/setup_env.sh gpu         # GPU box (auto: cu130 if driver >= 580, else cu126)
#   scripts/setup_env.sh gpu-cu130   # force CUDA 13.0 wheels (same as the worker image)
#   scripts/setup_env.sh gpu-cu126   # force CUDA 12.6 wheels (older drivers)
#
# Every flavour installs torch 2.14.1 + the image's exact package versions
# (pyproject.toml constraint-dependencies, generated from
# env/worker-image-v3.freeze.txt). Set UV_PROJECT_ENVIRONMENT to keep several
# venvs side by side (e.g. UV_PROJECT_ENVIRONMENT=.venv-gpu).
set -euo pipefail
cd "$(dirname "$0")/.."

flavour=${1:-cpu}
if [[ $flavour == gpu ]]; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
    if [[ -z $driver ]]; then
        echo "nvidia-smi not found: is this the GPU box?" >&2
        exit 1
    fi
    major=${driver%%.*}
    flavour=$([[ $major -ge 580 ]] && echo gpu-cu130 || echo gpu-cu126)
    echo "NVIDIA driver $driver -> $flavour"
fi

case $flavour in
    cpu) extra=cpu ;;
    gpu-cu130) extra=gpu ;;
    gpu-cu126) extra=gpu-cu126 ;;
    *) echo "unknown flavour: $flavour" >&2; exit 1 ;;
esac

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv sync --frozen --extra "$extra" --group dev
uv run --frozen --extra "$extra" python scripts/check_env.py
