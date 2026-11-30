#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
sha256sum -c SHA256SUMS
python="${PYTHON:-python3.12}"
"$python" -m venv .venv-neural
py="$root/.venv-neural/bin/python"
"$py" -m pip install 'setuptools==75.8.2' 'pybind11==3.0.1' 'numpy==2.2.6' 'PyYAML==6.0.2'
"$py" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
PYTHON="$py" bash scripts/build_neural_timing.sh
export PYTHONPATH="$root/src:$root/build/neural_timing"
"$py" -B scripts/smoke_neural_timing.py --dev public/dev_30 --out preflight_smoke.json --require-cuda
