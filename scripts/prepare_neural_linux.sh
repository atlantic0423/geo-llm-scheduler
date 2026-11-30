#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export PYTHON="${PYTHON:-/workspace/envs/wangchong_train/bin/python}"
export PYTHONPATH="$root/vendor:$root/src:$root/build/neural_timing"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
sha256sum -c --quiet SHA256SUMS
bash scripts/build_neural_timing.sh
"$PYTHON" -B scripts/audit_neural_timing.py --dev public --out preflight_exact
"$PYTHON" -B scripts/validate_neural_step2a.py --dev public --out preflight_exact
"$PYTHON" -B scripts/smoke_neural_patch.py --dev public/dev_30 --out preflight_linux_3090.json --remote --cpp-workers 8
