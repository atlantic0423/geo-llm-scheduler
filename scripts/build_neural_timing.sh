#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
: "${CXX:=g++}"
export CXX
"${PYTHON:-python3.12}" -B scripts/build_neural_timing.py build_ext \
  --build-lib "$root/build/neural_timing" --build-temp "$root/build/neural_timing/temp"
