#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python="${PYTHON:-/workspace/envs/wangchong_train/bin/python}"
export PYTHONPATH="$root/vendor${PYTHONPATH:+:$PYTHONPATH}"
readarray -t flags < <("$python" -B -c 'import sysconfig, pybind11; print(sysconfig.get_path("include")); print(pybind11.get_include()); print(sysconfig.get_config_var("EXT_SUFFIX"))')
[[ "${#flags[@]}" -eq 3 && "${flags[2]}" == *.so ]]
mkdir -p build/neural_timing
"${CXX:-g++}" -O2 -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off -pthread \
    -I"${flags[0]}" -I"${flags[1]}" src/geo_llm_scheduler/neural_timing/native.cpp \
    -o "build/neural_timing/_neural_timing${flags[2]}.tmp"
mv -f "build/neural_timing/_neural_timing${flags[2]}.tmp" "build/neural_timing/_neural_timing${flags[2]}"
