#!/usr/bin/env bash
set -euo pipefail
usage() { echo 'Usage: deploy_neural_8gpu.sh prepare PAYLOAD_TAR SCRATCH | preflight SCRATCH CAMPAIGN | calibrate SCRATCH CAMPAIGN | launch SCRATCH CAMPAIGN [--resume]' >&2; exit 2; }
mode="${1:-}"
python="${PYTHON:-/workspace/envs/wangchong_train/bin/python}"
export PYTHON="$python" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$mode" in
  prepare)
    [[ $# == 3 ]] || usage
    payload="$(realpath "$2")"; scratch="$(realpath -m "$3")"
    [[ "$(dirname -- "$scratch")" == /tmp && ! -e "$scratch" ]]
    cd "$(dirname -- "$payload")"
    sha256sum --strict -c "$(basename -- "$payload").sha256"
    mkdir -m 700 -- "$scratch"
    tar --no-same-owner -xzf "$payload" -C "$scratch"
    cd "$scratch"
    sha256sum --strict -c SHA256SUMS
    git init -q .bundle-check
    git -C .bundle-check bundle verify "$scratch/code.bundle"
    git clone -q -b research/neural-timing-amortizer "$scratch/code.bundle" code
    commit="$("$python" -c 'import json; print(json.load(open("PAYLOAD_MANIFEST.json"))["source_commit"])')"
    [[ "$(git -C code rev-parse HEAD)" == "$commit" ]]
    git -C code fsck --no-dangling
    mkdir -p buffers code/vendor
    cp -a vendor/pybind11 code/vendor/
    [[ "$("${CXX:-g++}" -dumpfullversion)" == "9.3.0" ]]
    bash code/scripts/build_neural_timing.sh
    ;;
  preflight|calibrate|launch)
    [[ $# -ge 3 && $# -le 4 ]] || usage
    scratch="$(realpath "$2")"; campaign="$(realpath -m "$3")"
    [[ "$(dirname -- "$scratch")" == /tmp && "$(dirname -- "$campaign")" == /gly/zhouhanyu ]]
    cd "$scratch"
    sha256sum --quiet --strict -c SHA256SUMS
    [[ "$(git -C code rev-parse HEAD)" == "$("$python" -c 'import json; print(json.load(open("PAYLOAD_MANIFEST.json"))["source_commit"])')" ]]
    [[ -z "$(git -C code status --porcelain --untracked-files=no)" ]]
    export PYTHONPATH="$scratch/code/src:$scratch/code/build/neural_timing"
    export TMPDIR="$scratch/buffers"
    if [[ "$mode" == preflight ]]; then
      [[ $# == 3 ]] || usage
      "$python" -B code/scripts/launch_neural_8gpu.py preflight --scratch "$scratch" --campaign "$campaign" | tee preflight_host.json
      cpu="$(lscpu -p=CPU,NODE | awk -F, '$1 !~ /^#/ && $2==0 {print $1; exit}')"
      numactl --physcpubind="$cpu" "$python" -B code/scripts/verify_neural_8gpu_linux.py "$scratch"
      sha256sum PAYLOAD_MANIFEST.json >preflight.ok
    elif [[ "$mode" == calibrate ]]; then
      [[ $# == 3 ]] || usage
      sha256sum --strict -c preflight.ok
      "$python" -B code/scripts/launch_neural_8gpu.py calibrate --scratch "$scratch" --campaign "$campaign"
      sha256sum training_plan.json >calibration.ok
    else
      sha256sum --strict -c preflight.ok
      sha256sum --strict -c calibration.ok
      extra=()
      if [[ $# == 4 ]]; then [[ "$4" == --resume ]] || usage; extra=(--resume); fi
      exec "$python" -B code/scripts/launch_neural_8gpu.py launch --scratch "$scratch" --campaign "$campaign" "${extra[@]}"
    fi
    ;;
  *) usage ;;
esac
