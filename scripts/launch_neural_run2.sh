#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
export PYTHON="${PYTHON:-/workspace/envs/wangchong_train/bin/python}"
export PYTHONPATH="$PWD/vendor:$PWD/src:$PWD/build/neural_timing"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cmd=( "$PYTHON" -B scripts/train_neural_run2.py --data data --teacher run2_config --cpp-workers 8 )
timestamp() { date -u +%FT%TZ; }

case "${1:-}" in
  preflight)
    sha256sum --quiet -c SHA256SUMS
    bash scripts/build_neural_timing.sh
    "$PYTHON" -B scripts/audit_neural_timing.py --dev public --out preflight_exact
    "$PYTHON" -B scripts/prepare_neural_run2.py --data data --out preflight_calibration --calibrate-only
    cmp preflight_calibration/run2_calibration.json run2_config/run2_calibration.json || "$PYTHON" -B scripts/run2_audit.py calibration
    mkdir -p preflight0 preflight1 preflight_resume
    CUDA_VISIBLE_DEVICES=0 "${cmd[@]}" --pilot --arm BC_WARMSTART_RL --out preflight0 >preflight0/stdout 2>preflight0/stderr &
    pilot0=$!
    (
      export CUDA_VISIBLE_DEVICES=1
      "${cmd[@]}" --pilot --arm PURE_RL --out preflight1
      "${cmd[@]}" --pilot --arm PURE_RL --out preflight_resume --pilot-exit-step 2
      "${cmd[@]}" --pilot --arm PURE_RL --out preflight_resume --resume
    ) >preflight1/stdout 2>preflight1/stderr &
    pilot1=$!
    wait "$pilot0"
    wait "$pilot1"
    "$PYTHON" -B scripts/run2_audit.py preflight
    ;;
  worker)
    gpu="$2"; arm="$3"; out="$4"
    export CUDA_VISIBLE_DEVICES="$gpu"
    trap 'rc=$?; printf "{\"exit_code\":%s,\"ended_utc\":\"%s\"}\n" "$rc" "$(timestamp)" >"$out/worker_exit.tmp"; mv "$out/worker_exit.tmp" "$out/worker_exit.json"' EXIT
    "${cmd[@]}" --out "$out" --arm "$arm" "${@:5}"
    for checkpoint in best_200 bc_end; do
      if [[ -f "$out/$checkpoint.pt" ]]; then
        "$PYTHON" -B scripts/eval_neural_timing_mvp.py \
          --checkpoint "$out/$checkpoint.pt" --dev public/dev_30 \
          --skeletons public/dev30_eval_skeletons.json --out "$out/mvp_$checkpoint" --device cuda:0
      fi
    done
    ;;
  launch)
    mkdir -p run_gpu0_bc_rl run_gpu1_pure_rl
    exec 8>launch.lock
    flock -n 8
    [[ -s run2_preflight.json && ! -e run_gpu0_bc_rl/train.pid && ! -e run_gpu1_pure_rl/train.pid ]]
    "$PYTHON" -B -c 'import json;assert json.load(open("run2_preflight.json"))["status"]=="PASS"'
    active="$(nvidia-smi --id=0,1 --query-compute-apps=pid --format=csv,noheader,nounits)"
    [[ -z "$active" ]]
    read -r -a used <<<"$(nvidia-smi --id=0,1 --query-gpu=memory.used --format=csv,noheader,nounits | xargs)"
    [[ "${#used[@]}" == 2 && "${used[0]}" -lt 100 && "${used[1]}" -lt 100 ]]
    [[ "$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)" -gt 32000000 ]]
    stamp="$(timestamp)"
    nohup bash scripts/launch_neural_run2.sh worker 0 BC_WARMSTART_RL run_gpu0_bc_rl \
      </dev/null >run_gpu0_bc_rl/train.stdout 2>run_gpu0_bc_rl/train.stderr 8>&- &
    pid0=$!
    nohup bash scripts/launch_neural_run2.sh worker 1 PURE_RL run_gpu1_pure_rl \
      </dev/null >run_gpu1_pure_rl/train.stdout 2>run_gpu1_pure_rl/train.stderr 8>&- &
    pid1=$!
    printf '%s\n' "$pid0" >run_gpu0_bc_rl/train.pid
    printf '%s\n' "$pid1" >run_gpu1_pure_rl/train.pid
    "$PYTHON" -B scripts/run2_audit.py launch "$stamp" "$pid0" "$pid1"
    ;;
  *) echo 'Use preflight, launch, or worker.' >&2; exit 2 ;;
esac
