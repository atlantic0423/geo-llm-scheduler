#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export PYTHON="${PYTHON:-/workspace/envs/wangchong_train/bin/python}"
export PYTHONPATH="$root/vendor:$root/src:$root/build/neural_timing"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$root/run"
preflight="$root/preflight_linux_3090.json"
mkdir -p "$out"
if [[ "${1:-}" == --worker ]]; then
    plan="$2"
    resume=()
    if [[ "${3:-}" == --resume ]]; then resume=(--resume); fi
    trap 'code=$?; printf "{\"exit_code\":%s}\n" "$code" >"$out/worker_exit.json.tmp"; mv "$out/worker_exit.json.tmp" "$out/worker_exit.json"' EXIT
    "$PYTHON" -B scripts/train_neural_timing.py --data data --out "$out" --device cuda:0 \
        --curriculum "$plan" --batch-size 8 --microbatch 4 --lr 0.0003 --preferences 4 \
        --trajectories 8 --cpp-workers 8 --eval-every 1 --save-every-steps 100 \
        --seed 2026113003 --confirm-formal-training "${resume[@]}"
    "$PYTHON" -B scripts/eval_neural_timing_mvp.py --checkpoint "$out/best_200.pt" \
        --dev public/dev_30 --skeletons public/dev30_eval_skeletons.json --out "$out/mvp" --device cuda:0
    cp "$out/mvp/mvp_metrics.json" "$out/mvp_eval_summary.json.tmp"
    mv "$out/mvp_eval_summary.json.tmp" "$out/mvp_eval_summary.json"
    exit 0
fi
exec 8>"$out/launch.lock"
flock -n 8
resume_arg="${1:-}"
[[ -z "$resume_arg" || "$resume_arg" == --resume ]]
if [[ "$resume_arg" != --resume && -f "$out/latest.pt" ]]; then
    echo 'Existing run requires --resume' >&2
    exit 2
fi
if [[ -f "$out/train.pid" ]] && kill -0 "$(cat "$out/train.pid")" 2>/dev/null; then
    echo 'The recorded worker is still running' >&2
    exit 2
fi
gpu="$(nvidia-smi -i 0 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits)"
awk -F, '$1 ~ /RTX 3090/ && $2 + 0 <= 512 && $3 + 0 == 0 {ok=1} END {exit !ok}' <<< "$gpu"
awk '$1=="MemAvailable:" && $2>=32*1024*1024 {ok=1} END {exit !ok}' /proc/meminfo
plan="$("$PYTHON" -B -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="PASS"; print(x["recommended"]["curriculum"])' "$preflight")"
nohup bash scripts/launch_server_train.sh --worker "$plan" "$resume_arg" \
    </dev/null >>"$out/train.stdout" 2>>"$out/train.stderr" 8>&- &
pid=$!
printf '%s\n' "$pid" >"$out/train.pid.tmp"
mv "$out/train.pid.tmp" "$out/train.pid"
"$PYTHON" -B - "$out" "$pid" "$plan" <<'PY'
import hashlib,json,sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
out,pid,plan=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
preflight=json.loads(Path("preflight_linux_3090.json").read_bytes())
manifest=json.loads(Path("BUNDLE_MANIFEST.json").read_bytes())
now=datetime.now(timezone.utc)
data=dict(pid=pid,device=0,curriculum=plan,cpp_workers=8,batch_size=8,microbatch=4,
          learning_rate=0.0003,preferences=4,trajectories=8,seed=2026113003,eval_every=1,
          save_every_steps=100,started_utc=now.isoformat(),source_commit=manifest["source_commit"],
          training_eta_utc=(now+timedelta(seconds=preflight["recommended"]["training_eta_seconds"])).isoformat(),
          native_sha256=preflight["native_sha256"],
          train_index_sha256=hashlib.sha256(Path("data/train_index.json").read_bytes()).hexdigest(),
          launcher_sha256=hashlib.sha256(Path("scripts/launch_server_train.sh").read_bytes()).hexdigest(),
          entrypoint="bash scripts/launch_server_train.sh")
tmp=out/"launch_meta.json.tmp"
tmp.write_text(json.dumps(data,indent=2))
tmp.replace(out/"launch_meta.json")
print(json.dumps(data))
PY
