#!/usr/bin/env bash
set -euo pipefail
umask 027
dir=$1
node=$2
cpus=$3
workers=$4
py=$5
peer=$((3-node))
export PYTHONPATH="$dir/repo/src" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$dir/repo"
exec 8>"$dir/node-$node.lock"
flock -n 8
phase=init
trap 'rc=$?; printf "%s %s %s\n" "$phase" "$rc" "$(date +%s)" > "$dir/exit-$node.part"; mv "$dir/exit-$node.part" "$dir/exit-$node"; exit "$rc"' EXIT

campaign() {
    taskset -c "$cpus" "$py" -m geo_llm_scheduler.experiments.stage0b_campaign "$@" \
        --cases-root "$dir/cases" --campaign-dir "$dir/results"
}
barrier() {
    touch "$dir/done-$phase-$node"
    while [[ ! -f "$dir/done-$phase-$peer" ]]; do
        if [[ -f "$dir/exit-$peer" ]]; then
            echo "Peer ended before $phase barrier"
            return 1
        fi
        sleep 3
    done
}
for phase in preflight prefix probe analyze pack; do
    echo "$(date -Is) phase=$phase node=$node workers=$workers"
    case "$phase" in
        preflight)
            campaign preflight --workers "$workers" > "$dir/preflight-$node.part"
            mv "$dir/preflight-$node.part" "$dir/preflight-$node.json"
            ;;
        prefix|probe)
            campaign run --phase "$phase" --shard "$node/2" --workers "$workers"
            ;;
        analyze|pack)
            if [[ "$node" == 1 ]]; then
                campaign "$phase" > "$dir/$phase-summary.json"
            fi
            ;;
    esac
    barrier
    if [[ "$phase" == preflight ]]; then
        "$py" - "$dir" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
a, b = [json.loads((d / f"preflight-{i}.json").read_bytes()) for i in (1, 2)]
assert a["seal"] == b["seal"] and a["initialization"] == b["initialization"]
assert len(a["initialization"]) == 24
assert min(a["disk_free_bytes"], b["disk_free_bytes"]) > 30 * 2**30
PY
    fi
done
