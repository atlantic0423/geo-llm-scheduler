#!/usr/bin/env bash
# Use a previously transferred checkout and public inputs. This script never fetches
# code, installs dependencies, or contacts a server.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -lt 6 ]]; then
  echo "usage: $0 0|1 DEV CAL OUTPUT CORES EXPECTED_COMMIT [--execute] [--end-to-end]" >&2
  echo "CORES is the space-separated physical CPU list assigned exclusively to this container." >&2
  exit 2
fi
shard=$1 dev=$2 cal=$3 result=$4 cores=$5 expected=$6
shift 6
run=0
end_to_end=0
for flag in "$@"; do
  case $flag in
    --execute) run=1 ;;
    --end-to-end) end_to_end=1 ;;
    *) echo "Unknown argument: $flag" >&2; exit 2 ;;
  esac
done
[[ $shard = 0 || $shard = 1 ]]
[[ $(git rev-parse HEAD) = "$expected" ]]
[[ -z $(git status --porcelain --untracked-files=all) ]]
[[ $(realpath "$dev") != *frozen* ]]
[[ $(realpath -m "$result") != "$(pwd)"/* ]]
read -r -a pins <<< "$cores"
workers=${#pins[@]}
end_seeds=(29101 29102 29103 29104 29105 29106)
if (( workers >= 19 )); then end_seeds+=(29107); fi
# Override only with an explicit frozen seed list, consistently in both shards.
if [[ -n ${I05_END_SEEDS:-} ]]; then read -r -a end_seeds <<< "$I05_END_SEEDS"; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
mkdir -p "$result/shard$shard"
result=$(realpath "$result/shard$shard")
exec 9>"$result/control.lock"
flock -n 9
python -B -c 'import numpy, scipy, yaml; from scipy.optimize import linprog; assert linprog([1.],bounds=[(0.,1.)],method="highs").success'
common=(--dev "$dev" --cal "$cal" --workers "$workers" --cpus "${pins[@]}" --shard "$shard")
python -B -m research.i05.stage1 "${common[@]}" --mode full21 --output "$result/stage1" --preflight > "$result/preflight-stage1.json"
python -B -m research.i05.end_to_end "${common[@]}" --mode full --seeds "${end_seeds[@]}" --output "$result/e2e" --preflight > "$result/preflight-e2e.json"
cat "$result/preflight-stage1.json" "$result/preflight-e2e.json"
if [[ $run = 0 ]]; then exit 0; fi
python -B -m research.i05.contracts --dev "$dev" --output "$result/contract_28.json"
python -B -m research.i05.stage1 "${common[@]}" --mode full21 --output "$result/stage1" --contract-receipt "$result/contract_28.json" | tee "$result/stage1.log"
if [[ $end_to_end = 1 ]]; then
  python -B -m research.i05.end_to_end "${common[@]}" --mode full --seeds "${end_seeds[@]}" --output "$result/e2e" | tee "$result/e2e.log"
fi
