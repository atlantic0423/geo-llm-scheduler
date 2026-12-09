#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
mode="$1"
shift
case "$mode" in
  bootstrap)
    sha256sum -c --quiet SHA256SUMS
    if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
      echo 'This runtime package requires x86-64 Linux.' >&2
      exit 1
    fi
    glibc="$(getconf GNU_LIBC_VERSION | awk '{print $2}')"
    if [[ "$(printf '%s\n' 2.28 "$glibc" | sort -V | head -n1)" != 2.28 ]]; then
      echo "glibc >= 2.28 required; detected $glibc." >&2
      exit 1
    fi
    if [[ "$(df -Pk . | awk 'END {print $4}')" -lt 2097152 ]]; then
      echo 'Reserve at least 2 GiB free for unpacking and installing the runtime.' >&2
      exit 1
    fi
    if [[ ! -x runtime/python/bin/python3 ]]; then
      tar -xzf runtime/cpython-3.12.12+20251014-x86_64-unknown-linux-gnu-install_only.tar.gz -C runtime
    fi
    runtime/python/bin/python3 -m venv .venv
    .venv/bin/python -m pip install --disable-pip-version-check --no-index --only-binary=:all: \
      --find-links wheelhouse -r research/pdcs/requirements-linux-x86_64-py312.txt
    .venv/bin/python -m pip check
    ;;
  preflight)
    sha256sum -c --quiet SHA256SUMS
    exec .venv/bin/python research/pdcs/campaign.py --preflight "$@"
    ;;
  quick)
    exec .venv/bin/python research/pdcs/campaign.py --budget-mode 120s "$@"
    ;;
  1200)
    exec .venv/bin/python research/pdcs/campaign.py --budget-mode default --sizes 100 "$@"
    ;;
  full)
    exec .venv/bin/python research/pdcs/campaign.py --budget-mode default --sizes 50 100 200 "$@"
    ;;
  aggregate)
    exec .venv/bin/python scripts/aggregate_pdcs_campaign.py "$@"
    ;;
  *)
    echo 'Usage: bash scripts/pdcs_server.sh {bootstrap|preflight|quick|1200|full|aggregate} ...' >&2
    exit 2
    ;;
esac
