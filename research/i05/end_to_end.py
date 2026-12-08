"""Run or resume the four GS4/I05 and LP comparison treatments offline."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.experiments.trans_runner import digest, write_json
from research.i05.bridge import ARMS, run_combined
from research.i05.resources import bind_worker, check_workers, output_lock
from research.i05.stage1 import (
    BUDGET,
    POWER,
    ROOT,
    _calibration,
    _candidate,
    _problem,
    _public,
    _read,
    _row,
    _sha_json,
    _source,
)


def _run(spec: tuple) -> dict:
    dev, cal, out, case, arm, seed, budget, cpu, source = spec
    bind_worker(cpu)
    problem = _problem(dev, case)
    key, calfile, calibration = _calibration(cal, case)
    settings = dict(
        case=case,
        arm=arm,
        seed=seed,
        budget=budget,
        power=POWER,
        input=digest(_public(dev, "dev_30", case)),
        calibration_key=key,
        calibration_sha256=digest(calfile),
        source=source,
    )
    target = out / "runs" / f"{case}-{seed}-{arm}.json"
    lock = target.with_suffix(".lock")
    if target.exists():
        stored = _read(target)
        sha = stored.pop("sha256")
        if sha != _sha_json(stored) or stored["config_sha256"] != _sha_json(settings):
            raise RuntimeError(f"Incompatible or damaged checkpoint: {target}")
        for bucket in ("raw", "p1", "pulse", "tail", "front"):
            for row in stored[bucket]:
                _candidate(problem, row, structural=bucket == "raw")
        return dict(stored["ledger"], resume=True)
    with output_lock(lock):
        ledger, raw, p1, pulse, tail = run_combined(problem, arm, seed, budget, calibration)
        archive = Archive()
        for c in raw + p1 + pulse + tail:
            archive.consider(c)
        payload = dict(
            settings=settings,
            config_sha256=_sha_json(settings),
            ledger=ledger,
            raw=[_row(c) for c in raw],
            p1=[_row(c) for c in p1],
            pulse=[_row(c) for c in pulse],
            tail=[_row(c) for c in tail],
            front=[_row(c) for c in archive.members],
        )
        exact_checks = 0
        for bucket in ("raw", "p1", "pulse", "tail", "front"):
            for row in payload[bucket]:
                _candidate(problem, row, structural=bucket == "raw")
                exact_checks += 1
        for pulse_record in ledger["pulses"]:
            for root in pulse_record["roots"]:
                if root.get("admitted"):
                    for slot in ("anchor", "primal"):
                        _candidate(problem, root[slot], structural=False)
                        exact_checks += 1
        ledger.update(case=case, independent_exact=exact_checks, independent_max_error=0.0)
        write_json(target, dict(payload, sha256=_sha_json(payload)))
        return dict(ledger, resume=False)


def main() -> None:
    """Plan and execute independent, checksummed, resumable campaign units."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--cal", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "full"), required=True)
    p.add_argument("--case", action="append")
    p.add_argument("--seeds", type=int, nargs="+", default=[29101, 29102, 29103])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--shard", type=int, choices=(0, 1))
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    pins = check_workers(a.workers, a.cpus)
    cases = a.case or (
        ["F01_50"]
        if a.mode == "smoke"
        else [f"F{f:02}_{n}" for n in reversed(BUDGET) for f in range(1, 11)]
    )
    seeds = a.seeds[:1] if a.mode == "smoke" else a.seeds
    matrix = [
        (case, arm, seed, 15.0 if a.mode == "smoke" else float(BUDGET[int(case.split("_")[1])]))
        for case in cases
        for seed in seeds
        for arm in ARMS
        if a.shard is None or int(case[1:3]) % 2 == a.shard
    ]
    source = _sha_json(_source())
    master = dict(
        matrix=matrix,
        source_sha256=source,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        inputs={c: digest(_public(a.dev, "dev_30", c)) for c, _, _, _ in matrix},
        calibration={c: digest(_calibration(a.cal, c)[1]) for c, _, _, _ in matrix},
        power=POWER,
    )
    manifest = dict(master, config_sha256=_sha_json(master))
    if a.preflight:
        print(
            json.dumps(
                dict(
                    units=len(matrix),
                    workers=a.workers,
                    cpus=pins,
                    manifest=manifest,
                    serial_seconds=sum(x[3] for x in matrix),
                ),
                ensure_ascii=False,
            )
        )
        return
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "runs").mkdir(exist_ok=True)
    path = a.output / "manifest.json"
    if path.is_file() and _read(path)["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Resume manifest does not match")
    write_json(path, manifest)
    queue = [
        (a.dev, a.cal, a.output, *m, pins[i % a.workers], source) for i, m in enumerate(matrix)
    ]
    # One single-worker executor per physical core. This keeps promises about
    # affinity even when differently sized tasks finish at different times.
    if a.workers == 1:
        results = [_run(spec) for spec in queue]
    else:
        pools = [ProcessPoolExecutor(max_workers=1) for _ in pins]
        try:
            futures = [pools[i % len(pins)].submit(_run, spec) for i, spec in enumerate(queue)]
            results = [f.result() for f in futures]
        finally:
            for pool in pools:
                pool.shutdown()
    write_json(a.output / "RUN_RECEIPTS.json", results)
    files = sorted(x for x in a.output.rglob("*.json") if x.is_file())
    (a.output / "SHA256SUMS").write_text(
        "".join(f"{digest(x)}  {x.relative_to(a.output).as_posix()}\n" for x in files),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
