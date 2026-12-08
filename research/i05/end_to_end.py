"""Run or resume the four GS4/I05 and LP comparison treatments offline."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import PowerModel
from geo_llm_scheduler.experiments.trans_runner import digest, write_json
from geo_llm_scheduler.io.loaders import load_instance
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


def _ood_entry(ood_dir: Path, case: str) -> dict[str, Any]:
    resolved_dir = ood_dir.resolve()
    if any("frozen" in part.lower() for part in resolved_dir.parts):
        raise ValueError("Frozen suites are forbidden here")
    manifest = _read(resolved_dir / "manifest.json")
    row = next((item for item in manifest["instances"] if item["key"] == case), None)
    if row is None:
        raise KeyError(f"Unknown OOD case: {case}")
    path = (resolved_dir / row["path"]).resolve()
    if resolved_dir not in path.parents or any("frozen" in part.lower() for part in path.parts):
        raise ValueError(f"Invalid OOD path for {case}")
    if digest(path) != row["sha256"]:
        raise ValueError(f"OOD input SHA mismatch: {case}")
    return dict(row, resolved=path)


def _lpt_assignments(matrix: list[tuple[str, str, int, float]], n_workers: int) -> list[int]:
    if n_workers < 1:
        raise ValueError("Positive worker count required")
    loads = [0.0] * n_workers
    slots: list[int] = []
    for _, _, _, budget in matrix:
        slot = min(range(n_workers), key=lambda idx: (loads[idx], idx))
        loads[slot] += budget
        slots.append(slot)
    return slots


def _run(spec: tuple) -> dict:
    dev, cal, out, case, arm, seed, budget, cpu, source, ood_dir = spec
    bind_worker(cpu)
    if ood_dir is None:
        problem = _problem(dev, case)
        key, calfile, calibration = _calibration(cal, case)
        input_sha = digest(_public(dev, "dev_30", case))
    else:
        entry = _ood_entry(ood_dir, case)
        problem = replace(load_instance(entry["resolved"]), power_model=PowerModel(*POWER))
        cal_case = f"{str(entry['family']).upper()}_{entry['jobs']}"
        key, calfile, calibration = _calibration(cal, cal_case)
        input_sha = entry["sha256"]
    settings: dict[str, Any] = dict(
        case=case,
        arm=arm,
        seed=seed,
        budget=budget,
        power=POWER,
        input=input_sha,
        calibration_key=key,
        calibration_sha256=digest(calfile),
        source=source,
    )
    if ood_dir is not None:
        settings["ood_suite"] = "mechanism_stress120"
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
    p.add_argument("--ood-dir", type=Path)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    pins = check_workers(a.workers, a.cpus)
    seeds = a.seeds[:1] if a.mode == "smoke" else a.seeds
    if a.ood_dir is None:
        cases = a.case or [f"F{f:02}_{n}" for n in reversed(BUDGET) for f in range(1, 11)]
        matrix = [
            (case, arm, seed, 15.0 if a.mode == "smoke" else float(BUDGET[int(case.split("_")[1])]))
            for case in cases
            for seed in seeds
            for arm in ARMS
            if a.shard is None or int(case[1:3]) % 2 == a.shard
        ]
        inputs = {c: digest(_public(a.dev, "dev_30", c)) for c, _, _, _ in matrix}
        calibrations = {c: digest(_calibration(a.cal, c)[1]) for c, _, _, _ in matrix}
    else:
        ood_entries: dict[str, dict[str, Any]] = {}
        if a.case:
            raw_cases = a.case
        else:
            mf = _read(a.ood_dir / "manifest.json")
            raw_cases = [r["key"] for r in mf["instances"]]
        for c in raw_cases:
            ood_entries[c] = _ood_entry(a.ood_dir, c)
        cases = sorted(raw_cases, key=lambda c: (-int(ood_entries[c]["jobs"]), c))
        matrix = [
            (
                case,
                arm,
                seed,
                15.0 if a.mode == "smoke" else float(BUDGET[int(ood_entries[case]["jobs"])]),
            )
            for case in cases
            for seed in seeds
            for arm in ARMS
            if a.shard is None or int(str(ood_entries[case]["family"])[1:]) % 2 == a.shard
        ]
        inputs = {c: ood_entries[c]["sha256"] for c, _, _, _ in matrix}
        calibrations = {
            c: digest(
                _calibration(
                    a.cal, f"{str(ood_entries[c]['family']).upper()}_{ood_entries[c]['jobs']}"
                )[1]
            )
            for c, _, _, _ in matrix
        }
    source = _sha_json(_source())
    master: dict[str, Any] = dict(
        matrix=matrix,
        source_sha256=source,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        inputs=inputs,
        calibration=calibrations,
        power=POWER,
    )
    if a.ood_dir is not None:
        master["ood_suite"] = "mechanism_stress120"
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
    slots = _lpt_assignments(matrix, len(pins))
    queue = [
        (a.dev, a.cal, a.output, *m, pins[slots[i]], source, a.ood_dir)
        for i, m in enumerate(matrix)
    ]
    # One single-worker executor per physical core. This keeps promises about
    # affinity even when differently sized tasks finish at different times.
    if a.workers == 1:
        results = [_run(spec) for spec in queue]
    else:
        pools = [ProcessPoolExecutor(max_workers=1) for _ in pins]
        try:
            futures = [pools[slots[i]].submit(_run, spec) for i, spec in enumerate(queue)]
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
