"""Resumable LPT campaign runner for Phase 2 MOEAD-B-DIFF x N-PGLS 6-arm ablation.

Supports unified multi-suite LPT dispatch combining public ``dev_30`` (strict
Leave-Family-Out zero-leakage fold weight routing) and ``mechanism_stress120``
OOD transfer cases (using ``dev30_full_weights.json``), with physical-core
affinity pinning, atomic per-core heartbeats, live ``status.json``, and
independent exact replay verification on every witness.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import PowerModel
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.experiments.trans_runner import digest
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.lsv2.npgls_model import LearnedWeights
from research.i05.end_to_end import _ood_entry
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
)
from research.npgls.phase2_e2e import (
    DEFAULT_LP_DUAL_GAIN,
    PHASE2_ARMS,
    load_frozen_weights,
    run_phase2_arm,
    verify_front_exact,
)

FAMILY_TO_FOLD: dict[str, int] = {
    "F01": 0,
    "F02": 0,
    "F03": 1,
    "F04": 1,
    "F05": 2,
    "F06": 2,
    "F07": 3,
    "F08": 3,
    "F09": 4,
    "F10": 4,
}

WEIGHT_ARMS: frozenset[str] = frozenset(
    {
        "NPGLS_B11_LEARNED_LP",
        "NPGLS_B11_LEARNED_DUAL_LP",
        "NPGLS_B11_SHUF_LP",
        "NPGLS_B11_ONLINE_DUAL_LP",
    }
)

LP_DUAL_ARMS: frozenset[str] = frozenset(
    {
        "NPGLS_B11_LEARNED_DUAL_LP",
        "NPGLS_B11_NOVEL_DUAL_LP",
        "NPGLS_B11_ONLINE_PHYS_LP",
        "NPGLS_B11_ONLINE_DUAL_LP",
    }
)

OOD24_CASES: tuple[str, ...] = tuple(
    f"mx_n{n:03d}_f{f:02d}_r01" for n in (200, 100, 50) for f in (2, 3, 4, 5, 7, 8, 9, 10)
)

DEV30_CASES: tuple[str, ...] = tuple(f"F{f:02d}_{n}" for n in (200, 100, 50) for f in range(1, 11))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _assert_public_path(path: Path, label: str) -> Path:
    resolved = path.resolve()
    for part in resolved.parts:
        low = part.lower()
        if "frozen" in low or "blind" in low:
            raise ValueError(f"Frozen/blind paths are strictly forbidden for {label}: {resolved}")
    return resolved


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
    tmp.write_text(data + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _source_npgls() -> dict[str, str]:
    paths = sorted(
        p
        for base in ("src", "research/i05", "research/pdcs", "research/npgls")
        if (ROOT / base).exists()
        for p in (ROOT / base).rglob("*.py")
    )
    paths.extend(sorted((ROOT / "research/i05").glob("*.sh")))
    return {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}


def _load_weights_manifest(weights_dir: Path) -> dict[str, str] | None:
    manifest_path = weights_dir / "weights_manifest.json"
    if not manifest_path.is_file():
        return None
    raw = _read(manifest_path)
    files = raw.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"Malformed weights_manifest.json: {manifest_path}")
    return {str(k): str(v) for k, v in files.items()}


def resolve_weights_for_unit(
    suite: str,
    case: str,
    arm: str,
    weights_dir: Path,
    manifest_hashes: dict[str, str] | None = None,
) -> tuple[LearnedWeights | None, str | None, str | None]:
    """Resolve and verify zero-leakage frozen Phase 1 weights for one campaign unit.

    - Non-learned arms return ``(None, None, None)``.
    - ``dev30_oof`` strictly routes each family to its Leave-Family-Out fold weights
      (``F01/F02 -> fold_0``, ..., ``F09/F10 -> fold_4``) to prevent leakage.
    - ``ood24`` strictly routes to ``dev30_full_weights.json`` (zero-shot transfer).
    """
    if arm not in WEIGHT_ARMS:
        return None, None, None
    resolved_dir = _assert_public_path(weights_dir, "weights_dir")
    if suite == "dev30_oof":
        family = case.split("_", 1)[0].upper()
        if family not in FAMILY_TO_FOLD:
            raise KeyError(f"Unknown dev30 family for zero-leakage fold routing: {case}")
        filename = f"fold_{FAMILY_TO_FOLD[family]}_weights.json"
    elif suite == "ood24":
        filename = "dev30_full_weights.json"
    else:
        raise ValueError(f"Unknown campaign suite: {suite}")
    path = (resolved_dir / filename).resolve()
    if resolved_dir not in path.parents or not path.is_file():
        raise FileNotFoundError(f"Missing frozen Phase 1 weight file: {path}")
    expected_sha: str | None = None
    if manifest_hashes is not None:
        if filename not in manifest_hashes:
            raise KeyError(f"Weight file missing from weights_manifest.json: {filename}")
        expected_sha = manifest_hashes[filename]
    weights, actual_sha = load_frozen_weights(path, expected_sha256=expected_sha)
    return weights, filename, actual_sha


def assign_lpt_slots(
    matrix: Sequence[dict[str, Any]], n_workers: int
) -> tuple[list[int], list[float]]:
    """Assign LPT-sorted campaign units across workers to minimize makespan."""
    if n_workers < 1:
        raise ValueError("Positive worker count required")
    loads = [0.0] * n_workers
    slots: list[int] = []
    for unit in matrix:
        slot = min(range(n_workers), key=lambda idx: (loads[idx], idx))
        loads[slot] += float(unit["budget"])
        slots.append(slot)
    return slots, loads


def build_campaign_matrix(
    *,
    dev: Path,
    cal: Path,
    weights_dir: Path,
    arms: Sequence[str],
    dev_cases: Sequence[str],
    dev_seeds: Sequence[int],
    ood_dir: Path | None,
    ood_cases: Sequence[str],
    ood_seeds: Sequence[int],
    budget_override: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str], dict[str, str]]:
    """Construct LPT-ordered multi-suite campaign matrix and verify all input hashes."""
    _assert_public_path(dev, "dev")
    _assert_public_path(cal, "cal")
    _assert_public_path(weights_dir, "weights_dir")
    if ood_dir is not None:
        _assert_public_path(ood_dir, "ood_dir")
    for arm in arms:
        if arm not in PHASE2_ARMS:
            raise ValueError(f"Unknown Phase 2 arm: {arm}")

    manifest_hashes = _load_weights_manifest(weights_dir)
    units: list[dict[str, Any]] = []
    inputs: dict[str, str] = {}
    calibrations: dict[str, str] = {}
    weight_hashes: dict[str, str] = {}

    for case in dev_cases:
        input_sha = digest(_public(dev, "dev_30", case))
        cal_key, calfile, _ = _calibration(cal, case)
        cal_sha = digest(calfile)
        jobs = int(case.split("_")[1])
        budget = float(budget_override if budget_override is not None else BUDGET[jobs])
        inputs[f"dev30_oof:{case}"] = input_sha
        calibrations[f"dev30_oof:{case}"] = cal_sha
        for seed in dev_seeds:
            for arm in arms:
                _, wfile, wsha = resolve_weights_for_unit(
                    "dev30_oof", case, arm, weights_dir, manifest_hashes
                )
                if wfile is not None and wsha is not None:
                    weight_hashes[wfile] = wsha
                units.append(
                    dict(
                        suite="dev30_oof",
                        case=case,
                        arm=arm,
                        seed=int(seed),
                        budget=budget,
                        jobs=jobs,
                        calibration_key=cal_key,
                        weight_file=wfile,
                        weight_sha256=wsha,
                    )
                )

    if ood_dir is not None and ood_cases and ood_seeds:
        for case in ood_cases:
            entry = _ood_entry(ood_dir, case)
            jobs = int(entry["jobs"])
            cal_case = f"{str(entry['family']).upper()}_{jobs}"
            cal_key, calfile, _ = _calibration(cal, cal_case)
            cal_sha = digest(calfile)
            budget = float(budget_override if budget_override is not None else BUDGET[jobs])
            inputs[f"ood24:{case}"] = str(entry["sha256"])
            calibrations[f"ood24:{case}"] = cal_sha
            for seed in ood_seeds:
                for arm in arms:
                    _, wfile, wsha = resolve_weights_for_unit(
                        "ood24", case, arm, weights_dir, manifest_hashes
                    )
                    if wfile is not None and wsha is not None:
                        weight_hashes[wfile] = wsha
                    units.append(
                        dict(
                            suite="ood24",
                            case=case,
                            arm=arm,
                            seed=int(seed),
                            budget=budget,
                            jobs=jobs,
                            calibration_key=cal_key,
                            weight_file=wfile,
                            weight_sha256=wsha,
                        )
                    )

    # Strict LPT ordering: longest budgets first (2400 -> 1200 -> 600), deterministic tie-break.
    units.sort(key=lambda u: (-float(u["budget"]), u["suite"], u["case"], u["seed"], u["arm"]))
    return units, inputs, calibrations, weight_hashes


def _run_unit(spec: tuple[Any, ...]) -> dict[str, Any]:
    (
        dev,
        cal,
        ood_dir,
        weights_dir,
        out,
        unit,
        cpu,
        source,
        lp_dual_gain,
    ) = spec
    bind_worker(cpu)
    suite: str = unit["suite"]
    case: str = unit["case"]
    arm: str = unit["arm"]
    seed: int = int(unit["seed"])
    budget: float = float(unit["budget"])

    if suite == "dev30_oof":
        problem = _problem(dev, case)
        key, calfile, calibration = _calibration(cal, case)
        input_sha = digest(_public(dev, "dev_30", case))
    elif suite == "ood24":
        assert ood_dir is not None
        entry = _ood_entry(ood_dir, case)
        problem = replace(load_instance(entry["resolved"]), power_model=PowerModel(*POWER))
        cal_case = f"{str(entry['family']).upper()}_{entry['jobs']}"
        key, calfile, calibration = _calibration(cal, cal_case)
        input_sha = str(entry["sha256"])
    else:
        raise ValueError(f"Unsupported suite: {suite}")

    manifest_hashes = _load_weights_manifest(weights_dir)
    weights, weight_file, weight_sha = resolve_weights_for_unit(
        suite, case, arm, weights_dir, manifest_hashes
    )
    settings: dict[str, Any] = dict(
        suite=suite,
        case=case,
        arm=arm,
        seed=seed,
        budget=budget,
        power=list(POWER),
        input=input_sha,
        calibration_key=key,
        calibration_sha256=digest(calfile),
        weight_file=weight_file,
        weight_sha256=weight_sha,
        lp_dual_gain=float(lp_dual_gain if arm in LP_DUAL_ARMS else 0.0),
        source=source,
    )
    if suite == "ood24":
        settings["ood_suite"] = "mechanism_stress120"

    target = out / "runs" / f"{suite}__{case}-{seed}-{arm}.json"
    lock = target.with_suffix(".lock")
    hb_path = out / "heartbeats" / f"cpu_{cpu:02d}.json"
    pid = os.getpid()

    if target.exists():
        stored = _read(target)
        sha = stored.pop("sha256")
        if sha != _sha_json(stored) or stored["config_sha256"] != _sha_json(settings):
            raise RuntimeError(f"Incompatible or damaged checkpoint: {target}")
        for bucket in ("raw", "p1", "pulse", "tail", "front"):
            for row in stored[bucket]:
                _candidate(problem, row, structural=bucket == "raw")
        _atomic_write_json(
            hb_path,
            dict(
                state="resumed",
                pid=pid,
                cpu=cpu,
                suite=suite,
                case=case,
                arm=arm,
                seed=seed,
                updated_utc=_utc_now(),
            ),
        )
        return dict(stored["ledger"], suite=suite, case=case, resume=True)

    with output_lock(lock):
        started_t = perf_counter()
        started_utc = _utc_now()
        last_hb = [0.0]

        def write_hb(state: str, evals: int, archive_size: int) -> None:
            _atomic_write_json(
                hb_path,
                dict(
                    state=state,
                    pid=pid,
                    cpu=cpu,
                    suite=suite,
                    case=case,
                    arm=arm,
                    seed=seed,
                    budget_s=budget,
                    evals=evals,
                    archive_size=archive_size,
                    elapsed_s=round(perf_counter() - started_t, 2),
                    started_utc=started_utc,
                    updated_utc=_utc_now(),
                ),
            )

        write_hb("running", 0, 0)

        def progress_sink(gateway: EvaluationGateway) -> None:
            now = perf_counter()
            if now - last_hb[0] >= 10.0:
                last_hb[0] = now
                write_hb("running", int(gateway.counts["exact"]), len(gateway.archive.members))

        ledger, raw, p1, pulse, tail, front = run_phase2_arm(
            problem,
            arm,
            seed,
            budget,
            calibration,
            weights=weights,
            weights_sha256=weight_sha,
            lp_dual_gain=lp_dual_gain,
            progress_sink=progress_sink,
        )
        if int(ledger.get("commits_after_deadline", 0)) != 0:
            raise AssertionError(f"Deadline violation in {suite}/{case}/{seed}/{arm}")

        front_checked, front_mismatches = verify_front_exact(problem, front)
        if front_mismatches != 0:
            raise AssertionError(
                f"verify_front_exact found {front_mismatches}/{front_checked} mismatches"
            )

        payload = dict(
            settings=settings,
            config_sha256=_sha_json(settings),
            ledger=ledger,
            raw=[_row(c) for c in raw],
            p1=[_row(c) for c in p1],
            pulse=[_row(c) for c in pulse],
            tail=[_row(c) for c in tail],
            front=[_row(c) for c in front],
        )
        exact_checks = 0
        for bucket in ("raw", "p1", "pulse", "tail", "front"):
            for row in payload[bucket]:
                _candidate(problem, row, structural=bucket == "raw")
                exact_checks += 1
        for pulse_record in ledger.get("pulses", ()):
            for root in pulse_record.get("roots", ()):
                if root.get("admitted"):
                    for slot in ("anchor", "primal"):
                        _candidate(problem, root[slot], structural=False)
                        exact_checks += 1

        ledger.update(
            suite=suite,
            case=case,
            weight_file=weight_file,
            weight_sha256=weight_sha,
            independent_exact=exact_checks,
            independent_front_checked=front_checked,
            independent_max_error=0.0,
        )
        _atomic_write_json(target, dict(payload, sha256=_sha_json(payload)))
        write_hb("completed", int(ledger.get("raw_exact", 0)), len(front))
        return dict(ledger, resume=False)


def main() -> None:
    """Plan, preflight, and execute the Phase 2 6-arm equal-wall-clock campaign."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--cal", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ood-dir", type=Path)
    p.add_argument("--arms", nargs="+", default=list(PHASE2_ARMS))
    p.add_argument("--dev-cases", nargs="*")
    p.add_argument("--dev-seeds", type=int, nargs="*", default=[29102, 29103])
    p.add_argument("--ood-cases", nargs="*")
    p.add_argument("--ood-seeds", type=int, nargs="*", default=[29102])
    p.add_argument("--skip-dev", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--lp-dual-gain", type=float, default=DEFAULT_LP_DUAL_GAIN)
    p.add_argument("--budget-override", type=float)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()

    pins = check_workers(a.workers, a.cpus)
    dev_cases: Sequence[str] = () if a.skip_dev else (a.dev_cases or DEV30_CASES)
    ood_cases: Sequence[str] = () if a.ood_dir is None else (a.ood_cases or OOD24_CASES)

    matrix, inputs, calibrations, weight_hashes = build_campaign_matrix(
        dev=a.dev,
        cal=a.cal,
        weights_dir=a.weights_dir,
        arms=a.arms,
        dev_cases=dev_cases,
        dev_seeds=a.dev_seeds,
        ood_dir=a.ood_dir,
        ood_cases=ood_cases,
        ood_seeds=a.ood_seeds,
        budget_override=a.budget_override,
    )
    if not matrix:
        raise ValueError("Empty campaign matrix; specify dev and/or ood units")

    slots, loads = assign_lpt_slots(matrix, len(pins))
    source = _sha_json(_source_npgls())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    master: dict[str, Any] = dict(
        protocol="npgls-phase2-e2e-6arm-v1",
        arms=list(a.arms),
        matrix=matrix,
        source_sha256=source,
        commit=commit,
        inputs=inputs,
        calibration=calibrations,
        weights=weight_hashes,
        power=list(POWER),
        lp_dual_gain=float(a.lp_dual_gain),
    )
    manifest = dict(master, config_sha256=_sha_json(master))

    if a.preflight:
        print(
            json.dumps(
                dict(
                    units=len(matrix),
                    dev_units=sum(1 for u in matrix if u["suite"] == "dev30_oof"),
                    ood_units=sum(1 for u in matrix if u["suite"] == "ood24"),
                    workers=a.workers,
                    cpus=pins,
                    serial_seconds=sum(float(u["budget"]) for u in matrix),
                    lpt_min_worker_s=min(loads),
                    lpt_max_worker_s=max(loads),
                    commit=commit,
                    source_sha256=source,
                    weights=weight_hashes,
                    config_sha256=manifest["config_sha256"],
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "runs").mkdir(exist_ok=True)
    (a.output / "heartbeats").mkdir(exist_ok=True)
    manifest_path = a.output / "manifest.json"
    if (
        manifest_path.is_file()
        and _read(manifest_path)["config_sha256"] != manifest["config_sha256"]
    ):
        raise ValueError("Resume manifest does not match")
    _atomic_write_json(manifest_path, manifest)

    started_utc = _utc_now()
    started_t = perf_counter()
    status_path = a.output / "status.json"

    def write_status(state: str, done_rows: list[dict[str, Any]], failed: int = 0) -> None:
        _atomic_write_json(
            status_path,
            dict(
                state=state,
                pid=os.getpid(),
                commit=commit,
                config_sha256=manifest["config_sha256"],
                workers=a.workers,
                cpus=pins,
                total_units=len(matrix),
                completed_units=len(done_rows),
                resumed_units=sum(1 for r in done_rows if r.get("resume")),
                failed_units=failed,
                dev_completed=sum(1 for r in done_rows if r.get("suite") == "dev30_oof"),
                ood_completed=sum(1 for r in done_rows if r.get("suite") == "ood24"),
                lpt_min_worker_s=min(loads),
                lpt_max_worker_s=max(loads),
                elapsed_s=round(perf_counter() - started_t, 2),
                started_utc=started_utc,
                updated_utc=_utc_now(),
            ),
        )

    write_status("running", [])

    queue = [
        (
            a.dev,
            a.cal,
            a.ood_dir,
            a.weights_dir,
            a.output,
            unit,
            pins[slots[i]],
            source,
            a.lp_dual_gain,
        )
        for i, unit in enumerate(matrix)
    ]

    results: list[dict[str, Any]] = []
    if a.workers == 1:
        for spec in queue:
            row = _run_unit(spec)
            results.append(row)
            write_status("running", results)
    else:
        pools = [ProcessPoolExecutor(max_workers=1) for _ in pins]
        try:
            future_map: dict[Future[dict[str, Any]], int] = {}
            for i, spec in enumerate(queue):
                fut = pools[slots[i]].submit(_run_unit, spec)
                future_map[fut] = i
            ordered: list[dict[str, Any] | None] = [None] * len(queue)
            for fut in as_completed(future_map):
                idx = future_map[fut]
                row = fut.result()
                ordered[idx] = row
                results = [r for r in ordered if r is not None]
                write_status("running", results)
            results = [r for r in ordered if r is not None]
        finally:
            for pool in pools:
                pool.shutdown()

    _atomic_write_json(a.output / "RUN_RECEIPTS.json", results)
    write_status("complete", results)
    files = sorted(
        x
        for x in (
            [a.output / "manifest.json", a.output / "RUN_RECEIPTS.json", a.output / "status.json"]
            + sorted((a.output / "runs").glob("*.json"))
        )
        if x.is_file()
    )
    (a.output / "SHA256SUMS").write_text(
        "".join(f"{digest(x)}  {x.relative_to(a.output).as_posix()}\n" for x in files),
        encoding="utf-8",
    )
    print(
        json.dumps(
            dict(
                state="complete",
                completed=len(results),
                total=len(matrix),
                elapsed_s=round(perf_counter() - started_t, 2),
                commit=commit,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
