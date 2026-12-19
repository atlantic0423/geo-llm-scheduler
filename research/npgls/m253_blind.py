"""Isolated Blind90 split M253 eight-arm validation. No development or OOD selection."""

from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.experiments.component_random import charged_initializer
from geo_llm_scheduler.utils.rng import RNGManager
from research.i05.resources import bind_worker, check_workers
from research.npgls import phase2_campaign as pc
from research.npgls.v3_ablation6 import V3_ALL_ABLATION_ARMS, _load_unit_problem, _run_unit

_SEEDS = tuple(range(29301, 29306))
_SUITE = "blind90_m253"
_FROZEN = "0877aae37c354d4133beaced918ea04bf9f5e728a35bcc0194638eb5b012f640"


def _pin(cpus: Any) -> None:
    bind_worker(cpus.get(timeout=30))


def _check(arg: tuple[Path, str, dict, int]) -> dict:
    root, rel, ref, seed = arg
    case = Path(rel).stem
    p, sha = _load_unit_problem(root, None, _SUITE, case)
    if sha != ref["sha256"] or len(p.jobs) != ref["jobs"]:
        raise ValueError(f"Wrong input {case}")
    result: dict[str, Any] = dict(case=case, seed=seed, jobs=len(p.jobs), input=sha)
    for policy in ("M253_SPLIT", "EXT_MOEAD"):
        g = EvaluationGateway(p, Archive())
        evidence: dict[str, Any] = {}
        members = charged_initializer(p, Config(seed=seed), policy, evidence)(g, RNGManager(seed))
        expected = 110 if policy == "M253_SPLIT" else 100
        if len(members) != 100 or g.counts["exact"] != expected or g.archive.attempts != expected:
            raise AssertionError("Uncharged initialization")
        if policy == "M253_SPLIT" and seed == 29301:
            for k in ("hashes", "base_hash", "arc", "cheap_counts"):
                if ref[k] != evidence[k]:
                    raise ValueError(f"slot_M253 mismatch {case} {k}")
        for c in [members[0], *members[90:], *g.archive.members]:
            pc._candidate(p, pc._row(c), structural=True)
        result[policy] = dict(
            pop=evidence["initial_population_sha256"],
            archive=evidence["initial_archive_sha256"],
            replayed=11 + len(g.archive.members),
            seconds=evidence["initialization_seconds"],
        )
    return result


def _units(checks: list[dict], pilot: bool) -> list[dict]:
    if Counter((r["jobs"], r["seed"]) for r in checks) != {
        (n, s): 30 for n in (50, 100, 200) for s in _SEEDS
    }:
        raise ValueError("Incomplete instance/seed grid")
    units = []
    pilot_sizes: set[int] = set()
    for r in checks:
        n = r["jobs"]
        if pilot:
            if n in pilot_sizes or r["seed"] != 29301:
                continue
            pilot_sizes.add(n)
        for arm in V3_ALL_ABLATION_ARMS:
            random = arm == "V3_WO_INIT_RAND"
            sig = r["EXT_MOEAD" if random else "M253_SPLIT"]
            units.append(
                dict(
                    suite=_SUITE,
                    case=r["case"],
                    arm=arm,
                    seed=r["seed"],
                    jobs=n,
                    input=r["input"],
                    policy="random" if random else "M253_SPLIT",
                    expected_init=sig["pop"],
                    expected_archive=sig["archive"],
                    budget=20 if pilot else pc.BUDGET[n],
                )
            )
    units.sort(key=lambda u: (-u["jobs"], u["case"], u["seed"]))
    if len({(u["case"], u["seed"], u["arm"]) for u in units}) != (24 if pilot else 3600):
        raise ValueError("Duplicate or incomplete matrix")
    return units


def _solve(args: tuple[Path, Path, dict, str]) -> dict:
    root, out, unit, source = args
    if sys.platform != "linux":
        raise RuntimeError("Physical-core dispatch requires Linux")
    (cpu,) = os.sched_getaffinity(0)
    row = _run_unit((root, None, out, unit, cpu, source))
    return {
        k: row[k]
        for k in (
            "arm",
            "case",
            "seed",
            "initialization_policy",
            "initialization_sha256",
            "resume",
            "independent_exact",
            "independent_front_checked",
            "raw_exact",
            "elapsed_s",
            "commits_after_deadline",
        )
    }


def _execute(root: Path, mode: str) -> None:
    if mode not in ("check", "pilot", "formal"):
        raise ValueError(mode)
    src = pc._sha_json(pc._source_npgls())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pc.ROOT, text=True).strip()
    if (
        src != (root / "src.txt").read_text().strip()
        or commit != (root / "commit.txt").read_text().strip()
    ):
        raise AssertionError("Source mismatch")
    ref = pc._read(root / "reference.json")
    if (
        ref["frozen"] != _FROZEN
        or len(ref["cases"]) != 90
        or set(ref["cases"]) != {f"blind_90/{p.name}" for p in (root / "blind_90").glob("*.json")}
    ):
        raise ValueError("Frozen inventory mismatch")
    pins = list(map(int, (root / f"{mode}.cpus").read_text().split()))
    check_workers(len(pins), pins)
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    for cpu in pins:
        queue.put(cpu)
    meta = dict(
        commit=commit,
        source_sha256=src,
        frozen_manifest=_FROZEN,
        reference_sha256=pc.digest(root / "reference.json"),
        inputs_sha256=pc._sha_json({k: v["sha256"] for k, v in ref["cases"].items()}),
        power=list(pc.POWER),
    )
    preflight = root / "preflight.json"
    if mode == "check":
        todo = [
            (root, path, info, s) for path, info in sorted(ref["cases"].items()) for s in _SEEDS
        ]
        with ctx.Pool(len(pins), initializer=_pin, initargs=(queue,)) as pool:
            checks = []
            for row in pool.imap(_check, todo):
                checks.append(row)
                if len(checks) % 45 == 0:
                    print("checked", len(checks), flush=True)
        matrix = _units(checks, False)
        total = sum(u["budget"] for u in matrix)
        if total != 5040000:
            raise ValueError("Incorrect budget")
        body = dict(
            **meta,
            checks=checks,
            serial_seconds=total,
            matrix_sha256=pc._sha_json(matrix),
            exact_replayed=sum(
                r[k]["replayed"] for r in checks for k in ("M253_SPLIT", "EXT_MOEAD")
            ),
        )
        pc._atomic_write_json(preflight, dict(body, sha256=pc._sha_json(body)))
        return
    pre = pc._read(preflight)
    if pre.pop("sha256") != pc._sha_json(pre) or any(pre[k] != v for k, v in meta.items()):
        raise AssertionError("Preflight record mismatch")
    units = _units(pre["checks"], mode == "pilot")
    if mode == "formal":
        pilot = pc._read(root / "pilot/status.json")
        if (
            pc._sha_json(units) != pre["matrix_sha256"]
            or pilot["state"] != "complete"
            or pilot["completed_units"] != 24
            or pilot["commit"] != commit
        ):
            raise ValueError("Formal prerequisites failed")
    out = root / mode
    for sub in ["runs", "heartbeats"]:
        (out / sub).mkdir(exist_ok=True, parents=True)
    master = dict(
        **meta, matrix=units, protocol="remis-m253-split-v1", arms=list(V3_ALL_ABLATION_ARMS)
    )
    manifest = dict(master, config_sha256=pc._sha_json(master))
    path = out / "manifest.json"
    if path.exists() and manifest != pc._read(path):
        raise ValueError("Incompatible resume")
    pc._atomic_write_json(path, manifest)
    _, loads = pc.assign_lpt_slots(units, len(pins))
    start = time.perf_counter()
    rows: list[dict] = []
    flags = dict(
        pid=os.getpid(),
        started_utc=pc._utc_now(),
        workers=len(pins),
        cpus=pins,
        total_units=len(units),
        lpt_max_worker_s=max(loads),
        lpt_min_worker_s=min(loads),
        config_sha256=manifest["config_sha256"],
        commit=commit,
    )

    def status(state: str) -> None:
        pc._atomic_write_json(
            out / "status.json",
            dict(
                **flags,
                state=state,
                updated_utc=pc._utc_now(),
                elapsed_s=time.perf_counter() - start,
                completed_units=len(rows),
                failed_units=int(state == "failed"),
            ),
        )

    status("running")
    try:
        with ctx.Pool(len(pins), initializer=_pin, initargs=(queue,)) as pool:
            for receipt in pool.imap_unordered(
                _solve, [(root, out, u, src) for u in units], chunksize=1
            ):
                rows.append(receipt)
                status("running")
        pc._atomic_write_json(out / "RUN_RECEIPTS.json", rows)
        if len(rows) != len(units) or any(
            r["commits_after_deadline"] or not r["independent_exact"] for r in rows
        ):
            raise AssertionError("Invalid campaign receipts")
        status("complete")
        files = [
            path,
            out / "status.json",
            out / "RUN_RECEIPTS.json",
            *sorted((out / "runs").glob("*.json")),
        ]
        (out / "SHA256SUMS").write_text(
            "".join(f"{pc.digest(f)}  {f.relative_to(out)}\n" for f in files)
        )
    except BaseException:
        status("failed")
        raise


if __name__ == "__main__":
    _execute(Path(sys.argv[1]), sys.argv[2])
