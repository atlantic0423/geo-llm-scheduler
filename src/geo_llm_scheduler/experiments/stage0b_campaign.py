"""Sealed Stage 0B-v2 prefix, probe, and result-analysis entry points."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import socket
import subprocess
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import stage0a_outer_config as outer
from geo_llm_scheduler.experiments.campaign.support import atomic_json
from geo_llm_scheduler.experiments.component_search_v4 import initializer
from geo_llm_scheduler.experiments.irace_target import score_front
from geo_llm_scheduler.experiments.runner import digest, solution
from geo_llm_scheduler.experiments.stage0_campaign import (
    REPO,
    Task,
    _capacity,
    _hash,
    _lock,
    _read,
    _shard,
    _source,
)
from geo_llm_scheduler.experiments.stage0_inputs import CASE_SHA256, load_frozen_case
from geo_llm_scheduler.experiments.stage0b_analysis import analyze_probes
from geo_llm_scheduler.experiments.stage0b_catalog import (
    CHECKPOINT_FRACTIONS,
    DWELL_FRACTION,
    STAGE0B_TEMPLATES,
    destroy_count,
)
from geo_llm_scheduler.experiments.stage0b_inputs import CASE_FILES
from geo_llm_scheduler.utils.rng import RNGManager

SEEDS = (42101, 42102)
PHASES = ("prefix", "probe")


def _budget(instance: str) -> float:
    return outer.STAGE0A_BUDGETS[int(instance.split("_")[1][1:])]


def _cost(task: Task) -> float:
    return _budget(task.instance) * (0.68 if task.phase == "prefix" else 1 - task.pct / 100)


def matrix(phase: str) -> list[Task]:
    """Return the complete production matrix sorted by descending solver time."""
    if phase == "prefix":
        tasks = [Task(phase, i, s, "M1") for i in sorted(CASE_FILES) for s in SEEDS]
    elif phase == "probe":
        tasks = [
            Task(phase, i, s, a, p)
            for i in sorted(CASE_FILES)
            for s in SEEDS
            for p in (20, 68)
            for a in STAGE0B_TEMPLATES
        ]
    else:
        raise ValueError(f"Invalid probe phase: {phase}")
    return sorted(tasks, key=_cost, reverse=True)


def _case(root: Path, instance: str) -> Any:
    files = CASE_FILES[instance]
    for name, sha in files.items():
        if _hash(root / instance / name) != sha:
            raise ValueError(f"Frozen file mismatch: {instance}/{name}")
    return load_frozen_case(root, instance, expected_case_sha=files["case.json"])


def _experiment() -> dict:
    return {
        "catalog": outer.probe_catalog_sha256(),
        "treatments": {k: asdict(v) for k, v in STAGE0B_TEMPLATES.items()},
        "dwell": DWELL_FRACTION,
        "terminal_share": 0.05,
        "future_root": 33001,
        "cases": CASE_FILES,
        "tasks": {phase: [asdict(t) for t in matrix(phase)] for phase in PHASES},
    }


def prepare(root: Path, dest: Path) -> dict:
    """Seal the source, complete treatment matrix and five files per case."""
    if CASE_FILES.keys() & CASE_SHA256.keys():
        raise ValueError("Stage 0A and probe input IDs overlap")
    for instance in CASE_FILES:
        _case(root, instance)
    manifest = {"source": _source(), "experiment": _experiment()}
    sealed = {"manifest": manifest, "sha256": digest(manifest)}
    with _lock(dest / "locks" / "prepare"):
        path = dest / "campaign.json"
        if path.exists() and _read(path) != sealed:
            raise ValueError("Existing campaign seal differs")
        atomic_json(path, sealed)
    return sealed


def _seal(dest: Path) -> str:
    content = _read(dest / "campaign.json")
    manifest = content["manifest"]
    if (
        manifest["source"] != _source()
        or digest(manifest["experiment"]) != digest(_experiment())
        or (content["sha256"] != digest(manifest))
    ):
        raise ValueError("Campaign identity changed")
    return str(content["sha256"])


def _initial_fingerprint(root: Path, i: str) -> str:
    problem, _, _, _ = _case(root, i)
    spec = STAGE0B_TEMPLATES["M1"]
    config = spec.engine_config(SEEDS[0], _budget(i))
    gateway = EvaluationGateway(problem, Archive(), None, config.decode_cache_size)
    members = initializer(problem, config, spec, {})(gateway, RNGManager(SEEDS[0]))
    for c in (*members, *gateway.archive.members):
        if not c.evaluation.feasible or evaluate(problem, c.genotype, c.schedule) != c.evaluation:
            raise ValueError(f"Exact initialization mismatch: {i}")
    return digest([[solution(c) for c in g] for g in (members, gateway.archive.members)])


def preflight(root: Path, dest: Path, workers: int) -> dict:
    """Run target tests and independently re-evaluate the frozen initialization."""
    seal = _seal(dest)
    cap = _capacity(workers)
    if cap < 1:
        raise RuntimeError("Insufficient memory for probe preflight")
    tests = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_stage0b_v2.py",
            "tests/test_stage0a_outer_config.py",
            "tests/test_default_algorithm.py",
        ],
        cwd=REPO,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )
    ordered = sorted(CASE_FILES, key=_budget, reverse=True)
    with ProcessPoolExecutor(max_workers=min(cap, 8)) as pool:
        fingerprints = dict(
            zip(
                ordered, pool.map(_initial_fingerprint, [root] * len(ordered), ordered), strict=True
            )
        )
    report = {
        "seal": seal,
        "host": socket.gethostname(),
        "capacity": cap,
        "tests": tests.stdout,
        "initialization": fingerprints,
        "disk_free_bytes": shutil.disk_usage(dest).free,
        "python": sys.version,
    }
    atomic_json(dest / "preflight" / f"{socket.gethostname()}.json", report)
    return report


def _dir(dest: Path, task: Task) -> Path:
    return dest / "runs" / task.phase / task.key


def _read_run(dest: Path, task: Task, seal: str) -> dict:
    directory = _dir(dest, task)
    receipt = _read(directory / "complete.json")
    if (
        receipt["seal"] != seal
        or receipt["task"] != asdict(task)
        or "result.json" not in receipt["files"]
        or any(_hash(directory / name) != sha for name, sha in receipt["files"].items())
    ):
        raise ValueError(f"Receipt identity/checksum mismatch: {task.key}")
    row = _read(directory / "result.json")
    if any(row[k] != v for k, v in asdict(task).items()):
        raise ValueError(f"Result identity mismatch: {task.key}")
    return row


def _solve(root: Path, dest: Path, task: Task, attempt: Path, seal: str) -> dict:
    problem, cal, metric, scale = _case(root, task.instance)
    budget = _budget(task.instance)
    evidence: dict[str, Any] = {}
    tick = -10.0

    def heartbeat(event: str, data: dict[str, Any]) -> None:
        nonlocal tick
        if event in ("initialization", "offspring") and data["elapsed"] >= tick + 10:
            tick = data["elapsed"]
            atomic_json(
                dest / "heartbeats" / task.phase / (task.key + ".json"),
                {
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "elapsed": tick,
                    "exact": data["gateway"].counts["exact"],
                    "task": asdict(task),
                },
            )

    common: dict[str, Any] = {"instance_id": task.instance, "probe": True, "observer": heartbeat}
    if task.phase == "prefix":
        result = outer.run_stage0a_arm(
            problem,
            "S0-P0-LS1",
            task.seed,
            budget,
            cal,
            evidence,
            policy_override=outer.ScriptedSwitchPolicy(("M1",), probe=True),
            checkpoint_dir=attempt,
            checkpoint_fractions=CHECKPOINT_FRACTIONS,
            checkpoint_tag="stage0b_v2",
            stop_at_last_checkpoint=True,
            **common,
        )
        checkpoints = {
            str(round(float(p) * 100)): Path(name).name
            for p, name in evidence["outer_controller"]["checkpoints"].items()
        }
        if result.termination_reason != "checkpoint_boundary" or set(checkpoints) != {"20", "68"}:
            raise ValueError(f"Prefix lacks two legal checkpoints: {task.key}")
        return {
            **asdict(task),
            "elapsed": result.elapsed,
            "checkpoints": checkpoints,
            "timing": evidence["timing"],
        }

    parent = Task("prefix", task.instance, task.seed, "M1")
    parent_row = _read_run(dest, parent, seal)
    checkpoint = _dir(dest, parent) / parent_row["checkpoints"][str(task.pct)]
    future = (
        RNGManager(33001).stream(f"suffix:{task.instance}:{task.seed}:{task.pct}").getrandbits(128)
    )
    payload = outer.load_stage0a_checkpoint(checkpoint)
    features = payload["probe"]["marks"][str(task.pct)]
    checkpoint_sha = _hash(checkpoint)
    del payload
    result = outer.resume_stage0a_from_checkpoint(
        problem,
        checkpoint,
        cal,
        evidence,
        report_metric=metric,
        external_scale=scale,
        policy_override=outer.ScriptedSwitchPolicy(
            (task.arm, "M1"), tau_min=DWELL_FRACTION * budget, probe=True
        ),
        expected_seed=task.seed,
        expected_fraction=task.pct / 100,
        expected_config_sha=outer.config_sha256(
            STAGE0B_TEMPLATES["M1"].engine_config(task.seed, budget)
        ),
        suffix_replicate_seed=future,
        **common,
    )
    windows = evidence["outer_controller"]["windows"]
    dwell = [w for w in windows if w["reason"] == "dwell_switch"]
    if (
        result.termination_reason != "time_budget"
        or result.elapsed < budget
        or len(dwell) != 1
        or dwell[0]["duration"] < DWELL_FRACTION * budget
        or dwell[0]["slots"] < 1
        or dwell[0]["template_id"] != task.arm
        or dwell[0]["end_elapsed"] >= 0.95 * budget
        or evidence["outer_controller"]["active_snapshot"]["template_id"] != "M1"
        or not any(w["reason"] == "terminal_handoff" for w in windows)
    ):
        raise ValueError(f"Incomplete dwell or terminal handoff: {task.key}")
    for c in (*result.population, *result.archive.members):
        if not c.evaluation.feasible or evaluate(problem, c.genotype, c.schedule) != c.evaluation:
            raise ValueError(f"Independent exact verification failed: {task.key}")
    front = [c.evaluation.objectives for c in result.archive.members]
    hv = -score_front(front, metric)
    if hv != evidence["external_report"]["external_hv"]:
        raise ValueError(f"External HV arithmetic mismatch: {task.key}")
    atomic_json(
        attempt / "solutions.json",
        {
            "population": [solution(c) for c in result.population],
            "archive": [solution(c) for c in result.archive.members],
        },
    )
    end_front = evidence["probe_end_front"]
    window_hv = -score_front(end_front, metric)
    atomic_json(attempt / "window-front.json", end_front)
    start, end = evidence["probe_start"], evidence["probe_end"]
    spec = STAGE0B_TEMPLATES[task.arm]
    return {
        **asdict(task),
        "suffix_seed": future,
        "checkpoint_sha256": checkpoint_sha,
        "state": features,
        "elapsed": result.elapsed,
        "window": dwell[0],
        "window_execution": {k: end[k] - v for k, v in start.items()},
        "configured": {
            "T": spec.neighborhood,
            "width": spec.ls_width,
            "depth": spec.ls_depth,
            "destroy_count": destroy_count(task.arm, len(problem.jobs)),
        },
        "normalized_score": hv / scale,
        "external_hv": hv,
        "external_scale": scale,
        "window_score": window_hv / scale,
        "window_hv": window_hv,
        "exact_rechecked": len(result.population) + len(result.archive.members),
        "ls_s1_audit": evidence["ls_s1_audit"],
        "timing": evidence["timing"],
        "commits": evidence["outer_controller"]["commits"],
    }


def _execute(root: Path, dest: Path, task: Task, seal: str) -> None:
    folder = _dir(dest, task)
    with _lock(dest / "locks" / task.phase / task.key):
        if folder.exists():
            _read_run(dest, task, seal)
            return
        folder.parent.mkdir(parents=True, exist_ok=True)
        attempt = dest / "attempts" / task.phase / (task.key + "-" + uuid.uuid4().hex)
        attempt.mkdir(parents=True)
        try:
            row = _solve(root, dest, task, attempt, seal)
            atomic_json(attempt / "result.json", row)
            atomic_json(
                attempt / "complete.json",
                {
                    "seal": seal,
                    "task": asdict(task),
                    "files": {p.name: _hash(p) for p in attempt.iterdir()},
                },
            )
            attempt.rename(folder)
            print(f"{socket.gethostname()} {task.phase} complete {task.key}", flush=True)
        except Exception as error:
            atomic_json(attempt / "failure.json", {"task": asdict(task), "error": str(error)})
            raise


def run_phase(root: Path, dest: Path, phase: str, shard: str, workers: int) -> None:
    """Execute the fixed shard, observing the cgroup reserve when dispatching."""
    from concurrent.futures import FIRST_COMPLETED, Future, wait

    seal = _seal(dest)
    cap = min(_capacity(workers), 19)
    if cap < 1:
        raise RuntimeError("Memory gate prevents dispatch")
    tasks = _shard(matrix(phase), shard)
    pending: set[Future[None]] = set()
    with ProcessPoolExecutor(max_workers=cap) as pool:
        for task in tasks:
            while len(pending) >= cap or _capacity(workers) < 1:
                if not pending:
                    raise RuntimeError("Memory gate prevents further dispatch")
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
            pending.add(pool.submit(_execute, root, dest, task, seal))
        for f in pending:
            f.result()


def status(dest: Path) -> dict:
    """Return unique completed keys, counted once on the shared volume."""
    return {
        phase: {
            "complete": sum((_dir(dest, t) / "complete.json").is_file() for t in matrix(phase)),
            "total": len(matrix(phase)),
            "failures": len(list((dest / "attempts" / phase).glob("*/failure.json"))),
        }
        for phase in PHASES
    }


def analyze(dest: Path) -> dict:
    """Validate all receipts, evaluate the preregistered gates and write paired tables."""
    seal = _seal(dest)
    for task in matrix("prefix"):
        _read_run(dest, task, seal)
    rows = [_read_run(dest, task, seal) for task in matrix("probe")]
    summary = analyze_probes(rows)
    atomic_json(dest / "analysis.json", summary)
    indexed = {(r["instance"], r["seed"], r["pct"]): r for r in rows if r["arm"] == "M1"}
    with (dest / "paired.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "instance",
            "seed",
            "pct",
            "arm",
            "external_hv",
            "normalized_score",
            "terminal_point",
            "terminal_relative",
            "window_hv",
            "window_score",
            "window_point",
            "window_relative",
        ]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for row in rows:
            base = indexed[row["instance"], row["seed"], row["pct"]]
            terminal = row["normalized_score"] - base["normalized_score"]
            window = row["window_score"] - base["window_score"]
            writer.writerow(
                {
                    **{k: row[k] for k in fields if k in row},
                    "terminal_point": terminal,
                    "terminal_relative": terminal / base["normalized_score"],
                    "window_point": window,
                    "window_relative": window / base["window_score"],
                }
            )
    with (dest / "pair-heatmap.csv").open("w", encoding="utf-8", newline="") as f:
        writer_rows = csv.writer(f)
        writer_rows.writerow(
            ["pair", "early", "late", "difference_in_differences", "reversal_instances"]
        )
        for key, pair in summary["comparisons"].items():
            writer_rows.writerow(
                [key, pair["early"], pair["late"], pair["interaction"], pair["dual_seed_reversal"]]
            )
    return summary


def pack_manifest(dest: Path) -> dict:
    """Index bytes and SHA256 of the sealed campaign outputs."""
    _seal(dest)
    if not (dest / "analysis.json").exists():
        raise ValueError("Analyze the complete probe before packing")
    files = []
    for path in sorted(dest.rglob("*")):
        rel = path.relative_to(dest)
        if (
            path.is_file()
            and rel.parts[0] not in ("locks", "heartbeats")
            and rel.name != "pack-manifest.json"
        ):
            files.append(
                {"path": rel.as_posix(), "bytes": path.stat().st_size, "sha256": _hash(path)}
            )
    report = {"status": status(dest), "files": files}
    atomic_json(dest / "pack-manifest.json", report)
    return report


def main() -> None:
    """Run one stage or inspect campaign progress."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "preflight", "run", "status", "analyze", "pack"))
    p.add_argument("--cases-root", type=Path, required=True)
    p.add_argument("--campaign-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--phase", choices=PHASES, default="prefix")
    args = p.parse_args()
    dest, root = args.campaign_dir, args.cases_root
    command = args.command
    if command == "run":
        run_phase(root, dest, args.phase, args.shard, args.workers)
        return
    if command == "prepare":
        result = prepare(root, dest)
    elif command == "preflight":
        result = preflight(root, dest, args.workers)
    elif command == "analyze":
        result = analyze(dest)
    elif command == "pack":
        result = pack_manifest(dest)
    else:
        result = status(dest)
    import json

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
