"""Portable, sealed Stage 0A/0B campaign. Each task commits its receipt last."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import socket
import subprocess
import sys
import uuid
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import stage0a_outer_config as outer
from geo_llm_scheduler.experiments.campaign.support import (
    atomic_json,
    available_memory_gb,
    safe_worker_count,
)
from geo_llm_scheduler.experiments.component_search_v4 import initializer
from geo_llm_scheduler.experiments.runner import digest, solution
from geo_llm_scheduler.experiments.stage0_inputs import CASE_SHA256
from geo_llm_scheduler.experiments.stage0_inputs import load_frozen_case as _case
from geo_llm_scheduler.utils.rng import RNGManager

REPO = Path(__file__).resolve().parents[3]
PHASES = ("label", "diag", "replay", "same_stream", "independent_suffix")
MODES = ("same_stream", "independent_suffix")
IDS = (*outer.STAGE0A_LABELING_INSTANCES, *outer.STAGE0A_DIAGNOSTIC_INSTANCES)
RESERVE_GIB = 2.0
WORKER_GIB = 1.5


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _source() -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Production campaign requires a clean source checkout")
    return git("rev-parse", "HEAD")


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    """OS locks release on exit or crash. Lock inodes persist on the shared volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@dataclass(frozen=True)
class Task:
    """One immutable experiment assignment, identified independently of its worker."""

    phase: str
    instance: str
    seed: int
    arm: str
    pct: int = 0

    @property
    def key(self) -> str:
        """Portable run-directory basename."""
        return f"{self.instance}-{self.seed}-{self.arm}-{self.pct}"


def _matrix() -> dict[str, list[Task]]:
    outer.verify_stage0a_disjointness()
    d: dict[str, list[Task]] = {p: [] for p in PHASES}
    for i in outer.STAGE0A_LABELING_INSTANCES:
        d["label"].extend(Task("label", i, 31001, a) for a in outer.TRACK1_ORDER)
    for i in outer.STAGE0A_DIAGNOSTIC_INSTANCES:
        for seed in outer.STAGE0A_DIAG_SEEDS:
            d["diag"].extend(Task("diag", i, seed, a) for a in outer.STAGE0A_ARMS)
            for pct in (30, 65):
                for mode in MODES:
                    arms = outer.TRACK1_ORDER[1:] if mode == "same_stream" else outer.TRACK1_ORDER
                    d[mode].extend(Task(mode, i, seed, a, pct) for a in arms)
                if "_f09_" in i and seed == 32001:
                    d["replay"].append(Task("replay", i, seed, "P0", pct))
    return d


def _config() -> dict:
    return {
        "templates": {a: asdict(c) for a, c in outer.TRACK1_TEMPLATES.items()},
        "budgets": {str(n): sec for n, sec in outer.STAGE0A_BUDGETS.items()},
        "dwell": 60,
        "bandit_dwell": 15,
        "eps": 0.15,
        "noninferiority": 0.01,
        "scale": "positive HV of frozen formal reference.json",
        "suffix_master": 33001,
        "schema": outer.CHECKPOINT_SCHEMA_VERSION,
    }


def prepare(root: Path, dest: Path) -> dict:
    """Validate all formal seals and freeze portable input, source and assignment identities."""
    matrix = _matrix()
    cases = {}
    for i in IDS:
        _, _, _, scale = _case(root, i)
        cases[i] = {
            "header": CASE_SHA256[i],
            "external_scale": scale,
            **{
                k: v["sha256"]
                for k, v in _read(root / i / "case.json").items()
                if isinstance(v, dict) and "sha256" in v
            },
        }
    manifest = {
        "source": _source(),
        "config_sha256": digest(_config()),
        "configuration": json.loads(json.dumps(_config())),
        "cases": cases,
        "matrix": {k: [asdict(t) for t in v] for k, v in matrix.items()},
    }
    with _lock(dest / "locks" / "prepare"):
        path = dest / "campaign.json"
        if path.exists() and _read(path) != manifest:
            raise ValueError("Existing campaign identity differs")
        atomic_json(path, manifest)
        atomic_json(dest / "campaign.sha256.json", {"sha256": _hash(path)})
    return manifest


def _identity(dest: Path) -> tuple[dict, str]:
    if _hash(dest / "campaign.json") != _read(dest / "campaign.sha256.json")["sha256"]:
        raise ValueError("Campaign manifest checksum mismatch")
    m = _read(dest / "campaign.json")
    if (
        m["source"] != _source()
        or m["config_sha256"] != digest(_config())
        or digest(m["configuration"]) != m["config_sha256"]
        or {i: c["header"] for i, c in m["cases"].items()} != CASE_SHA256
        or m["matrix"] != {k: [asdict(t) for t in v] for k, v in _matrix().items()}
    ):
        raise ValueError("Campaign source, configuration or matrix changed")
    return m, digest(m)


def _capacity(workers: int) -> int:
    available = available_memory_gb()
    if sys.platform.startswith("linux"):
        base = Path("/sys/fs/cgroup")
        paths = [base, base / "memory"]
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, rel = line.split(":", 2)
            if not controllers or "memory" in controllers.split(","):
                paths.append((base if not controllers else base / "memory") / rel.lstrip("/"))
        for parent in paths:
            for lim, cur in (
                ("memory.max", "memory.current"),
                ("memory.limit_in_bytes", "memory.usage_in_bytes"),
            ):
                if (parent / lim).is_file():
                    value = (parent / lim).read_text().strip()
                    if value != "max":
                        limit = int(value)
                        used = int((parent / cur).read_text())
                        stat = parent / "memory.stat"
                        if lim == "memory.max" and stat.is_file():
                            counters = dict(line.split() for line in stat.read_text().splitlines())
                            used = max(
                                0,
                                used - int(counters.get("file", 0)) + int(counters.get("shmem", 0)),
                            )
                        if limit <= 32 * 2**30 and used >= 0.7 * limit:
                            return 0
                        available = min(available, (limit - used) / 2**30)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return safe_worker_count(cpus, available, RESERVE_GIB, WORKER_GIB, workers)


def _node() -> str:
    return socket.gethostname()


def _probe(root: Path, i: str) -> str:
    problem, _, _, _ = _case(root, i)
    signatures = []
    for arm in outer.TRACK1_ORDER:
        spec = outer.TRACK1_TEMPLATES[arm]
        seed = 31001 if i in outer.STAGE0A_LABELING_INSTANCES else 32001
        config = spec.engine_config(seed, outer.STAGE0A_BUDGETS[len(problem.jobs)])
        gw = EvaluationGateway(problem, Archive(), None, config.decode_cache_size)
        members = initializer(problem, config, spec, {})(gw, RNGManager(seed))
        for c in (*members, *gw.archive.members):
            if (
                not c.evaluation.feasible
                or evaluate(problem, c.genotype, c.schedule) != c.evaluation
            ):
                raise ValueError(f"Initialization exact mismatch: {i}")
        signatures.append(
            digest([[solution(c) for c in group] for group in (members, gw.archive.members)])
        )
    if len(set(signatures)) != 1:
        raise ValueError(f"Initialization mismatch: {i}")
    return signatures[0]


def _test_subset() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_stage0a_outer_config.py",
            "tests/test_default_algorithm.py",
        ],
        cwd=REPO,
        check=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )


def preflight(root: Path, dest: Path, workers: int) -> dict:
    """Verify inputs, triplicate actual initializers, exact solutions, local tests and memory."""
    manifest, seal = _identity(dest)
    capacity = _capacity(workers)
    if capacity < 1:
        raise ValueError("Insufficient memory after reserve")
    _test_subset()
    fingerprints = {i: _probe(root, i) for i in manifest["cases"]}
    import shutil

    report = {
        "seal": seal,
        "node": _node(),
        "capacity": capacity,
        "initialization": fingerprints,
        "python": sys.version,
        "numpy": np.__version__,
        "host_available_gib": available_memory_gb(),
        "reserve_gib": RESERVE_GIB,
        "per_worker_gib": WORKER_GIB,
        "disk_free_bytes": shutil.disk_usage(dest).free,
    }
    atomic_json(dest / "preflight" / f"{_node()}.json", report)
    return report


def _dir(dest: Path, t: Task) -> Path:
    return dest / "runs" / t.phase / t.key


def _dependencies(dest: Path, t: Task) -> dict[str, str]:
    if t.phase == "label":
        return {}
    deps = {"fit_receipt_sha256": _hash(dest / "fit" / "complete.json")}
    if t.pct:
        folder = _dir(dest, _parent(t))
        deps["prefix_receipt_sha256"] = _hash(folder / "complete.json")
        name = _read(folder / "result.json")["checkpoints"][str(t.pct)]
        deps["checkpoint_sha256"] = _read(folder / "complete.json")["files"][name]
    return deps


def _receipt(dest: Path, t: Task, seal: str) -> dict:
    folder = _dir(dest, t)
    meta = _read(folder / "complete.json")
    if (
        meta["seal"] != seal
        or meta["task"] != asdict(t)
        or meta["dependencies"] != _dependencies(dest, t)
    ):
        raise ValueError(f"Run receipt identity mismatch: {t.key}")
    artifacts = meta["files"]
    if "result.json" not in artifacts or any(_hash(folder / p) != h for p, h in artifacts.items()):
        raise ValueError(f"Run checksum mismatch: {t.key}")
    row = _read(folder / "result.json")
    if any(row.get(k) != v for k, v in asdict(t).items()):
        raise ValueError(f"Result identity mismatch: {t.key}")
    return row


def _model(dest: Path, seal: str) -> tuple[outer.Stage0AInstanceSelector, dict]:
    p = dest / "fit"
    meta = _read(p / "complete.json")
    if meta["seal"] != seal or any(
        _hash(p / f) != meta[f] for f in ("as_model.pkl", "as_fit_report.json")
    ):
        raise ValueError("AS fit checksum mismatch")
    with (p / "as_model.pkl").open("rb") as stream:
        return pickle.load(stream), _read(p / "as_fit_report.json")


def _parent(t: Task) -> Task:
    return Task("diag", t.instance, t.seed, "S0-P0-LS1")


def _solve(root: Path, dest: Path, t: Task, stage: Path, seal: str) -> dict:
    problem, cal, metric, scale = _case(root, t.instance)
    budget = outer.STAGE0A_BUDGETS[len(problem.jobs)]
    evidence: dict[str, Any] = {}
    state_features: list[float] = []
    if t.phase in ("label", "diag"):
        selector, fit = _model(dest, seal) if t.phase == "diag" else (None, {})
        is_parent = t.phase == "diag" and t.arm == "S0-P0-LS1"
        result = outer.run_stage0a_arm(
            problem,
            "S0-P0-LS1" if t.phase == "label" else t.arm,
            t.seed,
            budget,
            cal,
            evidence,
            instance_id=t.instance,
            selector=selector,
            policy_override=outer.StaticTemplatePolicy(t.arm) if t.phase == "label" else None,
            report_metric=metric,
            external_scale=scale,
            s_floor=fit.get("s_floor", 1e-9),
            s_floor_source="labeling18" if fit else "labeling_only",
            checkpoint_dir=stage if is_parent else None,
            checkpoint_fractions=(0.30, 0.65) if is_parent else (),
        )
    else:
        parent = _parent(t)
        orig = _receipt(dest, parent, seal)
        path = _dir(dest, parent) / orig["checkpoints"][str(t.pct)]
        prefix = outer.load_stage0a_checkpoint(path)
        state = prefix["outer_controller"]
        archive = prefix["gateway"]["archive_members"]
        frame = state["online_frame"]
        state_features = [
            frame.hv([c.evaluation.objectives for c in archive]) / state["denom"],
            len(archive),
            prefix["gateway"]["counts"]["exact"] / prefix["engine"]["elapsed"],
        ]
        del prefix, state, archive
        rng = RNGManager(33001).stream(f"suffix:{t.instance}:{t.seed}:{t.pct}")
        result = outer.resume_stage0a_from_checkpoint(
            problem,
            path,
            cal,
            evidence,
            instance_id=t.instance,
            expected_seed=t.seed,
            expected_fraction=t.pct / 100,
            expected_config_sha=outer.config_sha256(
                outer.TRACK1_TEMPLATES["P0"].engine_config(t.seed, budget)
            ),
            policy_override=None
            if t.phase == "replay"
            else outer.ScriptedSwitchPolicy((t.arm, "P0"), tau_min=60),
            suffix_replicate_seed=rng.getrandbits(128) if t.phase == "independent_suffix" else None,
            report_metric=metric,
            external_scale=scale,
        )
    if result.termination_reason != "time_budget" or result.elapsed < budget:
        raise ValueError(f"Incomplete inclusive solver budget: {t.key}")
    groups = [[solution(c) for c in seq] for seq in (result.population, result.archive.members)]
    for c in (*result.population, *result.archive.members):
        if not c.evaluation.feasible or evaluate(problem, c.genotype, c.schedule) != c.evaluation:
            raise ValueError(f"Independent exact verification failed: {t.key}")
    atomic_json(stage / "solutions.json", {"population": groups[0], "archive": groups[1]})
    oc = evidence.get("outer_controller", {})
    row = {
        **asdict(t),
        "instance_id": t.instance,
        "normalized_score": evidence["external_report"]["external_score"],
        "external_hv": evidence["external_report"]["external_hv"],
        "external_scale": scale,
        "h_start": oc.get("h_start"),
        "ls_s1_audit": evidence.get("ls_s1_audit"),
        "case_sha256": CASE_SHA256[t.instance],
        "seconds": budget,
        "timing": evidence["timing"],
        "termination": result.termination_reason,
        "exact_counts": dict(result.gateway.counts),
        "offspring_count": result.offspring_count,
        "front": [c.evaluation.objectives for c in result.archive.members],
        "chosen": evidence.get("selected_initial_template"),
        "decisions": oc.get("decision_samples_ms", []),
        "windows": oc.get("windows", []),
        "commits": oc.get("commits", []),
        "checkpoints": {
            str(round(float(k) * 100)): Path(v).name for k, v in oc.get("checkpoints", {}).items()
        },
        "logical_signature": digest(
            [
                groups,
                result.gateway.counts,
                result.offspring_count,
                evidence.get("final_rng_sha256"),
            ]
        ),
        "predecision_state": state_features,
        "suffix_seed": evidence.get("suffix_replicate_seed"),
        "telemetry": {k: v for k, v in oc.items() if k.endswith("_ms")},
        "as_selection": evidence.get("as_selection"),
    }
    if t.phase in MODES:
        windows = [w for w in oc["windows"] if w["reason"] == "dwell_switch"]
        if (
            len(windows) != 1
            or windows[0]["duration"] < 60
            or windows[0]["slots"] < 1
            or oc["active_snapshot"]["template_id"] != "P0"
            or not any(w["reason"] == "terminal_handoff" for w in oc["windows"])
        ):
            raise ValueError("Incomplete Stage 0B intervention, fallback or common tail")
    if t.phase == "replay" and row["logical_signature"] != orig["logical_signature"]:
        raise ValueError("Continuous P0 replay differs; same_stream blocked")
    return row


def _execute(root: Path, dest: Path, t: Task, seal: str) -> None:
    folder = _dir(dest, t)
    with _lock(dest / "locks" / t.phase / t.key):
        if (folder / "complete.json").is_file():
            _receipt(dest, t, seal)
            return
        folder.parent.mkdir(parents=True, exist_ok=True)
        stage = dest / "attempts" / t.phase / (t.key + "-" + uuid.uuid4().hex)
        stage.mkdir(parents=True)
        row = _solve(root, dest, t, stage, seal)
        if t.phase == "diag" and t.arm == "S0-P0-LS1" and set(row["checkpoints"]) != {"30", "65"}:
            raise ValueError("Diagnostic parent is missing checkpoints")
        atomic_json(stage / "result.json", row)
        hashes = {p.name: _hash(p) for p in stage.iterdir() if p.is_file()}
        atomic_json(
            stage / "complete.json",
            {
                "seal": seal,
                "task": asdict(t),
                "files": hashes,
                "dependencies": _dependencies(dest, t),
            },
        )
        stage.rename(folder)


def _all(dest: Path, phase: str, seal: str) -> list[dict]:
    return [_receipt(dest, t, seal) for t in _matrix()[phase]]


def _label_baselines(root: Path, rows: list[dict]) -> list[dict]:
    """Nested leave-one-instance-out returns from the complete three-arm label panel."""
    ids = outer.STAGE0A_LABELING_INSTANCES
    problems = {i: _case(root, i)[0] for i in ids}
    labels = {i: {r["arm"]: r["normalized_score"] for r in rows if r["instance"] == i} for i in ids}
    paired = []
    for hold in ids:
        train = [i for i in ids if i != hold]
        model = outer.Stage0AInstanceSelector().fit(
            [problems[i] for i in train], [labels[i] for i in train]
        )
        selected = model.select_arm(problems[hold])
        alternatives = {
            "constant": model.best_constant_arm,
            "scale": model.best_by_scale[len(problems[hold].jobs)],
        }
        paired.append(
            {
                "held_out": hold,
                "selected": selected,
                "baselines": alternatives,
                "differences": {
                    k: labels[hold][selected] - labels[hold][arm] for k, arm in alternatives.items()
                },
            }
        )
    return paired


def _fit(root: Path, dest: Path, seal: str) -> dict:
    rows = _all(dest, "label", seal)
    model, floor, provenance = outer.Stage0AInstanceSelector.fit_formal_stage0a_records(rows, root)
    report = {
        "s_floor": floor,
        "floor_provenance": provenance,
        "best_constant_arm": model.best_constant_arm,
        "best_by_scale": model.best_by_scale,
        "alpha": model.best_alpha,
        "feature_names": outer.STATIC_FEATURE_NAMES,
        "ridge": model.model.tolist() if model.model is not None else None,
        "scaler": model.scaler.tolist() if model.scaler is not None else None,
        "cv_mse": model.cv_mse_by_alpha,
        "labels_digest": digest(rows),
        "record_count": len(rows),
        "label_baselines": _label_baselines(root, rows),
    }
    folder = dest / "fit"
    with _lock(dest / "locks" / "model"):
        if (folder / "complete.json").exists():
            _, prior = _model(dest, seal)
            if prior["labels_digest"] != report["labels_digest"]:
                raise ValueError("Labels differ from frozen fit")
            return prior
        folder.mkdir(exist_ok=True)
        path = folder / "as_model.pkl"
        temp = path.with_suffix(".tmp")
        temp.write_bytes(pickle.dumps(model, protocol=5))
        temp.replace(path)
        atomic_json(folder / "as_fit_report.json", report)
        atomic_json(
            folder / "complete.json",
            {
                "seal": seal,
                "as_model.pkl": _hash(path),
                "as_fit_report.json": _hash(folder / "as_fit_report.json"),
            },
        )
    return report


def _shard(tasks: list[Task], shard: str) -> list[Task]:
    k, n = map(int, shard.split("/"))
    if not 1 <= k <= n:
        raise ValueError("Shard must be 1-based k/n")
    return tasks[k - 1 :: n]


def _dispatch(root: Path, dest: Path, tasks: list[Task], workers: int, seal: str) -> None:
    cap = _capacity(workers)
    if cap < 1:
        raise ValueError("Insufficient memory for requested dispatch")
    if cap == 1:
        for t in tasks:
            if _capacity(1) < 1:
                raise RuntimeError("Memory gate paused dispatch; retry same shard")
            _execute(root, dest, t, seal)
        return
    pending: set[Future[None]] = set()
    with ProcessPoolExecutor(max_workers=cap) as pool:
        for t in tasks:
            while len(pending) >= cap or _capacity(workers) < 1:
                if not pending:
                    raise RuntimeError("Memory gate paused dispatch; retry same shard")
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
            pending.add(pool.submit(_execute, root, dest, t, seal))
        for f in pending:
            f.result()


def run_phase(root: Path, dest: Path, phase: str, shard: str, workers: int) -> None:
    """Execute a deterministic shard after this node's preflight and dependency receipts."""
    _, seal = _identity(dest)
    if _read(dest / "preflight" / f"{_node()}.json")["seal"] != seal:
        raise ValueError("Local preflight does not match campaign")
    if phase != "label":
        _, fit = _model(dest, seal)
    if phase in (*MODES, "replay"):
        report = _read(dest / "analysis" / "diag.json")
        diag_rows = _all(dest, "diag", seal)
        if (
            report["seal"] != seal
            or report["diagnostic_receipts"] != digest(diag_rows)
            or report["channel"] != _diag(diag_rows, fit)["channel"]
        ):
            raise ValueError("Diagnostic gate differs from verified run receipts")
    if phase == "same_stream":
        _all(dest, "replay", seal)
    tasks = _shard(_matrix()[phase], shard)
    tasks.sort(
        key=lambda t: -outer.STAGE0A_BUDGETS[int(t.instance.split("_")[1][1:])] * (1 - t.pct / 100)
    )
    _dispatch(root, dest, tasks, workers, seal)


def _diag(rows: list[dict], fit: dict) -> dict:
    ix = {(r["instance"], r["seed"], r["arm"]): r for r in rows}
    differences: dict[str, dict[str, Any]] = {}
    comparisons = []
    samples = []
    covered = True
    for i in outer.STAGE0A_DIAGNOSTIC_INSTANCES:
        paired = []
        for seed in outer.STAGE0A_DIAG_SEEDS:
            p0, old, selector, bandit = [
                ix[i, seed, a] for a in ("S0-P0-LS1", "S0-77-OldLS", "S0-AS-LS1", "S0-Bandit-LS1")
            ]
            paired.append(p0["normalized_score"] - old["normalized_score"])
            samples.extend(bandit["decisions"])
            covered = covered and bool(bandit["decisions"])
            for name, arm in (
                ("constant", fit["best_constant_arm"]),
                ("scale", fit["best_by_scale"][str(int(i.split("_")[1][1:]))]),
            ):
                baseline = p0 if arm == "P0" else selector if arm == selector["chosen"] else None
                comparisons.append(
                    {
                        "instance": i,
                        "seed": seed,
                        "baseline": name,
                        "arm": arm,
                        "as_arm": selector["chosen"],
                        "routed_same": arm == selector["chosen"],
                        "paired_difference": None
                        if baseline is not p0
                        else selector["normalized_score"] - baseline["normalized_score"],
                        "basis": "paired_P0"
                        if arm == "P0"
                        else "same_projection_only"
                        if baseline
                        else "unobserved",
                    }
                )
        differences[i] = {"paired": paired, "mean": float(np.mean(paired))}
    scale_means = {
        n: float(
            np.mean([d["mean"] for i, d in differences.items() if int(i.split("_")[1][1:]) == n])
        )
        for n in (50, 100, 200)
    }
    p50, p95, p99 = (
        map(float, np.percentile(samples, [50, 95, 99])) if samples else (None, None, None)
    )
    passed = sum(d["mean"] >= -0.01 for d in differences.values())
    channel = (
        "C"
        if passed == 0 or (p95 is not None and p95 >= 1)
        else "A"
        if covered and passed == 6
        else "B"
    )
    return {
        "paired_differences": differences,
        "scale_means": scale_means,
        "balanced_mean": float(np.mean(list(scale_means.values()))),
        "epsilon": 0.01,
        "passed_instances": passed,
        "channel": channel,
        "bandit_ms": {
            "count": len(samples),
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "all_runs_covered": covered,
        },
        "as_comparisons": comparisons,
        "scope": "six configuration instances; descriptive engineering gate",
    }


def _suffix_analysis(rows: list[dict], parents: list[dict], mode: str) -> dict:
    baseline = {(r["instance"], r["seed"], r["pct"]): r for r in rows if r["arm"] == "P0"}
    parent = {(r["instance"], r["seed"]): r for r in parents if r["arm"] == "S0-P0-LS1"}
    points: dict[tuple[str, int, int], dict] = {}
    effects = []
    for r in rows:
        i, s, p, a = r["instance"], r["seed"], r["pct"], r["arm"]
        key = (i, s, p)
        control = parent[i, s] if mode == "same_stream" else baseline[key]
        if (
            control["external_scale"] != r["external_scale"]
            or control["suffix_seed"] != r["suffix_seed"]
        ):
            raise ValueError("Unpaired suffix scale or replicate seed")
        d = (r["external_hv"] - control["external_hv"]) / r["external_scale"]
        obs = points.setdefault(key, {"state": r["predecision_state"], "D": {"P0": 0.0}})
        if obs["state"] != r["predecision_state"]:
            raise ValueError("Intervention arms disagree on predecision state")
        obs["D"][a] = d
        effects.append({"instance": i, "seed": s, "pct": p, "arm": a, "D": d})
    reversals = []
    for i in outer.STAGE0A_DIAGNOSTIC_INSTANCES:
        for a in outer.TRACK1_ORDER[1:]:
            pairs = [[points[i, s, p]["D"][a] for p in (30, 65)] for s in outer.STAGE0A_DIAG_SEEDS]
            stable = all(x * y < 0 for x, y in pairs) and pairs[0][0] * pairs[1][0] > 0
            reversals.append({"instance": i, "arm": a, "seed_pairs": pairs, "stable": stable})
    # Entire instances, including both seeds and times, are held out together.
    keys = list(points)
    Y = np.asarray([[points[k]["D"][a] for a in outer.TRACK1_ORDER] for k in keys])
    results = []
    for i in outer.STAGE0A_DIAGNOSTIC_INSTANCES:
        train = np.asarray([k[0] != i for k in keys])
        scores = {}
        for name in ("constant", "clock", "state_clock"):
            X = np.asarray(
                [
                    [1.0]
                    if name == "constant"
                    else [k[2] / 100] + (points[k]["state"] if name == "state_clock" else [])
                    for k in keys
                ]
            )
            scaler, mdl = outer._fit_ridge(X[train], Y[train], 1.0)
            pred = outer._predict_ridge(X[~train], scaler, mdl).argmax(axis=1)
            scores[name] = float(np.mean(Y[~train][np.arange(len(pred)), pred]))
        results.append({"held_out": i, **scores})
    avg = {
        name: float(np.mean([r[name] for r in results]))
        for name in ("constant", "clock", "state_clock")
    }
    stable_arm = any(
        all(r["stable"] for r in reversals if r["arm"] == a) for a in outer.TRACK1_ORDER[1:]
    )
    activate = (
        mode == "independent_suffix"
        and stable_arm
        and avg["state_clock"] > max(avg["clock"], avg["constant"])
    )
    return {
        "mode": mode,
        "effects": effects,
        "reused_P0": [
            {"instance": i, "seed": s, "pct": p, "arm": "P0", "D": 0.0} for i, s, p in keys
        ]
        if mode == "same_stream"
        else [],
        "reversals": reversals,
        "held_out_returns": results,
        "mean_held_out_returns": avg,
        "stable_fixed_arm_all_instances": stable_arm,
        "activate_stage1a": activate,
        "sample_unit": "instance, 6 held-out training instances; descriptive",
    }


def analyze(root: Path, dest: Path, phase: str) -> dict:
    """Verify all contributing receipts before fitting or computing paired gate reports."""
    _, seal = _identity(dest)
    if phase == "label":
        return _fit(root, dest, seal)
    if phase not in ("diag", *MODES):
        raise ValueError("Analyze label, diag or one explicit suffix mode")
    _, fit = _model(dest, seal)
    parents = _all(dest, "diag", seal)
    # Only committed run paths enter verification; interrupted staging directories are separate.
    if phase == "diag":
        outer.verify_stage0a_p0_checkpoints(dest / "runs" / "diag", cases_root=root)
        report = {**_diag(parents, fit), "diagnostic_receipts": digest(parents)}
    else:
        if phase == "same_stream":
            _all(dest, "replay", seal)
        report = _suffix_analysis(_all(dest, phase, seal), parents, phase)
    atomic_json(dest / "analysis" / f"{phase}.json", {"seal": seal, **report})
    return report


def status(dest: Path) -> dict:
    """Count verified complete runs, distinguishing unfinished attempts and missing work."""
    _, seal = _identity(dest)
    out = {}
    for phase, tasks in _matrix().items():
        complete = 0
        for t in tasks:
            if (_dir(dest, t) / "complete.json").exists():
                _receipt(dest, t, seal)
                complete += 1
        out[phase] = {
            "complete": complete,
            "total": len(tasks),
            "incomplete_attempts": len(list((dest / "attempts" / phase).glob("*"))),
        }
    return out


def pack_manifest(dest: Path) -> dict:
    """Index every artifact except the index itself and inert OS lock files after jobs stop."""
    summary = status(dest)
    items = []
    for p in sorted(dest.rglob("*")):
        rel = p.relative_to(dest)
        if p.is_file() and rel.parts[0] != "locks" and rel.as_posix() != "pack-manifest.json":
            items.append({"path": rel.as_posix(), "bytes": p.stat().st_size, "sha256": _hash(p)})
    manifest = {"status": summary, "files": items}
    atomic_json(dest / "pack-manifest.json", manifest)
    return manifest
