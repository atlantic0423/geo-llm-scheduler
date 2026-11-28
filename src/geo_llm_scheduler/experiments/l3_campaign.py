"""Restartable dual-shard Step 1a/1b and read-only result verification."""

from __future__ import annotations

import argparse
import gzip
import os
import pickle
import shutil
import socket
import sys
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.campaign.support import atomic_json
from geo_llm_scheduler.experiments.irace_target import score_front
from geo_llm_scheduler.experiments.l3_step1 import ARMS, Reservoir, replay, run_baseline
from geo_llm_scheduler.experiments.runner import digest, solution
from geo_llm_scheduler.experiments.stage0_campaign import _capacity, _hash, _lock, _read, _source
from geo_llm_scheduler.experiments.stage0b_inputs import CASE_FILES
from geo_llm_scheduler.io.loaders import load_instance

SEEDS = (51001, 51002)
BUDGETS = {50: 600, 100: 1200, 200: 2400}


@dataclass(frozen=True)
class Assignment:
    """One run key; paired blocks stay on a single shard."""

    instance: str
    seed: int
    arm: str

    @property
    def key(self) -> str:
        """Unique run key within its phase."""
        return f"{self.instance}-{self.seed}-{self.arm}"

    @property
    def size(self) -> int:
        """Number of Jobs in the frozen input."""
        return int(self.instance.split("_")[1][1:])


def _matrix(shard: int) -> list[Assignment]:
    blocks = [
        (i, s)
        for i in sorted(CASE_FILES, key=lambda i: (i.split("_")[1], i), reverse=True)
        for s in SEEDS
    ]
    # Alternate the two seeds within an instance and reverse the mapping across cases.
    owned = [b for j, b in enumerate(blocks) if (j + j // 2) % 2 == shard]
    return [Assignment(i, s, a) for i, s in owned for a in ARMS]


def _case(cases: Path, instance: str) -> tuple[Any, dict, dict]:
    orig = cases / "cases" / instance
    converted = cases / "load" / (instance + ".json")
    identity = _read(cases / "INPUT_RECEIPT.json")
    record = identity["instances"][instance]
    if record["stage0b"] != CASE_FILES[instance]:
        raise ValueError(f"Stage 0B case identity mismatch: {instance}")
    for name, sha in CASE_FILES[instance].items():
        if _hash(orig / name) != sha:
            raise ValueError(f"Stage 0B file mismatch: {instance}/{name}")
    if _hash(converted) != record["load_sha256"]:
        raise ValueError(f"Load input hash mismatch: {instance}")
    raw = _read(converted)
    base = _read(orig / "instance.json")
    model = raw.pop("power_model")
    if raw != base or model != {"beta": 0.4, "kappa_prefill": 1.0, "kappa_decode": 0.25}:
        raise ValueError(f"Unexpected power-model conversion: {instance}")
    return load_instance(converted), _read(orig / "calibration.json"), _read(orig / "metric.json")


def _artifact_seal(path: Path, seal: str, task: Assignment, phase: str) -> dict:
    receipt = _read(path / "complete.json")
    expected = {
        "baseline": {"result.json", "archive.json", "snapshots.pkl.gz"}
        if task.arm != "FULL_M7"
        else {"result.json", "archive.json"},
        "replay": {"mother-table.json"},
    }[phase]
    if (
        receipt["task"] != asdict(task)
        or receipt["seal"] != seal
        or set(receipt["files"]) != expected
        or any(_hash(path / name) != sha for name, sha in receipt["files"].items())
    ):
        raise ValueError(f"Damaged or mismatched {phase} receipt: {task.key}")
    return receipt


def _run_one(
    cases: Path,
    out: Path,
    seal: str,
    phase: str,
    task: Assignment,
    seconds: float | None,
    generations: int | None,
) -> None:
    dest = out / phase / task.key
    with _lock(out / "locks" / f"{phase}-{task.key}"):
        if dest.exists():
            _artifact_seal(dest, seal, task, phase)
            return
        parent = out / "attempts" / phase
        parent.mkdir(parents=True, exist_ok=True)
        stage = parent / f"{task.key}-{uuid.uuid4().hex}"
        stage.mkdir()
        problem, calibration, metric = _case(cases, task.instance)
        if phase == "baseline":
            evidence: dict[str, Any] = {}

            def heartbeat(data: dict) -> None:
                atomic_json(
                    out / "heartbeat" / (task.key + ".json"),
                    {
                        **asdict(task),
                        **data,
                        "pid": os.getpid(),
                        "host": socket.gethostname(),
                    },
                )

            result, reservoir = run_baseline(
                problem,
                task.arm,
                task.seed,
                seconds or BUDGETS[task.size],
                calibration,
                evidence,
                key=task.instance,
                collect=task.arm != "FULL_M7",
                generations=generations,
                heartbeat=heartbeat,
            )
            if (
                seconds is None
                and generations is None
                and result.termination_reason != "time_budget"
            ):
                raise ValueError(f"Unexpected termination: {result.termination_reason}")
            pop, archive = result.population, result.archive.members
            for c in (*pop, *archive):
                if (
                    not c.evaluation.feasible
                    or evaluate(problem, c.genotype, c.schedule) != c.evaluation
                ):
                    raise ValueError(f"Independent exit exact audit failed: {task.key}")
            hv = -score_front([c.evaluation.objectives for c in archive], metric)
            if task.arm != "FULL_M7":
                reservoir.write(stage / "snapshots.pkl.gz")
            atomic_json(stage / "archive.json", [solution(c) for c in archive])
            atomic_json(
                stage / "result.json",
                {
                    **asdict(task),
                    "evidence": evidence,
                    "elapsed": result.elapsed,
                    "hv": hv,
                    "termination": result.termination_reason,
                    "counts": result.gateway.counts,
                    "path": result.gateway.seconds,
                    "exposures": [
                        {
                            "cell": k,
                            "exposure_count": n,
                            "weight": n,
                            "probability": 1 / n if n else 0,
                        }
                        for k, n in sorted(reservoir.counts.items())
                    ],
                },
            )
        else:
            baseline = out / "baseline" / task.key
            _artifact_seal(baseline, seal, task, "baseline")
            # Only our own checkpoint, committed atomically under this exact campaign seal.
            with gzip.open(baseline / "snapshots.pkl.gz", "rb") as stream:
                obs: Reservoir = pickle.load(stream)
            rows = []
            for cell in sorted(obs.samples):
                rows.extend(replay(problem, obs.samples[cell], obs.counts[cell]))
            atomic_json(stage / "mother-table.json", rows)
        atomic_json(
            stage / "complete.json",
            {
                "seal": seal,
                "task": asdict(task),
                "files": {p.name: _hash(p) for p in sorted(stage.iterdir()) if p.is_file()},
            },
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(dest)


def _worker(cases: Path, out: Path, seal: str, phase: str, task: Assignment, cpu: int) -> None:
    if cpu >= 0 and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    _run_one(cases, out, seal, phase, task, None, None)


def _dispatch(
    cases: Path,
    out: Path,
    seal: str,
    phase: str,
    tasks: list[Assignment],
    cpus: list[int],
) -> None:
    cap = min(len(cpus), _capacity(len(cpus)))
    if cap < len(cpus):
        raise RuntimeError("Resource gate cannot support selected CPUs")
    slots = cpus.copy()
    pending: dict[Future[None], int] = {}
    with ProcessPoolExecutor(max_workers=cap) as pool:
        for task in tasks:
            while not slots or _capacity(1) < 1:
                if not pending:
                    raise RuntimeError("Memory gate paused dispatch, resume the same shard")
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for job in done:
                    job.result()
                    slots.append(pending.pop(job))
            cpu = slots.pop()
            pending[pool.submit(_worker, cases, out, seal, phase, task, cpu)] = cpu
        for job in pending:
            job.result()


def _config(cases: Path, cpus: list[int], shard: int) -> dict:
    return {
        "source": _source(),
        "inputs": _hash(cases / "INPUT_RECEIPT.json"),
        "seeds": SEEDS,
        "matrix": [asdict(t) for t in _matrix(shard)],
        "budgets": BUDGETS,
        "cpus": cpus,
        "shard": shard,
        "init": "BILL_MOEAD",
    }


def _pack(out: Path, cfg: dict, seal: str) -> None:
    from geo_llm_scheduler.experiments.l3_statistics import analyze

    tasks = [Assignment(**t) for t in cfg["matrix"]]
    rows = _results(out, tasks, seal)
    atomic_json(out / "analysis.json", analyze(*rows))
    members = [out / "campaign.json", out / "baseline-complete.json", out / "analysis.json"]
    for phase in ("baseline", "replay"):
        members.extend(p for p in (out / phase).rglob("*") if p.is_file())
    manifest = {
        "source": cfg["source"],
        "seal": seal,
        "shard": cfg["shard"],
        "files": {
            p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": _hash(p)}
            for p in sorted(members)
        },
    }
    atomic_json(out / "MANIFEST.json", manifest)
    (out / "SHA256SUMS").write_text(
        "".join(f"{r['sha256']}  {p}\n" for p, r in manifest["files"].items()),
        encoding="utf-8",
    )


def _results(
    out: Path,
    tasks: list[Assignment],
    seal: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline, counterfactual = [], []
    for t in tasks:
        path = out / "baseline" / t.key
        _artifact_seal(path, seal, t, "baseline")
        baseline.append(_read(path / "result.json"))
        if t.arm != "FULL_M7":
            path = out / "replay" / t.key
            _artifact_seal(path, seal, t, "replay")
            counterfactual.extend(_read(path / "mother-table.json"))
    return baseline, counterfactual


def _fingerprints(out: Path, tasks: list[Assignment], seal: str) -> dict:
    blocks: dict[tuple[str, int], set[str]] = {}
    for t in tasks:
        path = out / "baseline" / t.key
        _artifact_seal(path, seal, t, "baseline")
        row = _read(path / "result.json")
        blocks.setdefault((t.instance, t.seed), set()).add(
            row["evidence"]["initialization_fingerprint"]
        )
    if any(len(f) != 1 for f in blocks.values()):
        raise ValueError("Paired initial populations or initial archives differ")
    return {f"{i}-{s}": next(iter(f)) for (i, s), f in blocks.items()}


def _pipeline(cases: Path, out: Path, cpus: list[int], shard: int, siblings: Path) -> None:
    from time import sleep

    out.mkdir(parents=True, exist_ok=True)
    with _lock(out / "locks" / "pipeline"):
        for instance in CASE_FILES:
            _case(cases, instance)
        cfg = _config(cases, cpus, shard)
        seal = digest(cfg)
        campaign = out / "campaign.json"
        if campaign.exists() and _read(campaign)["seal"] != seal:
            raise ValueError("Resume requires the same campaign and CPU allocation")
        atomic_json(campaign, {"config": cfg, "seal": seal})
        tasks = _matrix(shard)
        atomic_json(out / "status.json", {"phase": "baseline", "pid": os.getpid(), "seal": seal})
        _dispatch(cases, out, seal, "baseline", tasks, cpus)
        atomic_json(
            out / "baseline-complete.json",
            {
                "fingerprints": _fingerprints(out, tasks, seal),
                "exit_code": 0,
            },
        )
        atomic_json(out / "status.json", {"phase": "waiting_for_baseline", "pid": os.getpid()})
        while not (siblings / "baseline-complete.json").is_file():
            if (siblings / "failure.json").is_file():
                raise RuntimeError("Sibling baseline failed")
            sleep(10)
        if _read(siblings / "baseline-complete.json")["exit_code"] != 0:
            raise ValueError("Sibling baseline did not exit zero")
        atomic_json(out / "status.json", {"phase": "replay", "pid": os.getpid()})
        _dispatch(cases, out, seal, "replay", [t for t in tasks if t.arm != "FULL_M7"], cpus)
        _pack(out, cfg, seal)
        atomic_json(out / "exit.json", {"status": "complete", "exit_code": 0, "seal": seal})


def _smoke(cases: Path, out: Path, instance: str, seconds: float) -> None:
    from geo_llm_scheduler.experiments.l3_statistics import analyze

    tasks = [Assignment(instance, SEEDS[0], a) for a in ARMS]
    seal = digest({"smoke": instance, "seconds": seconds})
    for t in tasks:
        _run_one(cases, out, seal, "baseline", t, seconds, None)
    _fingerprints(out, tasks, seal)
    for t in tasks[:2]:
        _run_one(cases, out, seal, "replay", t, None, None)
    rows = _results(out, tasks, seal)
    if not rows[1]:
        raise ValueError("Smoke obtained no actual guided triggers")
    atomic_json(out / "analysis.json", analyze(*rows))


def _recover(campaign: Path, result: Path) -> None:
    from geo_llm_scheduler.experiments.l3_statistics import analyze

    baseline: list[dict[str, Any]] = []
    replays: list[dict[str, Any]] = []
    sources = set()
    for shard in range(2):
        src = campaign / f"node{shard}"
        manifest = _read(src / "MANIFEST.json")
        if (
            _read(src / "exit.json")
            != {
                "status": "complete",
                "exit_code": 0,
                "seal": manifest["seal"],
            }
            or manifest["shard"] != shard
        ):
            raise ValueError(f"Shard {shard} did not complete")
        sources.add(manifest["source"])
        for name, receipt in manifest["files"].items():
            p = src / name
            if p.stat().st_size != receipt["bytes"] or _hash(p) != receipt["sha256"]:
                raise ValueError(f"Corrupt result: {p}")
        b, r = _results(src, _matrix(shard), manifest["seal"])
        baseline.extend(b)
        replays.extend(r)
    if len(sources) != 1:
        raise ValueError("Shards used different versions")
    atomic_json(result, analyze(baseline, replays))


def main() -> None:
    """Execute a full shard, perform a frozen-input smoke, or verify and merge recovered results."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("pipeline", "smoke"):
        command = sub.add_parser(mode)
        command.add_argument("cases", type=Path)
        command.add_argument("output", type=Path)
        if mode == "pipeline":
            command.add_argument("shard", type=int, choices=(0, 1))
            command.add_argument("cpus", type=int, nargs="+")
        else:
            command.add_argument("--seconds", type=float, default=42)
            command.add_argument("--instance", default="mx_n050_f01_r03")
    recovery = sub.add_parser("recover")
    recovery.add_argument("campaign", type=Path)
    recovery.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.command == "recover":
        _recover(args.campaign, args.result)
    elif args.command == "smoke":
        _smoke(args.cases, args.output, args.instance, args.seconds)
    else:
        if sys.platform != "linux" or shutil.disk_usage(args.output.parent).free < 15 * 2**30:
            raise RuntimeError("Pipeline requires Linux and 15 GiB free campaign storage")
        try:
            _pipeline(
                args.cases,
                args.output,
                args.cpus,
                args.shard,
                args.output.parent / f"node{1 - args.shard}",
            )
        except Exception as exc:
            atomic_json(
                args.output / "failure.json", {"type": type(exc).__name__, "error": str(exc)}
            )
            raise


if __name__ == "__main__":
    main()
