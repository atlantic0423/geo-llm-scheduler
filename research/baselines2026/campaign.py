"""Local, offline Dev30 campaign for external baselines and v3 ablations."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import Candidate, PowerModel, ProblemInstance
from geo_llm_scheduler.engine.evaluation import CommitDeadlineReached, EvaluationGateway
from geo_llm_scheduler.engine.run import run
from geo_llm_scheduler.experiments.classic_baselines import run_classic
from geo_llm_scheduler.experiments.component_random import arm_config, charged_initializer
from geo_llm_scheduler.experiments.nsga2 import run_nsga2
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.utils.rng import RNGManager
from research.baselines2026 import (
    _agoea,
    _bb_spaces,
    _cmoea_ts,
    _drl_lsh,
    _masked_ppo,
    _memetic,
    _mlsm,
    _q_alns,
    _r2d_ego,
    _sas,
    _tmoea,
)
from research.baselines2026._baseline_common import ExactRun
from research.i05.resources import bind_worker, check_workers, output_lock
from research.npgls import phase2_campaign as pc
from research.npgls.v3_ablation6 import (
    DEFAULT_SEEDS,
    V3_ALL_ABLATION_ARMS,
    V3_NEW_ABLATION_ARMS,
    ablation_spec,
    run_v3_ablation_arm,
)

CLASSIC_ARMS = ("EXT_MOEAD", "EXT_NSGAII", "EXT_SPEA2", "EXT_EPS_IBEA")
NEW_BASELINE_ARMS = (
    "EJOR_MASKED_PPO",
    "EJOR_Q_ALNS",
    "EJOR_DRL_LSH",
    "EJOR_MLSM",
    "EJOR_BB_SPACES",
    "EJOR_BCMS",
    "TEVC_R2D_EGO",
    "TEVC_CMOEA_TS",
    "TEVC_SAS_RELATION",
    "TEVC_TIEA",
    "TEVC_TMOEA",
    "TEVC_AGOEA",
)
DEFAULT_ARMS = (*NEW_BASELINE_ARMS, *CLASSIC_ARMS, *V3_NEW_ABLATION_ARMS)
_DATASET = "stress_bench_v2_dev_20261129"
_ROOT = Path(__file__).resolve().parents[2]
_BUCKETS = ("raw", "p1", "pulse", "tail", "front")


@dataclass(frozen=True)
class _Run:
    case: str
    size: int
    instance_sha: str
    arm: str
    seed: int
    seconds: float
    initial_hash: str | None = None

    @property
    def filename(self) -> str:
        return f"dev30_oof__{self.case}-{self.seed}-{self.arm}.json"


def _safe_path(path: Path, label: str) -> Path:
    for part in path.absolute().parts:
        if "frozen" in part.lower() or "blind" in part.lower():
            raise ValueError(f"Frozen/blind paths are forbidden for {label}")
    return pc._assert_public_path(path, label)


def _manifest(root: Path) -> dict[str, str]:
    path = _safe_path(root / "manifest.json", "manifest")
    if path.parent != root:
        raise ValueError("Public manifest escaped the dataset directory")
    rows = pc._read(path)["inputs"]
    if not isinstance(rows, dict):
        raise ValueError("Malformed public manifest")
    return rows


def _load_public(root: Path, group: str, case: str, expected: str) -> ProblemInstance:
    if group not in ("contract_28", "dev_30") or re.fullmatch(r"[A-Za-z0-9_-]+", case) is None:
        raise ValueError("Invalid public dataset member")
    path = _safe_path(root / group / f"{case}.json", "instance")
    if path.parent != root / group:
        raise ValueError("Instance escaped its public dataset folder")
    if pc.digest(path) != expected:
        raise ValueError(f"Public input SHA mismatch for {case}")
    return replace(load_instance(path), power_model=PowerModel(*pc.POWER))


def _matrix(
    root: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
    cases: Sequence[str],
    seconds: float | None,
) -> list[_Run]:
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Wall-clock override must be finite and positive")
    for label, values in (("arms", arms), ("seeds", seeds), ("instances", cases)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"Expected unique, nonempty {label}")
    choices = (*DEFAULT_ARMS, *V3_ALL_ABLATION_ARMS)
    if any(arm not in choices for arm in arms) or any(case not in pc.DEV30_CASES for case in cases):
        raise ValueError("Invalid arm or public Dev30 case")
    hashes = _manifest(root)
    units: list[_Run] = []
    for case in cases:
        sha = hashes[f"dev_30/{case}.json"]
        problem = _load_public(root, "dev_30", case, sha)
        size = int(case.split("_")[1])
        if len(problem.jobs) != size:
            raise ValueError(f"Unexpected instance size for {case}")
        budget = seconds if seconds is not None else float(pc.BUDGET[size])
        units.extend(_Run(case, size, sha, arm, seed, budget) for seed in seeds for arm in arms)
    return sorted(units, key=lambda u: (-u.seconds, u.case, u.seed, u.arm))


def _classic(
    problem: ProblemInstance, arm: str, seed: int, seconds: float
) -> tuple[dict[str, Any], list[Candidate]]:
    started = perf_counter()
    cutoff = started + seconds
    config = arm_config(arm, seed, seconds)
    evidence: dict[str, Any] = {}
    factory = charged_initializer(problem, config, arm, evidence)
    last: dict[str, float] = {}
    gateway: EvaluationGateway | None = None

    def observe(_event: str, data: dict[str, Any]) -> None:
        if "candidate" in data:
            last["raw"] = accepted_at - started

    accepted_at = started

    def guard() -> bool:
        nonlocal accepted_at
        accepted_at = perf_counter()
        return accepted_at < cutoff

    def initialize(gw: EvaluationGateway, streams: RNGManager) -> list[Candidate]:
        nonlocal gateway
        gateway = gw
        gw.commit_guard = guard
        return factory(gw, streams)

    stop = "engine"
    try:
        if arm == "EXT_MOEAD":
            run(problem, config, initializer=initialize, observer=observe, retain_trace=False)
        elif arm == "EXT_NSGAII":
            run_nsga2(problem, config, initializer=initialize, observer=observe, retain_trace=False)
        else:
            run_classic(problem, config, arm.removeprefix("EXT_"), initialize, observer=observe)
    except CommitDeadlineReached:
        stop = "deadline_guard"
    elapsed = perf_counter() - started
    if gateway is None:
        raise RuntimeError("No evaluation gateway")
    init = gateway.seconds["initialization"]
    return {
        "elapsed_s": elapsed,
        "raw_cutoff_s": seconds,
        "seconds": dict(
            init=init,
            evo=max(0.0, elapsed - init),
            ls=0.0,
            p1=0.0,
            pulse=0.0,
            terminal_lp=0.0,
            other=0.0,
        ),
        "initialization_policy": evidence.get("policy"),
        "initialization_sha256": evidence.get("initial_population_sha256"),
        "raw_stop": stop,
        "raw_exact": gateway.counts["exact"],
        "raw_late_uncommitted": gateway.counts["late_uncommitted"],
        "last_commit": last,
        "commits_after_deadline": int(last.get("raw", 0.0) >= seconds),
        "counts": dict(gateway.counts),
        "evaluation_seconds": dict(gateway.seconds),
    }, list(gateway.archive.members)


def _shared(state: ExactRun, seed: int, expected: str) -> str:
    cfg = arm_config("EXT_MOEAD", seed, state.seconds)
    evidence: dict[str, Any] = {}
    init = charged_initializer(state.problem, cfg, "EXT_MOEAD", evidence)
    state.initial = init(state.gateway, RNGManager(seed))
    if (
        evidence["policy"] != "random"
        or len(state.initial) != 100
        or evidence["initial_population_sha256"] != expected
    ):
        raise ValueError("Classic initialization fingerprint mismatch")
    state.init_seconds = state.clock() - state.started
    return str(evidence["initial_population_sha256"])


def run_baseline(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    seconds: float,
    *,
    initial_hash: str | None = None,
    progress: Path | None = None,
    max_steps: int | None = None,
    clock: Callable[[], float] = perf_counter,
) -> tuple[dict[str, Any], list[Candidate]]:
    """Run an implemented paper adaptation with an optional deterministic test cap."""
    if arm not in NEW_BASELINE_ARMS:
        raise ValueError(f"Unknown paper adaptation {arm}")
    state = ExactRun(problem, seed, seconds, max_steps, clock)
    if initial_hash is not None:
        _shared(state, seed, initial_hash)
        if progress is not None:

            def beat(count: int) -> None:
                pc._atomic_write_json(
                    progress,
                    dict(
                        pid=os.getpid(),
                        arm=arm,
                        seed=seed,
                        initial=initial_hash,
                        exact=count,
                        elapsed=clock() - state.started,
                    ),
                )

            state.heartbeat = beat
    diagnostics: dict[str, Any] = {}
    reason = "budget_or_step_limit"
    try:
        if arm == "EJOR_MASKED_PPO":
            _masked_ppo.search(state, diagnostics)
        elif arm == "EJOR_Q_ALNS":
            _q_alns.search(state, diagnostics)
        elif arm == "EJOR_DRL_LSH":
            _drl_lsh.search(state, diagnostics)
        elif arm == "EJOR_BB_SPACES":
            _bb_spaces.search(state, diagnostics)
        elif arm == "EJOR_BCMS":
            _memetic.bcms(state, diagnostics)
        elif arm == "TEVC_CMOEA_TS":
            _cmoea_ts.search(state, seed, diagnostics)
        elif arm == "TEVC_SAS_RELATION":
            _sas.search(state, seed, diagnostics)
        elif arm == "TEVC_AGOEA":
            _agoea.search(state, seed, diagnostics)
        elif arm == "TEVC_TMOEA":
            _tmoea.search(state, diagnostics)
        elif arm == "TEVC_TIEA":
            _memetic.tiea(state, diagnostics)
        elif arm == "EJOR_MLSM":
            _mlsm.search(state, diagnostics)
        else:
            _r2d_ego.search(state, seed, diagnostics)
    except CommitDeadlineReached:
        reason = "deadline_guard"
    ledger, front = state.output(reason, diagnostics)
    if initial_hash is not None:
        ledger.update(
            initialization_sha256=initial_hash,
            initialization_policy="random",
            shared_count=len(state.initial),
        )
    return ledger, front


def _resident_memory() -> tuple[int | None, int | None]:
    if sys.platform == "linux":
        import resource

        resident_pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE"), (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                *(
                    (name, ctypes.c_size_t)
                    for name in (
                        "PeakWorkingSetSize",
                        "WorkingSetSize",
                        "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage",
                        "PagefileUsage",
                        "PeakPagefileUsage",
                    )
                ),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo(
            wintypes.HANDLE(kernel.GetCurrentProcess()), ctypes.byref(counters), counters.cb
        ):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    return None, None


def _settings(unit: _Run, source: str) -> dict[str, Any]:
    return dict(
        **({"classic_population": unit.initial_hash} if unit.initial_hash else {}),
        suite="dev30_oof",
        case=unit.case,
        arm=unit.arm,
        seed=unit.seed,
        budget=unit.seconds,
        power=list(pc.POWER),
        input=unit.instance_sha,
        source=source,
        ablation_spec=ablation_spec(unit.arm) if unit.arm in V3_ALL_ABLATION_ARMS else None,
    )


def _verify(problem: ProblemInstance, payload: dict[str, Any]) -> int:
    if not payload["front"] or payload["ledger"]["commits_after_deadline"]:
        raise ValueError("Empty exact front or late commit")
    expected = payload["settings"].get("classic_population")
    if expected and (
        payload["ledger"].get("initialization_sha256") != expected
        or payload["ledger"]["counts"].get("exact:pure_random_initialization") != 100
    ):
        raise ValueError("Missing shared population evidence")
    checks = 0
    for bucket in _BUCKETS:
        for row in payload[bucket]:
            pc._candidate(problem, row, structural=False)
            checks += 1
    for pulse in payload["ledger"].get("pulses", ()):
        for root in pulse["roots"]:
            if root.get("admitted"):
                for field in ("anchor", "primal"):
                    pc._candidate(problem, root[field], structural=False)
                    checks += 1
    return checks


def _case(root: Path, output: Path, source: str, unit: _Run, verify_only: bool) -> dict[str, Any]:
    problem = _load_public(root, "dev_30", unit.case, unit.instance_sha)
    target = _safe_path(output / "runs" / unit.filename, "result")
    settings = _settings(unit, source)
    config_hash = pc._sha_json(settings)
    if target.is_file():
        payload = pc._read(target)
        if (
            payload.pop("sha256") != pc._sha_json(payload)
            or payload["config_sha256"] != config_hash
        ):
            raise ValueError(f"Damaged or incompatible checkpoint {target.name}")
        _verify(problem, payload)
        return dict(payload["ledger"], resumed=True)
    if verify_only:
        raise FileNotFoundError(target)
    if unit.arm in V3_ALL_ABLATION_ARMS:
        ledger, raw, p1, pulse, tail, front = run_v3_ablation_arm(
            problem, unit.arm, unit.seed, unit.seconds
        )
    else:
        if unit.arm in CLASSIC_ARMS:
            ledger, front = _classic(problem, unit.arm, unit.seed, unit.seconds)
        else:
            ledger, front = run_baseline(
                problem,
                unit.arm,
                unit.seed,
                unit.seconds,
                initial_hash=unit.initial_hash,
                progress=output / "progress" / unit.filename,
            )
        raw, p1, pulse, tail = front, [], [], []
    resident, peak = _resident_memory()
    ledger.update(
        arm=unit.arm,
        case=unit.case,
        seed=unit.seed,
        budget_s=unit.seconds,
        suite="dev30_oof",
        rss_at_finish_bytes=resident,
        peak_worker_rss_bytes=peak,
    )
    payload = dict(
        settings=settings,
        config_sha256=config_hash,
        ledger=ledger,
        raw=[pc._row(c) for c in raw],
        p1=[pc._row(c) for c in p1],
        pulse=[pc._row(c) for c in pulse],
        tail=[pc._row(c) for c in tail],
        front=[pc._row(c) for c in front],
    )
    ledger.update(
        independent_exact=_verify(problem, payload),
        independent_front_checked=len(front),
        independent_max_error=0.0,
    )
    pc._atomic_write_json(target, dict(payload, sha256=pc._sha_json(payload)))
    return dict(ledger, resumed=False)


def _initialize_worker(pins: Any) -> None:
    bind_worker(pins.get())


def _source() -> tuple[str, str]:
    paths = sorted(p for folder in ("research", "src") for p in (_ROOT / folder).rglob("*.py"))
    source = {p.relative_to(_ROOT).as_posix(): pc.digest(p) for p in paths}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    return commit, pc._sha_json(source)


def main() -> None:
    """Plan, execute or independently replay a public, resumable campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("outputs") / _DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--instances", nargs="+", default=pc.DEV30_CASES)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--classic-fingerprints", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpus", nargs="+", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root, out = _safe_path(args.dev, "data"), _safe_path(args.output, "output")
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("Campaign output must be separate from the dataset")
    units = _matrix(root, args.arms, args.seeds, args.instances, args.seconds)
    if args.classic_fingerprints:
        if not set(args.arms) <= set(NEW_BASELINE_ARMS):
            raise ValueError("Shared initialization only for journal arms")
        hashes = pc._read(_safe_path(args.classic_fingerprints, "fingerprints"))
        units = [replace(u, initial_hash=hashes[f"{u.case}-{u.seed}"]) for u in units]
        if not all(re.fullmatch("[a-f0-9]{64}", u.initial_hash or "") for u in units):
            raise ValueError("Invalid initialization fingerprints")
        _safe_path(out / "progress", "heartbeat directory").mkdir(parents=True, exist_ok=True)
    if args.cpus is not None and sys.platform != "linux":
        raise ValueError("Explicit physical-core pinning is supported on Linux")
    pins = check_workers(args.workers, args.cpus)
    commit, source = _source()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    out.mkdir(parents=True, exist_ok=True)
    _safe_path(out / "runs", "result directory")
    with output_lock(_safe_path(out / ".campaign.lock", "lock")):
        plan = dict(
            source_commit=commit,
            source_sha256=source,
            public_manifest_sha256=pc.digest(root / "manifest.json"),
            workers=args.workers,
            cores=pins,
            units=[_settings(unit, source) for unit in units],
        )
        if args.preflight:
            checks = []
            for case in args.instances:
                unit = next(u for u in units if u.case == case)
                problem = _load_public(root, "dev_30", case, unit.instance_sha)
                if unit.initial_hash:
                    for item in {u.seed: u for u in units if u.case == case}.values():
                        assert item.initial_hash
                        state = ExactRun(problem, item.seed, item.seconds, 1)
                        fingerprint = _shared(state, item.seed, item.initial_hash)
                        for sample in (0, 49, 99):
                            pc._candidate(problem, pc._row(state.initial[sample]))
                        checks.append(
                            dict(
                                case=case,
                                seed=item.seed,
                                initial_sha256=fingerprint,
                                exact_samples=3,
                            )
                        )
                    continue
                state = ExactRun(problem, unit.seed, 5.0, 1)
                candidate = state.evaluate(state.random_genome(), "preflight")
                row = pc._row(candidate)
                pc._candidate(problem, row)
                checks.append(
                    dict(
                        case=case,
                        seed=unit.seed,
                        initial_sha256=pc._sha_json(row),
                        objectives=candidate.evaluation.objectives,
                    )
                )
            plan["independent_exact_samples"] = checks
            pc._atomic_write_json(out / "preflight.json", plan)
            print(json.dumps(dict(preflight=True, runs=len(units), workers=args.workers)))
            return
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        for cpu in pins:
            queue.put(cpu if sys.platform == "linux" else None)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_initialize_worker,
            initargs=(queue,),
        ) as pool:
            futures = {
                pool.submit(_case, root, out, source, unit, args.verify_only): unit
                for unit in units
            }
            for future in as_completed(futures):
                unit = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    raise RuntimeError(f"Failed {unit.filename}") from error
                print(
                    json.dumps(
                        {
                            k: result[k]
                            for k in (
                                "arm",
                                "case",
                                "seed",
                                "elapsed_s",
                                "raw_exact",
                                "independent_front_checked",
                                "rss_at_finish_bytes",
                                "peak_worker_rss_bytes",
                                "resumed",
                                "commits_after_deadline",
                            )
                        }
                    ),
                    flush=True,
                )
        pc._atomic_write_json(out / "campaign.json", plan)
        files = [out / "campaign.json", *(out / "runs" / unit.filename for unit in units)]
        sums = "".join(f"{pc.digest(p)}  {p.relative_to(out).as_posix()}\n" for p in sorted(files))
        target = _safe_path(out / "SHA256SUMS", "checksums")
        temporary = target.with_suffix(".tmp")
        _safe_path(temporary, "temporary checksums")
        temporary.write_text(sums, encoding="utf-8", newline="\n")
        os.replace(temporary, target)


if __name__ == "__main__":
    main()
