"""Run the frozen upper-v2 single-CPU performance gate on public train instances."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]
import torch

import geo_llm_scheduler
from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.upper_v2_policy import (
    NewPoolZero,
    PurePriorA,
    ResidualRLPolicy,
    UpperV2,
)
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import Boundary, SpatialHooks

ARMS = ("v2fast", "a", "zero", "rl")
SIZES = (50, 100, 200)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
SEED = 31002
GIB = 1024**3
WORKTREE = Path(__file__).resolve().parents[1]


def _macro_capable(problem: ProblemInstance) -> bool:
    domain = SpatialDomain(problem)
    return len(domain.routing_regions) > 1 and sum(len(g) > 1 for g in domain.groups) >= 2


def _fixtures(root: Path) -> dict[int, dict[str, Any]]:
    """Freeze the first size-appropriate, macro-capable train input in byte-hash order."""
    index = json.loads((root / "train_index.json").read_bytes())
    rows = index["splits"]["train"]
    result = {}
    for size in SIZES:
        choices = sorted(
            (row for row in rows if row["jobs"] == size), key=lambda row: row["sha256"]
        )
        for row in choices:
            path = (root / row["input"]).resolve()
            if not path.is_relative_to((root / "inputs/train").resolve()):
                raise ValueError("Training index pointed outside the permitted split")
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_sha != row["sha256"]:
                raise ValueError("Frozen public train input SHA mismatch")
            problem = load_instance(path)
            if len(problem.jobs) != size:
                raise ValueError("Frozen public train input size mismatch")
            if size == 200 and not _macro_capable(problem):
                continue
            result[size] = dict(
                path=str(path),
                sha256=actual_sha,
                jobs=size,
                regions=len(problem.regions),
                machines=len(problem.instances),
            )
            break
        else:
            raise ValueError(f"Missing eligible public train fixture for {size}")
    return result


def _controller(arm: str) -> UpperV2:
    if arm == "a":
        return UpperV2(PurePriorA())
    if arm == "zero":
        return UpperV2(NewPoolZero())
    if arm == "rl":
        return UpperV2(ResidualRLPolicy(SEED))
    raise ValueError("Unrecognized upper-v2 scorer")


def _sample(process: psutil.Process) -> tuple[int, int]:
    memory = process.memory_info()
    return int(memory.rss), int(getattr(memory, "peak_wset", memory.rss))


def _bench(
    problem: ProblemInstance, arm: str, draws: int, *, replay: bool, long: bool
) -> dict[str, Any]:
    control = _controller(arm) if arm != "v2fast" else None
    legacy = replay or control is None
    signature = hashlib.sha256()
    process = psutil.Process()
    samples = []
    start_rss, peak_start = _sample(process)

    def boundary(view: Boundary) -> None:
        if replay and control is not None:
            # Run the actual menu/scorer path, then replay the ordinary v2fast action.
            control.propose(view.members, view.front, view.frame, view.draws, view.exact)
        if long and view.draws % 1024 == 0:
            rss, peak = _sample(process)
            assert control is not None
            samples.append(
                dict(
                    draws=view.draws,
                    rss=rss,
                    peak=peak,
                    cached_parents=control.features.cached_parents,
                    retained_observations=len(control.observations.rows),
                )
            )

    def proposal(row: dict[str, Any], front: list[tuple[float, float]]) -> None:
        # Both replay arms pay identical digest instrumentation on identical transactions.
        signature.update(
            repr(
                (
                    row["parent"],
                    row["child"],
                    row["family"],
                    row["operator"],
                    row["outcome"],
                    row.get("evicted"),
                    row.get("exact"),
                    row.get("parent_guard_rejected"),
                    front,
                )
            ).encode("ascii")
        )

    callback: Callable[[Boundary], None] | None = boundary if replay or long else None
    start = perf_counter()
    result = search_spatial(
        problem,
        SEED,
        3600.0,
        est_only=True,
        optimize_est=True,
        protect_macro_parent_slots=True,
        defer_archive_diagnostics=True,
        compact_seen=True,
        retain_proposal_trace=False,
        max_proposals=draws,
        macro_selector=StateTrigger() if legacy else None,
        upper_hooks=SpatialHooks(control, observe_only=legacy, on_boundary=callback),
        on_proposal=proposal if replay else None,
    )
    wall = perf_counter() - start
    end_rss, peak = _sample(process)
    completed = result["counts"]["proposal_draws"]
    if completed != draws or result["stop"] != "proposal_limit":
        raise RuntimeError(f"Fixed draw budget incomplete: {completed}/{draws}, {result['stop']}")
    evaluations = result["counts"]["evaluated_skeletons"] - len(result["initialization"])
    actions = result["action_families"]
    audit = 0
    for c in result["archive"]:
        ms = tuple(c["ms"])
        os_order = tuple(c.get("os", (i // 2 for i in range(len(ms)))))
        score = evaluate(problem, Genotype(ms, os_order), Schedule(tuple(c["starts"])))
        if not score.feasible or (score.flow, score.bill, score.tou, score.demand) != (
            c["flow"],
            c["bill"],
            c["tou"],
            tuple(c["demand"]),
        ):
            raise AssertionError("Independent terminal exact audit disagreed")
        audit += 1
    return dict(
        wall_seconds=wall,
        draws=draws,
        draws_per_s=draws / wall,
        evaluations=evaluations,
        unique_ms_per_s=evaluations / wall,
        exact=result["exact_scoring_count"],
        initial_exact=result["counts"]["bill4_exact_trials"] + len(result["initialization"]),
        start_rss=start_rss,
        end_rss=end_rss,
        peak_rss=peak,
        peak_before=peak_start,
        action_families=actions,
        replay_sha256=signature.hexdigest() if replay else None,
        trajectory_counts=result["counts"],
        archive_audited=audit,
        samples=samples,
    )


def _worker(args: argparse.Namespace) -> None:
    process = psutil.Process()
    process.cpu_affinity([args.cpu])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = load_instance(args.instance)
    if args.warmup:
        _bench(p, args.arm, args.warmup, replay=args.replay, long=False)
    print(
        json.dumps(
            _bench(p, args.arm, args.draws, replay=args.replay, long=args.long), allow_nan=False
        )
    )


def _store(receipt: Path, data: dict[str, Any]) -> None:
    tmp = receipt.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(receipt)


def _group_stats(replay: list[Any], end_to_end: list[Any]) -> dict[str, Any]:
    pair_cost = [
        1000 * (r["rl"]["wall_seconds"] - r["v2fast"]["wall_seconds"]) / r["rl"]["draws"]
        for r in replay
    ]
    output: dict[str, Any] = {}
    for arm in ARMS:
        throughput = [r[arm]["unique_ms_per_s"] for r in end_to_end]
        paired_ratio = [
            r[arm]["unique_ms_per_s"] / r["v2fast"]["unique_ms_per_s"] for r in end_to_end
        ]
        output[arm] = dict(
            unique_ms_per_s=median(throughput),
            ratio=median(paired_ratio),
            draws_per_s=median(r[arm]["draws_per_s"] for r in end_to_end),
            max_rss=max(r[arm]["peak_rss"] for r in end_to_end),
            median_exact=median(r[arm]["exact"] for r in end_to_end),
        )
    return dict(
        replay_ms_per_draw=median(pair_cost),
        replay_p90_ms_per_draw=float(np.quantile(pair_cost, 0.9)),
        replay_peak_rss=max(r[a]["peak_rss"] for r in replay for a in ("rl", "v2fast")),
        replay_pass=median(pair_cost) < 0.5,
        throughput_pass=all(r["ratio"] >= 0.85 for r in output.values()),
        memory_pass=(
            max(
                max(r[a]["peak_rss"] for r in replay for a in ("rl", "v2fast")),
                max(r["max_rss"] for r in output.values()),
            )
            < 2 * GIB
        ),
        arms=output,
    )


def _source_fingerprint() -> dict[str, str]:
    src = WORKTREE / "src/geo_llm_scheduler/neural_timing"
    paths = (*sorted(src.glob("upper_v2_*.py")), src / "spatial_search.py", Path(__file__))
    return {str(p.relative_to(WORKTREE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _matrix(args: argparse.Namespace) -> int:
    if args.draws < 4096 or args.repeats != 5 or args.long_draws <= args.draws:
        raise ValueError("G0 requires five repeats, at least 4096 draws, and a longer 200-job run")
    fixtures = _fixtures(args.train_root)
    data: dict[str, Any] = dict(
        state="running",
        draws=args.draws,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=SEED,
        cpu=args.cpu,
        single_cpu_affinity=[args.cpu],
        thread_environment={name: os.environ[name] for name in THREAD_VARS},
        source=_source_fingerprint(),
        code_base=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True
        ).strip(),
        train_index_sha256=hashlib.sha256(
            (args.train_root / "train_index.json").read_bytes()
        ).hexdigest(),
        inputs=fixtures,
        replay={},
        end_to_end={},
        summary={},
    )

    def invoke(
        size: int, arm: str, draws: int, *, replay: bool = False, long: bool = False
    ) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-B",
            __file__,
            "--worker",
            "--cpu",
            str(args.cpu),
            "--instance",
            fixtures[size]["path"],
            "--arm",
            arm,
            "--draws",
            str(draws),
            "--warmup",
            str(args.warmup),
        ]
        if replay:
            cmd.append("--replay")
        if long:
            cmd.append("--long")
        return json.loads(subprocess.check_output(cmd, cwd=WORKTREE, text=True, encoding="utf-8"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    _store(args.out, data)
    try:
        for size in SIZES:
            rkey = str(size)
            replay_rows: list[Any] = []
            full_rows: list[Any] = []
            data["replay"][rkey] = replay_rows
            data["end_to_end"][rkey] = full_rows
            for i in range(args.repeats):
                pair = ("v2fast", "rl") if i % 2 == 0 else ("rl", "v2fast")
                replays = {arm: invoke(size, arm, args.draws, replay=True) for arm in pair}
                a, b = replays["v2fast"], replays["rl"]
                if (a["replay_sha256"], a["trajectory_counts"], a["exact"]) != (
                    b["replay_sha256"],
                    b["trajectory_counts"],
                    b["exact"],
                ):
                    raise AssertionError("Controlled replay compared different transactions")
                replay_rows.append(replays)
                order = ARMS if i % 2 == 0 else ARMS[::-1]
                full_rows.append({arm: invoke(size, arm, args.draws) for arm in order})
                _store(args.out, data)
                print(f"{size}: {i + 1}/{args.repeats} paired repeats", flush=True)
            data["summary"][rkey] = _group_stats(replay_rows, full_rows)
            _store(args.out, data)
        long = invoke(200, "rl", args.long_draws, long=True)
        data["long_200"] = long
        long_ok = long["peak_rss"] < 2 * GIB and all(
            row["cached_parents"] <= 32 and row["retained_observations"] <= 128
            for row in long["samples"]
        )
        data["long_pass"] = long_ok
        data["passed"] = long_ok and all(
            row["memory_pass"] and row["replay_pass"] and row["throughput_pass"]
            for row in data["summary"].values()
        )
        data["state"] = "complete"
        _store(args.out, data)
    except BaseException as exc:
        data["state"], data["error"] = "failed", repr(exc)
        _store(args.out, data)
        raise
    return 0 if data["passed"] else 2


def main() -> int:
    """Validate process isolation, then run a single worker or the serial matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--long-draws", type=int, default=16384)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--instance", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    assert geo_llm_scheduler.__file__ is not None
    if not Path(geo_llm_scheduler.__file__).resolve().is_relative_to(WORKTREE / "src"):
        raise RuntimeError("Imported scheduler code outside the target worktree")
    if any(os.environ.get(name) != "1" for name in THREAD_VARS):
        raise RuntimeError(f"Set single-thread environment variables: {', '.join(THREAD_VARS)}")
    if args.worker:
        if args.instance is None or args.arm is None:
            parser.error("--worker requires --instance and --arm")
        _worker(args)
        return 0
    if args.out is None or args.train_root is None:
        parser.error("--train-root and --out are required")
    return _matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
