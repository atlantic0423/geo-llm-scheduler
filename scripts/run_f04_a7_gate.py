"""F04 paired development gate on the three explicitly allowed public instances."""

from __future__ import annotations

import csv
import ctypes
import itertools
import json
import os
import pickle
import platform
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

import _neural_timing
import torch
from run_terminal_chained_a7 import (
    CPU,
    DEV,
    HISTORY,
    NATIVE,
    ROOT,
    SEEDS,
    THREADS,
    WEIGHTS,
    audit_members,
    candidate,
    git,
    historical_prefix,
    metrics,
    persist_snapshot,
    publish,
    sha,
    spatial_args,
    view,
)

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.terminal_a7_replay import replay_a7
from geo_llm_scheduler.neural_timing.terminal_refine import (
    extend_terminal_refinement,
    refine_archive,
)
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot
from geo_llm_scheduler.utils.numeric import TOL

OUT = ROOT / "outputs/terminal_chained_a7_f04_gate_20261204"
BASE = "1545f05b8fb741cb05a49771c73e1805cbf384c6"
CASES = ("F04_50", "F04_100", "F08_100")
SHARES = (1.0, 0.8, 0.7)
OFFLINE = ("P1_full", "P1_80_A7_20", "P1_70_A7_30")
ONLINE = ("P1_full_then_reclaim", "Trunc_then_reclaim", "Trunc_A7_3s_then_reclaim")
# Fixed before results. Entries are paired per case/seed and compared against both controls.
BILL_MARGIN = 0.01
HV_TOL = 1e-9


def bind() -> None:
    """Set and read back the frozen Windows single-core runtime settings."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = ctypes.c_void_p
    api.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    api.GetProcessAffinityMask.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    )
    handle = api.GetCurrentProcess()
    actual, system = ctypes.c_size_t(), ctypes.c_size_t()
    assert api.SetProcessAffinityMask(handle, 1 << CPU)
    assert api.GetProcessAffinityMask(handle, ctypes.byref(actual), ctypes.byref(system))
    assert actual.value == 1 << CPU
    assert all(os.environ.get(name) == "1" for name in THREADS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1


def checked_pass1(
    problem: ProblemInstance, sources: Archive, ledger: dict[str, Any], deadline: float
) -> int:
    """Independently rescore Pass 1 work, including exact work cut before submission."""
    checked = 0
    for call in ledger["calls"]:
        if call.get("phase") == "pass2":
            continue
        incumbent = sources.members[call["source"]]
        for row in call["candidates"]:
            schedule = Schedule(tuple(row["starts"]))
            assert all(
                a == b or op in row["selected"]
                for op, (a, b) in enumerate(
                    zip(schedule.starts, incumbent.schedule.starts, strict=True)
                )
            )
            score = evaluate(problem, incumbent.genotype, schedule)
            assert score.feasible == row["feasible"]
            if score.feasible:
                assert (score.flow, score.bill, score.tou, score.demand) == (
                    row["flow"],
                    row["bill"],
                    row["tou"],
                    tuple(row["demand"]),
                )
            if row["outcome"] in ("inserted", "rejected"):
                assert row["completed_s"] < deadline
            checked += 1
    return checked


def chain_metrics(ledger: dict[str, Any], cap: float) -> dict[str, Any]:
    """Count actual calls and tight physical objective admissions."""
    calls = [call for call in ledger["calls"] if call.get("phase") == "pass2"]
    rows = [row for call in calls for row in call["candidates"]]
    tight = [row for row in rows if row.get("flow", float("inf")) <= cap + TOL.time]
    return dict(
        seconds=ledger.get("pass2_elapsed_s", 0.0),
        allotted_s=(ledger["pass2_deadline_s"] - ledger["pass2_start_s"])
        if "pass2_deadline_s" in ledger
        else 0.0,
        overrun_s=ledger.get("pass2_overrun_s", 0.0),
        entered=ledger.get("pass2_entered", False),
        modes=list(dict.fromkeys(call["mode"] for call in calls)),
        roots=len({call["chain_id"] for call in calls}),
        exact=len(rows),
        tight_exact=len(tight),
        inserted=sum(row["outcome"] == "inserted" for row in rows),
        tight_inserted=sum(row["outcome"] == "inserted" for row in tight),
        late_uncommitted=sum(row["outcome"] in ("deadline", "pass2_deadline") for row in rows),
        guard_uncommitted=sum(row["outcome"] == "pass2_guard" for row in rows),
        calls=len(calls),
    )


def read_json(path: Path) -> Any:
    """Read one persisted campaign artifact."""
    return json.loads(path.read_bytes())


def offline(
    case: str, problem: ProblemInstance, frame: dict[str, Any], cap: float
) -> dict[str, Any]:
    """Run three equal-tail arms from the certified historical 95-percent archive."""
    initial, digest, before = historical_prefix(case, problem)
    budget = {50: 30.0, 100: 60.0}[len(problem.jobs)]
    assert before["cutoff_s"] == budget * 19
    arms = {}
    for name, share in zip(OFFLINE, SHARES, strict=True):
        print(f"  {name}", flush=True)
        began = perf_counter()

        def elapsed() -> float:
            return perf_counter() - began

        pass1, ledger, pass1_events = refine_archive(
            problem,
            initial,
            Random(derive(SEEDS[0], "step4-terminal")),
            elapsed,
            budget,
            pass1_budget_share=share,
        )
        pass1_end = ledger["finished_s"]
        final, chain_events, replayed = pass1, [], 0
        if share < 1:
            final, chain_events, checks = extend_terminal_refinement(
                problem,
                pass1,
                elapsed,
                budget,
                ledger,
                chained_a7_seconds=budget * (1 - share),
            )
            replay, replayed = replay_a7(problem, pass1, ledger, chain_events)
            assert (replay.members, replay.attempts, replay.insertions, replayed) == (
                final.members,
                final.attempts,
                final.insertions,
                checks,
            )
        checked = checked_pass1(problem, initial, ledger, ledger.get("pass1_cutoff_s", budget))
        arms[name] = dict(
            **metrics(view(final), frame, cap),
            after_pass1=metrics(view(pass1), frame, cap),
            pass1_wall_s=pass1_end,
            pass1_exact=checked,
            pass1_late=sum(
                row["outcome"] == "deadline"
                for call in ledger["calls"]
                if call.get("phase") != "pass2"
                for row in call["candidates"]
            ),
            audited_final=audit_members(problem, final),
            schema1_exact=replayed,
            a7=chain_metrics(ledger, cap),
            ledger=ledger,
            pass1_updates=pass1_events,
            pass2_updates=chain_events,
        )
    return dict(
        case=case,
        seed=SEEDS[0],
        budget=budget,
        cap=cap,
        frame=frame,
        historical_sha256=digest,
        arms=arms,
    )


def online(
    case: str, seed: int, problem: ProblemInstance, frame: dict[str, Any], cap: float
) -> dict[str, Any]:
    """Restore one shared full search state for each arm under a common deadline."""
    size = len(problem.jobs)
    budget, reserve = {50: (120.0, 3.0), 100: (240.0, 5.0)}[size]
    options = spatial_args(size)
    path = OUT / f"B-{case}-{seed}.prefix.pkl"
    proof = path.with_suffix(".sha.json")
    snap: SearchSnapshot
    if proof.is_file():
        digest = read_json(proof)["sha256"]
        assert sha(path) == digest
        snap = pickle.loads(path.read_bytes())
    else:
        options["terminal_pass"].keywords["pass1_fork_reserve_s"] = reserve
        raw = search_spatial(problem, seed, budget, capture_post_pass1=True, **options)
        snap = raw["upper_v2_snapshot"]
        assert isinstance(snap, SearchSnapshot)
        digest = persist_snapshot(path, snap)
    assert snap.terminal and snap.tail_deadline == budget and budget - snap.elapsed >= reserve
    prefix = snap.terminal
    assert prefix["expansion_exact"] > 0 and prefix["polish"]["stop"] in (
        "checkpoint",
        "sources_exhausted",
    )
    arms = {}
    first = (0, 1, 2) if seed == SEEDS[0] else (2, 1, 0)
    for index in first:
        name = ONLINE[index]
        arm_path = OUT / f"B-{case}-{seed}-{index}.json"
        if arm_path.is_file():
            arm = read_json(arm_path)
            assert arm["prefix_sha256"] == digest
            arms[name] = arm
            continue
        print(f"  {name} fork {snap.elapsed:.3f}s", flush=True)
        result = search_spatial(
            problem,
            seed,
            budget,
            resume=snap,
            resume_pass1=index == 0,
            reclaim_chained_a7=index == 2,
            chained_a7_seconds=3.0 if index == 2 else None,
            **options,
        )
        terminal = result["terminal"]
        ledger = terminal["polish"]
        history = result["history"]
        assert history[: len(snap.history)] == snap.history
        assert all(event["elapsed_s"] < budget for event in history)
        records = result["archive"]
        final = [candidate(problem, row) for row in records]
        pass1_sources = Archive()
        pass1_sources.members = [candidate(problem, row) for row in terminal["sources"]]
        pass1_exact = checked_pass1(problem, pass1_sources, ledger, budget)
        chain = chain_metrics(ledger, cap)
        assert terminal["exact"] == terminal["expansion_exact"] + pass1_exact + chain["exact"]
        tail_exact = terminal["exact"] - prefix["exact"]
        events = [
            event
            for event in history[len(snap.history) :]
            if event["exact"] <= snap.exact + tail_exact
        ]
        replayed = 0
        if index == 2:
            assert abs(chain["allotted_s"] - 3.0) < 1e-9
            replay, replayed = replay_a7(problem, snap.archive, ledger, events)
            exact_tail = [candidate(problem, row) for row in terminal["after"]["archive"]]
            assert [
                (point.genotype, point.schedule.starts, point.evaluation)
                for point in replay.members
            ] == [(point.genotype, point.schedule.starts, point.evaluation) for point in exact_tail]
            assert (
                replay.attempts == terminal["after"]["archive_attempts"] and replayed == tail_exact
            )
        elif index == 1:
            assert tail_exact == 0 and not events
        arm = dict(
            **metrics([point.evaluation.objectives for point in final], frame, cap),
            prefix_sha256=digest,
            after_terminal=metrics(
                [(row["flow"], row["bill"]) for row in terminal["after"]["archive"]], frame, cap
            ),
            reclaim_exact=terminal.get("reclaimed_exact", 0),
            reclaim_start_s=terminal.get("reclaimed_start_s"),
            reclaim_end_s=terminal.get("reclaimed_end_s"),
            pass1_end_s=ledger["finished_s"] if index == 0 else prefix["polish"]["finished_s"],
            pass1_exact=pass1_exact,
            pass1_late=sum(
                row["outcome"] == "deadline"
                for call in ledger["calls"]
                if call.get("phase") != "pass2"
                for row in call["candidates"]
            ),
            a7=chain,
            audited_final=len(final),
            schema1_exact=replayed,
            solver_exact=result["exact_scoring_count"],
            ended_s=result["elapsed_s"],
            ledger=ledger,
            tail_events=events,
            archive=records,
        )
        publish(arm_path, arm)
        arms[name] = arm
    return dict(
        case=case,
        seed=seed,
        budget=budget,
        cap=cap,
        frame=frame,
        prefix_sha256=digest,
        fork_s=snap.elapsed,
        reserve_s=budget - snap.elapsed,
        pass1_begin_s=prefix["polish"]["started_s"],
        pass1_checkpoint_target_s=prefix["polish"]["checkpoint_target_s"],
        expansion_exact=prefix["expansion_exact"],
        expansion_deadline_s=prefix["expansion_cutoff_s"],
        prefix=metrics(view(snap.archive), frame, cap),
        arms=arms,
    )


def main() -> None:
    """Run only the frozen development matrix with resumable per-arm outputs."""
    bind()
    assert git("merge-base", "HEAD", BASE) == BASE and not git("status", "--porcelain")
    assert sha(Path(_neural_timing.__file__)) == NATIVE
    for size in (50, 100):
        path, digest = WEIGHTS[size]
        assert sha(path) == digest
    frames = read_json(HISTORY / "DEV30_RESULTS.json")["cases"]
    caps_path = HISTORY / "DEV30_FLOW_CAPS.csv"
    with caps_path.open(encoding="utf-8-sig", newline="") as stream:
        caps = {
            row["case"]: float(row["cap_s"])
            for row in csv.DictReader(stream)
            if row["case"] in CASES and row["arm"] == "v2" and float(row["ratio"]) == 1.05
        }
    identity = dict(
        commit=git("rev-parse", "HEAD"),
        base=BASE,
        kind="local development gate",
        python=platform.python_version(),
        native=NATIVE,
        affinity=[CPU],
        threads=dict.fromkeys(THREADS, 1),
        caps_sha256=sha(caps_path),
        frames_sha256=sha(HISTORY / "DEV30_RESULTS.json"),
        t1={str(n): WEIGHTS[n][1] for n in (50, 100)},
        input_sha256={case: sha(DEV / f"{case}.json") for case in CASES},
        bill_material_cny=BILL_MARGIN,
        hv_tolerance=HV_TOL,
        pass2_schema=1,
        explicit_pass2_seconds=3.0,
        launch_pid=os.getpid(),
    )
    identity_path = OUT / "RUN_IDENTITY.json"
    if identity_path.is_file():
        old = read_json(identity_path)
        assert {k: v for k, v in old.items() if k != "launch_pid"} == {
            k: v for k, v in identity.items() if k != "launch_pid"
        }
    else:
        publish(identity_path, identity)
    for case, stage in itertools.product(CASES, ("A", "B")):
        problem = load_instance(DEV / f"{case}.json")
        frame, cap = frames[case]["physical_reference"], caps[case]
        seeds = (None,) if stage == "A" else SEEDS
        for seed in seeds:
            path = OUT / (f"A-{case}.json" if seed is None else f"B-{case}-{seed}.json")
            if not path.is_file():
                print(f"START {stage} {case} {seed or ''}", flush=True)
                row = (
                    offline(case, problem, frame, cap)
                    if seed is None
                    else online(case, seed, problem, frame, cap)
                )
                publish(path, row)
            print(f"DONE {stage} {case} {seed or ''}", flush=True)


if __name__ == "__main__":
    main()
