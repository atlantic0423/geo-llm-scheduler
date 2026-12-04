"""Terminal A7 hard-cap, audit provenance and deterministic fork fixtures."""

from __future__ import annotations

import subprocess
from random import Random
from typing import Any

import numpy as np
import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import (
    Candidate,
    Genotype,
    Job,
    ProblemInstance,
    Profile,
    Region,
    Schedule,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing import (
    spatial_search,
    terminal_a7,
    terminal_neural,
    terminal_refine,
)
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.terminal_a7_replay import replay_a7
from geo_llm_scheduler.operators.base import Proposal, ProposalBatch


class Clock:
    """Advance only on simulated work so pausing the branch is bit-identical."""

    now = 0.0

    def __call__(self) -> float:
        return self.now


def source(end: float) -> tuple[ProblemInstance, Archive]:
    p = ProblemInstance(
        (
            Job("a", 0, Profile(1, 0.5, 1), Profile(10, 0.5, 1)),
            Job("b", 0, Profile(1, 0.5, 1), Profile(9, 0.5, 1)),
        ),
        (Region("r", (Tariff(0, end, 1),), 0),),
        (ServingInstance("m", 0, 10, 0.1, 1),),
    )
    g = Genotype((0, 0, 0, 0), (0, 0, 1, 1))
    s = Schedule((0, 1, 10, 11))
    archive = Archive()
    assert archive.consider(Candidate(g, s, evaluate(p, g, s), "fixture"))
    return p, archive


def test_tariff_overrun_is_filtered_and_both_modes_expand() -> None:
    p, archive = source(20.0)
    clock = Clock()
    point = archive.members[0]
    assert (1, 11, 8.0, 10) in terminal_a7.packing_moves(p, point.genotype, point.schedule)
    audit: dict[str, Any] = {"calls": [], "counts": {}}
    out, updates, qty = terminal_refine.extend_terminal_refinement(p, archive, clock, 3.0, audit)
    calls = [c for c in audit["calls"] if c["step"] == 0]
    assert {c["mode"] for c in calls} == {terminal_a7.EFFICIENT, terminal_a7.GREEDY}
    assert audit["counts"]["tariff_outside"] > 0
    assert all((r["op"], r["new_start"]) != (1, 11) for c in calls for r in c["candidates"])
    replay, count = replay_a7(p, archive, audit, updates)
    assert replay.members == out.members and count == qty


def test_a7_actual_savings_exact_replay_and_frozen_genotype() -> None:
    p, archive = source(45.0)
    audit: dict[str, Any] = {"calls": [], "counts": {}}
    result, updates, checks = terminal_refine.extend_terminal_refinement(
        p, archive, Clock(), 3.0, audit
    )
    assert updates and checks > 0
    assert min(c.evaluation.bill for c in result.members) < archive.members[0].evaluation.bill
    replay, count = replay_a7(p, archive, audit, updates)
    assert replay.members == result.members and count == checks
    assert replay.attempts == result.attempts
    with pytest.raises(AssertionError, match="frozen genotype"):
        terminal_refine._check_timing(
            archive.members[0],
            Proposal(Genotype((1, 0, 0, 0), (0, 0, 1, 1)), archive.members[0].schedule, (0,)),
        )


@pytest.mark.parametrize("late", (1.6, 3.0))
def test_a7_subdeadline_after_exact_records_work_without_commit(
    monkeypatch: pytest.MonkeyPatch, late: float
) -> None:
    p, archive = source(45.0)
    clock = Clock()

    def slow(*args: Any) -> Any:
        clock.now = late
        return evaluate(*args)

    monkeypatch.setattr(terminal_a7, "evaluate", slow)
    audit: dict[str, Any] = {"calls": [], "counts": {}}
    out, updates, count = terminal_refine.extend_terminal_refinement(p, archive, clock, 3.0, audit)
    assert out is archive and not updates and count == 1
    assert audit["calls"][0]["candidates"][0]["outcome"] == (
        "pass2_deadline" if late < 3 else "deadline"
    )
    assert audit["pass2_overrun_s"] == late - 1.5


def test_disabled_refiner_matches_frozen_commit_and_preserves_rng() -> None:
    path = "src/geo_llm_scheduler/neural_timing/terminal_refine.py"
    prior = subprocess.check_output(["git", "show", f"1d455ed:{path}"], text=True)
    namespace: dict[str, Any] = {}
    exec(compile(prior, path, "exec"), namespace)
    p, archive = source(900.0)
    left, right = Random(31002), Random(31002)
    a, aa, au = namespace["refine_archive"](p, archive, left, Clock(), 3.0)
    b, ba, bu = terminal_refine.refine_archive(p, archive, right, Clock(), 3.0, chained_a7=False)
    assert left.getstate() == right.getstate()
    assert (a.members, a.attempts, a.insertions, aa, au) == (
        b.members,
        b.attempts,
        b.insertions,
        ba,
        bu,
    )


def test_post_pass1_snapshot_resume_matches_unsplit_search(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = make_problem()
    clock = Clock()
    original = BatchEngine.build_witnesses

    def build(self: BatchEngine, *args: Any, **kwargs: Any) -> Any:
        clock.now += 0.25
        return original(self, *args, **kwargs)

    def empty(*args: Any) -> ProposalBatch:
        return ProposalBatch()

    monkeypatch.setattr(BatchEngine, "build_witnesses", build)
    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("empty", empty),))
    opts: dict[str, Any] = dict(
        est_only=True,
        optimize_est=True,
        terminal_polish=True,
        reclaim_tail=True,
        capacity=4,
        clock=clock,
    )
    normal = spatial_search.search_spatial(problem, 31002, 40.0, **opts)
    clock.now = 0.0
    paused = spatial_search.search_spatial(problem, 31002, 40.0, capture_post_pass1=True, **opts)
    snapshot = paused["upper_v2_snapshot"]
    assert snapshot.stage == "post-pass1" and snapshot.elapsed < snapshot.tail_deadline
    restored = spatial_search.search_spatial(problem, 31002, 40.0, resume=snapshot, **opts)
    assert restored == normal
    chained = spatial_search.search_spatial(
        problem, 31002, 40.0, resume=snapshot, reclaim_chained_a7=True, **opts
    )
    assert chained["terminal"]["pass2_schema"] == 1
    assert snapshot.terminal and "pass2_schema" not in snapshot.terminal


def test_neural_terminal_adds_one_update_and_index_per_a7_insertion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem, archive = source(900.0)
    monkeypatch.setattr(
        terminal_refine, "_OPERATORS", (("test_no_moves", lambda *args: ProposalBatch()),)
    )
    c = archive.members[0]

    def frozen_curve(_engine: BatchEngine, _group: NativeWitnesses) -> dict[str, Any]:
        # Repeat the exact seed so the synthetic T1 slots preserve its A7 opportunity.
        return {
            "feasible": np.ones(20, dtype=bool),
            "starts": [c.schedule.starts] * 20,
            "flows": [c.evaluation.flow] * 20,
            "bills": [c.evaluation.bill] * 20,
            "tous": [c.evaluation.tou] * 20,
            "demands": [c.evaluation.demand] * 20,
            "fell_back": [False] * 20,
        }

    _, audit, rows = terminal_neural.neural_terminal(
        problem, archive, Random(31002), Clock(), 30.0, lambda: frozen_curve, chained_a7=True
    )
    polish = audit["polish"]
    checks = [c for call in polish["calls"] for c in call["candidates"]]
    assert checks and audit["exact"] == audit["expansion_exact"] + len(checks)
    expected = [
        i
        for i, row in enumerate(checks, audit["expansion_exact"] + 1)
        if row["outcome"] == "inserted"
    ]
    assert expected
    assert expected == [r["exact"] for r in rows if r["exact"] > audit["expansion_exact"]]
