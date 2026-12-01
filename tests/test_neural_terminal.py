"""Terminal-only timing integrity, archive replay and budget boundaries."""

from dataclasses import replace
from random import Random

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import (
    Candidate,
    EvaluationResult,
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
from geo_llm_scheduler.neural_timing import terminal_refine
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.operators.base import Proposal, ProposalBatch


def _source() -> tuple[ProblemInstance, Candidate]:
    problem = ProblemInstance(
        (Job("job", 0.0, Profile(10.0, 0.5, 1.0), Profile(10.0, 0.5, 1.0), 0.0),),
        (Region("site", (Tariff(0.0, 20.0, 2.0), Tariff(20.0, 900.0, 0.2)), 0.0),),
        (ServingInstance("gpu", 0, 12, 0.1, 0.8),),
    )
    genotype = Genotype((0, 0), (0, 0))
    schedule = Schedule((0.0, 40.0))
    exact = evaluate(problem, genotype, schedule)
    assert exact.feasible
    return problem, Candidate(genotype, schedule, exact, "est")


def test_terminal_orders_endpoints_largest_gap_and_unique_schedules() -> None:
    _, source = _source()
    points = [(0.0, 10.0), (1.0, 9.0), (8.0, 2.0), (9.0, 1.0), (10.0, 0.0)]
    candidates = [
        replace(
            source,
            schedule=Schedule((float(i), 40.0)),
            evaluation=EvaluationResult(True, x, y, (), ()),
        )
        for i, (x, y) in enumerate(points)
    ]
    duplicate = replace(candidates[0], origin="rule")
    assert terminal_refine.terminal_source_order([*candidates, duplicate]) == (0, 4, 1, 2, 3)
    assert terminal_refine.terminal_source_order([]) == ()


def test_terminal_exact_dispatch_preserves_source_and_refreshes_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem, source = _source()
    baseline = Archive()
    assert baseline.consider(source)
    proposal = Proposal(source.genotype, Schedule((25.0, 40.0)), (0,))

    def proposals(_problem, incumbent, limit, _config, _rng):
        assert incumbent == source and limit == 3
        return ProposalBatch([proposal, proposal], attempts=2)

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("right_shift", proposals),))
    result, audit, updates = terminal_refine.refine_archive(
        problem, baseline, Random(1), lambda: 0.5, 1.0
    )
    assert audit["stop"] == "sources_exhausted"
    assert audit["counts"]["archive_attempts"] == 2
    assert audit["counts"]["archive_insertions"] == len(updates) == 1
    assert baseline.members == [source] and baseline.attempts == 1
    (improved,) = result.members
    assert improved.genotype == source.genotype
    assert improved.schedule.starts == proposal.schedule.starts
    assert improved.schedule.intentional_wait == (25.0, 5.0)
    assert improved.evaluation.flow == source.evaluation.flow
    assert improved.evaluation.bill < source.evaluation.bill


@pytest.mark.parametrize("phase", ["proposal", "exact", "admission"])
def test_terminal_discards_in_flight_work_after_deadline(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    problem, source = _source()
    baseline = Archive()
    assert baseline.consider(source)
    now = 0.5

    def proposals(*_):
        nonlocal now
        if phase == "proposal":
            now = 1.01
        return ProposalBatch([Proposal(source.genotype, Schedule((25.0, 40.0)), (0,))], 1)

    def slow_exact(*args):
        nonlocal now
        if phase == "exact":
            now = 1.01
        return evaluate(*args)

    original = terminal_refine.refresh_diagnostics

    def slow_refresh(*args):
        nonlocal now
        now = 1.01
        return original(*args)

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("right_shift", proposals),))
    monkeypatch.setattr(terminal_refine, "evaluate", slow_exact)
    if phase == "admission":
        monkeypatch.setattr(terminal_refine, "refresh_diagnostics", slow_refresh)
    result, audit, updates = terminal_refine.refine_archive(
        problem, baseline, Random(1), lambda: now, 1.0
    )
    assert result is baseline and not updates
    assert audit["stop"] == "deadline" and audit["calls"][0]["cutoff"] == phase
    assert audit["counts"].get("archive_attempts", 0) == 0


def test_terminal_rejects_changed_assignment_and_unselected_timing() -> None:
    _, source = _source()
    with pytest.raises(AssertionError, match="genotype"):
        terminal_refine._check_timing(
            source, Proposal(Genotype((0, 1), (0, 0)), source.schedule, (0,))
        )
    with pytest.raises(AssertionError, match="outside"):
        terminal_refine._check_timing(
            source, Proposal(source.genotype, Schedule((25.0, 41.0)), (0,))
        )


def test_search_freezes_spatial_library_at_95_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("_neural_timing")
    now = 0.0
    original = SpatialDomain.propose

    def expire_search(self, parent, rng):
        nonlocal now
        now = 95.0
        child, empty = original(self, parent, rng)
        assert child is not None
        return child, empty

    def expire_terminal(*_):
        nonlocal now
        now = 100.0
        return ProposalBatch()

    monkeypatch.setattr(SpatialDomain, "propose", expire_search)
    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("right_shift", expire_terminal),))
    run = search_spatial(make_problem(), 31001, 100.0, clock=lambda: now, terminal_polish=True)
    assert len(run["initialization"]) == len(run["library"]) == 16
    assert run["counts"]["evaluated_skeletons"] == 16
    assert run["proposal_trace"][0]["outcome"] == "unfinished"
    assert run["terminal"]["before"]["cutoff_s"] == run["terminal"]["started_s"] == 95.0
    assert run["archive"] == run["terminal"]["before"]["archive"]
