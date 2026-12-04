"""Verify opt-in objective deduplication, chain convergence and common terminal forks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import pytest
from test_neural_spatial import make_problem
from test_terminal_chained_a7 import Clock, source

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing import (
    spatial_search,
    terminal_a7,
    terminal_neural,
    terminal_refine,
)
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.terminal_sources import pass1_sources, prioritized_frontier
from geo_llm_scheduler.operators.base import Proposal, ProposalBatch


def test_dedup_keeps_canonical_owner_and_no_dominated_members() -> None:
    _, archive = source(900)
    base = archive.members[0]
    earlier_os = replace(base, genotype=Genotype(base.genotype.ms, (0, 0, 1, 1)))
    other = replace(base, genotype=Genotype(base.genotype.ms, (0, 1, 0, 1)))
    dominated = replace(
        base,
        evaluation=replace(
            base.evaluation, flow=base.evaluation.flow + 1, tou=base.evaluation.tou + 1
        ),
    )
    assert prioritized_frontier((other, dominated, earlier_os)) == (2,)
    assert prioritized_frontier((earlier_os, dominated, other)) == (0,)


def test_t1_frontier_only_and_early_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    p, archive = source(900)
    c = archive.members[0]
    archive.consider(replace(c, genotype=Genotype(c.genotype.ms, (0, 1, 0, 1))))
    clock = Clock()
    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("none", lambda *a: ProposalBatch()),))

    def expand(_engine: BatchEngine, _group: NativeWitnesses) -> dict[str, Any]:
        clock.now += 0.10
        e = c.evaluation
        return dict(
            feasible=np.ones(20, dtype=bool),
            starts=[c.schedule.starts] * 20,
            flows=[e.flow] * 20,
            bills=[e.bill] * 20,
            tous=[e.tou] * 20,
            demands=[e.demand] * 20,
            fell_back=[False] * 20,
        )

    out, info, _ = terminal_neural.neural_terminal(
        p, archive, Random(1), clock, 30.0, lambda: expand, dedup_terminal_sources=True
    )
    assert len(out.members) == 2
    assert info["expansion_cutoff_s"] == 10.0
    assert info["input_archive_members"] == 2 and info["t1_planned_ms"] == info["expanded_ms"] == 1
    assert info["expansion_end_s"] == info["polish"]["started_s"] == 0.1
    assert info["polish"]["source_visits"] == 1


def refinable() -> tuple[ProblemInstance, Archive]:
    p, _ = source(900)
    p = replace(p, jobs=(p.jobs[0],))
    g = Genotype((0, 0), (0, 0))
    s = Schedule((0.0, 5.0))
    a = Archive()
    a.consider(Candidate(g, s, evaluate(p, g, s), "root"))
    return p, a


def test_chained_scan_revisits_improving_child_once_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p, a = refinable()

    def advance(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        t = c.schedule.starts[1]
        return (
            ProposalBatch()
            if t == 1
            else ProposalBatch([Proposal(c.genotype, Schedule((0.0, t - 1)), (1,))], attempts=1)
        )

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("advance", advance),))
    visit: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    out, audit, updates = terminal_refine.refine_archive(
        p,
        a,
        Random(1),
        Clock(),
        10.0,
        dedup_terminal_sources=True,
        chained_scan=True,
        done_physical_keys=visit,
    )
    assert out.members[0].schedule.starts == (0.0, 1.0)
    assert len(updates) == 4 and len(audit["calls"]) == len(visit) == 5
    assert audit["stop"] == "sources_exhausted"
    _, again, events = terminal_refine.refine_archive(
        p,
        out,
        Random(1),
        Clock(),
        10.0,
        dedup_terminal_sources=True,
        chained_scan=True,
        done_physical_keys=visit,
    )
    assert again["calls"] == events == []


def test_subdeadline_discards_pass1_result_after_commit_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p, a = refinable()
    clock = Clock()

    def propose(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        return ProposalBatch([Proposal(c.genotype, Schedule((0.0, 1.0)), (1,))], attempts=1)

    raw = terminal_refine.evaluate

    def late(*args: Any) -> Any:
        clock.now = 5.01
        return raw(*args)

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("advance", propose),))
    monkeypatch.setattr(terminal_refine, "evaluate", late)
    out, audit, updates = terminal_refine.refine_archive(
        p,
        a,
        Random(1),
        clock,
        10.0,
        dedup_terminal_sources=True,
        chained_scan=True,
        pass1_budget_share=0.5,
    )
    assert out is a and updates == []
    assert audit["calls"][0]["candidates"][0]["outcome"] == "deadline"


def test_negative_a7_scans_empty_physical_source_once(monkeypatch: pytest.MonkeyPatch) -> None:
    p, a = refinable()
    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("empty", lambda *args: ProposalBatch()),))
    monkeypatch.setattr(terminal_a7, "packing_moves", lambda *args, **kwargs: [])
    out, info, updates = terminal_refine.refine_archive(
        p,
        a,
        Random(1),
        Clock(),
        10.0,
        dedup_terminal_sources=True,
        chained_scan=True,
        chained_a7=True,
    )
    assert out is a and not updates and info["reclaim_budget_left_s"] == 10.0
    assert len([c for c in info["calls"] if c.get("phase") == "pass2"]) == 1
    assert not info["counts"].get("exact_checks", 0)
    assert "pass1_resume_started_s" not in info


def test_preterminal_capture_matches_uninterrupted_and_audits_insertions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = make_problem()
    clock = Clock()
    raw_build = BatchEngine.build_witnesses

    def build(self: BatchEngine, *args: Any, **kwargs: Any) -> Any:
        clock.now += 0.25
        return raw_build(self, *args, **kwargs)

    monkeypatch.setattr(BatchEngine, "build_witnesses", build)
    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("empty", lambda *a: ProposalBatch()),))
    opts: dict[str, Any] = dict(
        est_only=True,
        optimize_est=True,
        terminal_polish=True,
        reclaim_tail=True,
        capacity=4,
        clock=clock,
    )
    seed = 31002
    reference = spatial_search.search_spatial(p, seed, 40.0, **opts)
    clock.now = 0.0
    audited: list[tuple[str, float, Candidate]] = []

    def sink(phase: str, t: float, c: Candidate) -> None:
        audited.append((phase, t, c))

    prefix = spatial_search.search_spatial(
        p, seed, 40.0, capture_pre_terminal=True, on_archive_admission=sink, **opts
    )
    snap = prefix["upper_v2_snapshot"]
    assert snap.terminal is None and len(audited) == snap.archive.insertions
    assert all(t < 38.0 for _, t, _ in audited)
    before_count = len(audited)
    resumed = spatial_search.search_spatial(
        p, seed, 40.0, resume=snap, on_archive_admission=sink, **opts
    )
    assert resumed == reference
    assert resumed["archive_totals"]["insertions"] == len(audited)
    assert all(phase == "reclaimed-search" and t < 40.0 for phase, t, _ in audited[before_count:])


def with_target(c: Candidate, flow: float, bill: float) -> Candidate:
    """Make a synthetic objective fixture without affecting physical test cases."""
    return replace(
        c,
        evaluation=replace(
            c.evaluation, flow=flow, tou=bill, demand=(0.0,) * len(c.evaluation.demand)
        ),
    )


def test_frontier_groups_ulp_and_cross_grid_and_keeps_real_improvements() -> None:
    _, a = refinable()
    c = a.members[0]
    cheap = with_target(c, 3.0, 4.0136759999999985)
    ulp = with_target(c, 3.0, 4.013676000000000)
    # Distinct MS exposes whether the ULP neighbour survived as an alternate.
    ulp = replace(ulp, genotype=Genotype((1, 1), c.genotype.os))
    near_a = with_target(c, 2.0, 0.9999e-9)
    near_b = replace(with_target(c, 2.0, 1.0001e-9), genotype=ulp.genotype)
    dominates = with_target(c, 3.000000001, 4.0136759)
    assert len(pass1_sources((cheap, ulp), 2)) == 2
    assert len(prioritized_frontier((near_a, near_b))) == 1
    assert prioritized_frontier((near_b, near_a, with_target(c, 2.0, 4.0e-9))) == (1,)
    # The slightly later point still tolerance-dominates the same Flow bucket.
    assert prioritized_frontier((cheap, ulp, dominates)) == (2,)
    faster = with_target(c, 2.99, cheap.evaluation.bill)
    assert prioritized_frontier((cheap, faster)) == (1,)


@pytest.mark.parametrize("chained", [False, True])
def test_pass1_farthest_alternates_follow_all_primaries(
    monkeypatch: pytest.MonkeyPatch, chained: bool
) -> None:
    problem, a = refinable()
    c = a.members[0]
    members = [
        replace(
            with_target(c, flow, bill),
            genotype=Genotype(ms, c.genotype.os),
            schedule=Schedule((0.0, flow)),
        )
        for flow, bill in ((2.0, 1.0), (3.0, 0.9))
        for ms in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]
    a.members = members[::-1]
    decision = pass1_sources(a.members, 2)
    expected = [
        (flow, ms, rank) for rank, ms in enumerate(((0, 0), (1, 1), (0, 1))) for flow in (2.0, 3.0)
    ]
    assert [(point[0], a.members[i].genotype.ms, rank) for point, i, rank in decision] == expected
    assert len(prioritized_frontier(a.members)) == 2
    seen = []

    def remember(_p: ProblemInstance, source: Candidate, *_args: Any) -> ProposalBatch:
        seen.append((source.evaluation.flow, source.genotype.ms))
        return ProposalBatch()

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("test", remember),))
    _, result, _ = terminal_refine.refine_archive(
        problem,
        a,
        Random(4),
        Clock(),
        30.0,
        dedup_terminal_sources=True,
        chained_scan=chained,
        pass1_alternatives=2,
    )
    assert result["stop"] == "sources_exhausted"
    assert seen == [(flow, ms) for flow, ms, _ in expected]


def test_a7_resumes_exact_operator_cursor_and_serialized_cutoffs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_terminal_dedup_chain import archived_rows, audit, pack

    p, a = refinable()
    clock = Clock()
    called = []

    def slow(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        called.append("a")
        clock.now += 1.8
        return ProposalBatch()

    def next_operator(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        called.append("b")
        return ProposalBatch([Proposal(c.genotype, Schedule((0.0, 1.0)), (1,))])

    def empty(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        called.append("c")
        return ProposalBatch()

    monkeypatch.setattr(
        terminal_refine,
        "_OPERATORS",
        (
            ("a", slow),
            ("b", next_operator),
            ("c", empty),
        ),
    )
    monkeypatch.setattr(terminal_a7, "packing_moves", lambda *args, **kwargs: [])
    out, ledger, updates = terminal_refine.refine_archive(
        p,
        a,
        Random(5),
        clock,
        8.0,
        dedup_terminal_sources=True,
        chained_a7=True,
        pass1_budget_share=0.5,
    )
    assert called == ["a", "b", "c"]
    assert ledger["stop"] == "dispatch_guard"
    assert ledger["pass1_resume_stop"] == "sources_exhausted"
    assert ledger["reclaim_budget_left_s"] == 8.0 - ledger["finished_s"]
    assert [
        (c["operator"], c["phase"], c["cutoff_s"]) for c in ledger["calls"] if c["phase"] != "pass2"
    ] == [("a", "pass1", 4.0), ("b", "pass1_resume", 8.0), ("c", "pass1_resume", 8.0)]
    assert len(updates) == 1
    updates[0]["exact"] = 1
    inserts = archived_rows(dict(polish=ledger, expansion=[], exact=1), updates, 8.0)
    assert [(e["phase"], e["cutoff_s"]) for e in inserts] == [("pass1_resume", 8.0)]
    result = tmp_path / "rows.json.gz"
    pack(result, dict(admissions=inserts, final=[terminal_neural.physical_row(out.members[0])]))
    assert audit(result, p, 8.0, None) == {"admissions": 1, "archives": 1}


def test_resume_uses_remaining_proposals_without_regenerating_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p, a = refinable()
    clock = Clock()
    calls = []
    ref = terminal_refine.evaluate

    def propose(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        calls.append(c.schedule.starts)
        clock.now += 1.8
        return ProposalBatch(
            [Proposal(c.genotype, Schedule((0.0, t)), (1,)) for t in (3.0, 2.0, 1.0)],
            attempts=3,
        )

    def evaluate_timed(*args: Any) -> Any:
        clock.now += 1.8
        return ref(*args)

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("pack", propose),))
    monkeypatch.setattr(terminal_refine, "evaluate", evaluate_timed)
    monkeypatch.setattr(terminal_a7, "packing_moves", lambda *args, **kwargs: [])
    _, ledger, updates = terminal_refine.refine_archive(
        p,
        a,
        Random(5),
        clock,
        12.0,
        dedup_terminal_sources=True,
        chained_a7=True,
        pass1_budget_share=1 / 3,
    )
    assert calls == [(0.0, 5.0)]
    assert len(updates) == 3 and ledger["counts"]["exact_checks"] == 3
    resumed = [c for c in ledger["calls"] if c["phase"] == "pass1_resume"]
    assert len(resumed) == 1 and resumed[0]["continuation"]
    assert [r["starts"][1] for r in resumed[0]["candidates"]] == [2.0, 1.0]
    assert ledger["counts"]["generated"] == 3


def test_default_ignores_opt_in_options() -> None:
    problem, a = refinable()
    r1, r2 = Random(5), Random(5)
    first = terminal_refine.refine_archive(problem, a, r1, Clock(), 10.0)
    second = terminal_refine.refine_archive(
        problem,
        a,
        r2,
        Clock(),
        10.0,
        dedup_terminal_sources=False,
        pass1_alternatives=1,
        alternate_peak_only=True,
    )
    assert first[0].members == second[0].members
    assert first[1:] == second[1:] and r1.getstate() == r2.getstate()


def test_chained_exhausted_front_can_resume_after_a7_creates_a_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem, a = refinable()
    clock = Clock()
    root = a.members[0]
    middle = Schedule((0.0, 3.0))
    child = Candidate(root.genotype, middle, evaluate(problem, root.genotype, middle), "A7")
    visits = []

    def inspect(_p: ProblemInstance, c: Candidate, *_args: Any) -> ProposalBatch:
        visits.append(c.schedule.starts)
        return ProposalBatch()

    def append(
        _p: ProblemInstance,
        archive: Archive,
        elapsed: Any,
        _cutoff: float,
        _share: float,
        ledger: dict[str, Any],
        _updates: Any,
        _check: Any,
        **_kw: Any,
    ) -> Archive:
        assert archive.consider(child)
        ledger["pass2_end_s"] = elapsed()
        ledger["calls"].append(dict(phase="pass2", candidates=[dict(outcome="inserted")]))
        return archive

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("inspect", inspect),))
    monkeypatch.setattr(terminal_refine, "append_a7_pass2", append)
    _, info, _ = terminal_refine.refine_archive(
        problem,
        a,
        Random(5),
        clock,
        10.0,
        dedup_terminal_sources=True,
        chained_a7=True,
        pass1_budget_share=0.55,
        chained_scan=True,
    )
    assert visits == [root.schedule.starts, middle.starts]
    assert [c["phase"] for c in info["calls"]] == ["pass1", "pass2", "pass1_resume"]
