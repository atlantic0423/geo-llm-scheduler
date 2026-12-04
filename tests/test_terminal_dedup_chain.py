"""Verify opt-in objective deduplication, chain convergence and common terminal forks."""

from __future__ import annotations

from dataclasses import replace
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
from geo_llm_scheduler.neural_timing.terminal_sources import prioritized_frontier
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
