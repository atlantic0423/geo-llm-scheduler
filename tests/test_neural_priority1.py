"""Regressions for the opt-in EST hot path and native OS witnesses."""

from dataclasses import replace
from random import Random

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.domain.models import Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing import decoder, spatial_search
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import (
    Frame,
    SkeletonCurve,
    local_front,
    update_library,
)
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.scheduling.ssgs import decode


def test_vectorized_job_distance_keeps_every_library_decision() -> None:
    rng = Random(31002)
    for n in (2, 4, 16):
        for trial in range(36):
            curves = []
            for j in range(n + 1):
                ms = (j, j) + tuple(rng.randrange(4) for _ in range(398))
                points = [
                    (float(rng.randrange(1, 20)), float(rng.randrange(1, 15)))
                    for _ in range(1 + trial % 3)
                ]
                # Force difficult simultaneous zero-loss ties as well as random fronts.
                if trial % 4 == 0:
                    points = [(1.0 + j / 30, 1.0 + j / 30)]
                curves.append(SkeletonCurve(ms, local_front(points)))
            frame = Frame.fit([p for c in curves[:-1] for p in c.points])
            assert update_library(curves[:-1], curves[-1], frame, n) == update_library(
                curves[:-1], curves[-1], frame, n, vectorized_distance=True
            )


def test_native_extra_os_matches_reference_order_without_replacing_est() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    domain = SpatialDomain(p)
    engine = BatchEngine(p)
    n = len(p.jobs)
    rng = Random(419)
    expected = {
        "all_prefill_then_decode": tuple(range(n)) * 2,
        "phase_lpt": tuple(
            j
            for phase in (0, 1)
            for j in sorted(range(n), key=lambda j: -p.profile(2 * j + phase).duration)
        ),
    }
    names = set()
    for _ in range(40):
        ms = tuple(m for options in domain.routes for m in rng.choice(options))
        old = engine.build_witnesses(ms, features=True)
        new = engine.build_witnesses(ms, features=True, extra_os=True)
        assert old.fastest is not None
        assert {k: new.payload[k] for k in old.payload} == old.payload
        unique = {tuple(old.fastest["starts"])}
        for row in new.payload["os_ssgs"]:
            name = row["origin"]
            names.add(name)
            genotype = Genotype(ms, expected[name])
            starts = tuple(row["starts"])
            assert starts not in unique
            unique.add(starts)
            assert tuple(o // 2 for o in row["order"]) == genotype.os
            schedule = decode(p, genotype)
            assert schedule == Schedule(starts, schedule.resource_wait, (0.0,) * (2 * n))
            score = evaluate(p, genotype, schedule)
            assert score.feasible and (row["flow"], row["bill"], row["tou"]) == (
                score.flow,
                score.bill,
                score.tou,
            )
            assert tuple(row["demand"]) == score.demand
            assert tuple(map(tuple, row["windows"])) == score.windows
    assert names == set(expected)


def test_est_optimization_is_exact_and_only_diagnoses_archive_survivors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    calls = 0
    original = decoder.refresh_diagnostics

    def measured(problem, genotype, schedule):
        nonlocal calls
        calls += 1
        return original(problem, genotype, schedule)

    monkeypatch.setattr(decoder, "refresh_diagnostics", measured)
    monkeypatch.setattr(spatial_search, "refresh_diagnostics", measured)
    opts = {
        "est_only": True,
        "max_proposals": 80,
        "macro_selector": StateTrigger(),
        "protect_macro_parent_slots": True,
    }
    baseline = spatial_search.search_spatial(p, 31002, 60.0, **opts)
    assert calls == baseline["counts"]["python_exact_checks"]
    calls = 0
    fast = spatial_search.search_spatial(p, 31002, 60.0, optimize_est=True, **opts)
    assert (
        calls
        == fast["counts"]["archive_diagnostics_checks"]
        < baseline["counts"]["python_exact_checks"]
    )
    assert baseline["exact_scoring_count"] == fast["exact_scoring_count"]
    for key in ("archive", "archive_totals", "initialization", "library", "search_frame"):
        assert baseline[key] == fast[key]
    fields = ("parent", "child", "evicted", "family", "outcome", "est_objectives", "front_changed")
    assert [tuple(row.get(k) for k in fields) for row in baseline["proposal_trace"]] == [
        tuple(row.get(k) for k in fields) for row in fast["proposal_trace"]
    ]


def test_extra_os_uses_exact_budget_and_retains_certified_archives() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    # Deliberately nonsimultaneous arrivals and transfers.
    p = replace(p, jobs=tuple(replace(j, release=j.release * 1.5) for j in p.jobs))

    def tail(problem, archive, rng, elapsed, cutoff):
        for candidate in archive.members:
            assert len(candidate.schedule.resource_wait) == problem.operation_count
            assert evaluate(problem, candidate.genotype, candidate.schedule) == candidate.evaluation
            if candidate.origin.startswith("os_ssgs:"):
                assert decode(problem, candidate.genotype).starts == candidate.schedule.starts
        return archive, {"exact": 0}, []

    runs = []
    for extra in (False, True):
        runs.append(
            spatial_search.search_spatial(
                p,
                31002,
                60.0,
                est_only=True,
                optimize_est=True,
                extra_os=extra,
                terminal_polish=True,
                terminal_pass=tail,
                spatial_exact_limit=129,
            )
        )
    old, new = runs
    assert old["initialization"] == new["initialization"]
    assert new["exact_scoring_count"] == new["terminal"]["prefix_exact"] == 129
    assert new["counts"]["os_ssgs_slots"] > 0
    assert new["counts"]["evaluated_skeletons"] < old["counts"]["evaluated_skeletons"]
    assert new["counts"]["python_exact_checks"] == (
        new["counts"]["evaluated_skeletons"] + new["counts"]["os_ssgs_slots"]
    )
