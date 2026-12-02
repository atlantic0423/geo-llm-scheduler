"""Stage 1 legal proposal, trace and timing boundary checks."""

from dataclasses import replace
from random import Random

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.neural_timing.curve_union import SkeletonCurve
from geo_llm_scheduler.neural_timing.space_policy import RegionTransfer
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.terminal_neural import neural_terminal


def test_macro_concentrates_across_waves_with_legal_routes() -> None:
    problem = make_problem()
    problem = replace(
        problem, jobs=tuple(replace(j, release=float(i * 910)) for i, j in enumerate(problem.jobs))
    )
    domain = SpatialDomain(problem)
    parent = SkeletonCurve((2, 3) * 12, ((1.0, 2.0),))
    calls = RegionTransfer()
    result = calls(domain, (parent,), 0, Random(4), Random(8))
    assert result == calls(domain, (parent,), 0, Random(4), Random(8))
    assert result.family == "macro" and result.mutation is not None
    assert domain.valid(result.mutation.ms)
    assert all(domain.regions[m] == 0 for m in result.mutation.ms)
    assert len({domain.wave[j] for j in result.mutation.touched}) == 12
    rng = Random(4)
    rng.randrange(1)
    expected = domain.propose(parent.ms, rng)
    observed = calls(domain, (parent,), 1, Random(4), Random(8))
    assert (observed.mutation, observed.empty) == expected
    with pytest.raises(ValueError, match="leave room"):
        RegionTransfer(1)


def test_no_legal_regional_transfer_preserves_micro_stream() -> None:
    problem = make_problem()
    single = replace(problem, instances=problem.instances[:2], regions=problem.regions[:1])
    domain = SpatialDomain(single)
    parent = SkeletonCurve((0, 0) * 12, ((1.0, 2.0),))
    movement = RegionTransfer()(domain, (parent,), 0, Random(1), Random(2))
    assert movement.mutation is None and movement.empty == ("regional_concentration",)
    assert RegionTransfer()(domain, (parent,), 1, Random(1), Random(2)).mutation is not None


def test_t1_checks_exact_and_respects_common_deadline() -> None:
    pytest.importorskip("_neural_timing")
    from geo_llm_scheduler.neural_timing.batch import BatchEngine
    from geo_llm_scheduler.neural_timing.rule_curve import rule_curve

    problem = make_problem()
    engine = BatchEngine(problem)
    group = engine.extract_est_features((0, 0) * len(problem.jobs))
    archive = Archive()
    result = rule_curve(engine, group)
    archive.consider(engine.certify_row(group, result, 0))
    now = 0.0

    def slow_expander():
        def expand(engine, group):
            nonlocal now
            result = rule_curve(engine, group)
            now = 1.1
            return result

        return expand

    output, ledger, updates = neural_terminal(
        problem, archive, Random(4), lambda: now, 1.0, slow_expander
    )
    assert output.members == archive.members and updates == []
    assert ledger["exact"] == 0 and ledger["expansion"] == []


@pytest.mark.parametrize("tail_seconds", [30.0, 60.0, 120.0])
def test_t1_leaves_half_the_tail_to_refinement(tail_seconds: float) -> None:
    pytest.importorskip("_neural_timing")
    from geo_llm_scheduler.neural_timing.batch import BatchEngine
    from geo_llm_scheduler.neural_timing.rule_curve import rule_curve

    problem = make_problem()
    engine = BatchEngine(problem)
    group = engine.extract_est_features((0, 0) * len(problem.jobs))
    archive = Archive()
    archive.consider(engine.certify_row(group, rule_curve(engine, group), 0))
    start = 300.0
    now = start

    def prepare():
        def expand(batch_engine, witnesses):
            nonlocal now
            now = start + tail_seconds * 0.5
            return rule_curve(batch_engine, witnesses)

        return expand

    _, ledger, _ = neural_terminal(
        problem, archive, Random(4), lambda: now, start + tail_seconds, prepare
    )
    assert ledger["expansion_cutoff_s"] == start + tail_seconds * 0.5
    assert ledger["expansion_exact"] == 0
    assert ledger["polish"]["calls"][0]["started_s"] == ledger["expansion_cutoff_s"]


def test_unused_tail_resumes_the_same_search_and_keeps_one_clock() -> None:
    pytest.importorskip("_neural_timing")
    taps = iter(range(1, 20_000))

    def clock():
        return next(taps) / 1000.0

    def tail(problem, archive, rng, elapsed, cutoff):
        assert elapsed() > 3.8 and cutoff == 4.0
        return archive, {"exact": 0, "started_s": elapsed()}, []

    case = search_spatial(
        make_problem(),
        817,
        4.0,
        clock=clock,
        terminal_polish=True,
        est_only=True,
        terminal_pass=tail,
        reclaim_tail=True,
        spatial_proposer=RegionTransfer(),
    )
    end = case["terminal"]
    assert end["reclaimed_start_s"] < 4.0 <= end["reclaimed_end_s"]
    assert end["reclaimed_exact"] > 0
    assert end["reclaimed_prefix_exact"] + end["reclaimed_exact"] == case["exact_scoring_count"]
    assert (
        sum(q["draws"] for q in case["action_families"].values())
        == case["counts"]["proposal_draws"]
    )
    assert max(q["elapsed_s"] for q in case["history"]) < 4.0
