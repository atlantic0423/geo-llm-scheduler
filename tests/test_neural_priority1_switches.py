"""Conservative native rejections and archive-only OS probes."""

from random import Random

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.domain.models import Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import Frame, SkeletonCurve
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import (
    _prescreen_library_rejection,
    search_spatial,
)
from geo_llm_scheduler.scheduling.ssgs import decode


def test_native_prescreen_preserves_endpoints_reference_and_retained_skeletons() -> None:
    members = (
        SkeletonCurve((0, 0, 0, 0), ((1.0, 1.0),)),
        SkeletonCurve((0, 0, 1, 1), ((2.0, 2.0),)),
        SkeletonCurve((1, 1, 1, 1), ((3.0, 3.0),)),
    )
    ms = (0, 0, 0, 1)
    frame = Frame.fit([(1.0, 1.0), (6.0, 6.0)])
    rejected = _prescreen_library_rejection(members, SkeletonCurve(ms, ((4.0, 4.0),)), frame, 3)
    assert rejected is not None and rejected.removed == ms and rejected.members == members
    for point in ((1.0, 7.0), (7.0, 4.0), (4.0, 6.5), (2.0, 2.0), (1.5, 1.5)):
        assert _prescreen_library_rejection(members, SkeletonCurve(ms, (point,)), frame, 3) is None


def test_paired_native_job_order_has_zero_error_and_adjacent_phases() -> None:
    pytest.importorskip("_neural_timing")
    problem = make_problem()
    domain = SpatialDomain(problem)
    engine = BatchEngine(problem)
    rng = Random(27031)
    checked = 0
    for _ in range(24):
        ms = tuple(m for routes in domain.routes for m in rng.choice(routes))
        rows = engine.build_witnesses(ms, paired_os=True)
        assert rows.fastest == engine.build_witnesses(ms).fastest
        for row in rows.payload["os_ssgs"]:
            os = tuple(i // 2 for i in row["order"])
            g = Genotype(ms, os)
            if row["origin"] == "paired_job_lpt":
                assert os[::2] == os[1::2]
                checked += 1
            schedule = decode(problem, g)
            assert schedule.starts == tuple(row["starts"])
            exact = evaluate(problem, g, Schedule(schedule.starts))
            assert exact.feasible
            assert exact.objectives == (row["flow"], row["bill"]) and exact.tou == row["tou"]
            assert exact.demand == tuple(row["demand"])
            assert exact.windows == tuple(map(tuple, row["windows"]))
    assert checked > 0


def test_switches_preserve_rejection_log_and_do_not_add_os_to_parent_curves() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    opts = dict(est_only=True, optimize_est=True, max_proposals=150)
    reference = search_spatial(p, 31002, 60, **opts)
    fast = search_spatial(p, 31002, 60, native_prescreen=True, **opts)
    for key in ("archive", "archive_totals", "initialization", "library", "search_frame"):
        assert reference[key] == fast[key]
    assert fast["counts"]["native_prescreen_skipped"] > 0
    assert (
        fast["counts"]["python_exact_checks"] + fast["counts"]["native_prescreen_skipped"]
        == (reference["counts"]["python_exact_checks"])
    )
    separate = search_spatial(p, 31002, 60, native_prescreen=True, selective_os=True, **opts)
    assert separate["initialization"] == reference["initialization"]
    assert separate["counts"]["os_ssgs_slots"] > 0
    # With micro-only proposals, OS cannot change the spatial parent sequence or curve.
    for key in ("library", "search_frame", "initialization"):
        assert separate[key] == reference[key]
    for row in separate["archive"]:
        if row["origin"].startswith("os_ssgs:"):
            assert decode(p, Genotype(row["ms"], row["os"])).starts == row["starts"]
