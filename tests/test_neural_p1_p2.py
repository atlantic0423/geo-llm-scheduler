"""P1/P2 contracts for exact witnesses, actor compatibility and legal macro routes."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.domain.models import Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing import spatial_search
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import CertifiedSkeletonCurve, SkeletonCurve
from geo_llm_scheduler.neural_timing.ms_policy import (
    FEATURES,
    WIDTH,
    CPUScorer,
    MSProposer,
    _geometry,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.spatial_lns import (
    LATE_KINDS,
    LateOperators,
    ParentCertificate,
    peak_job_weights,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.scheduling.ssgs import decode


def _scorer(macro: bool = False, parent: int = 0) -> CPUScorer:
    bias = np.zeros(WIDTH)
    bias[parent] = 1000.0
    if macro:
        bias[10] = 1000.0
    return CPUScorer(((np.zeros((WIDTH, FEATURES)), bias),))


def test_single_native_os_preserves_fastest_and_can_retain_the_second_est_schedule() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    domain = SpatialDomain(p)
    e = BatchEngine(p)
    rng = random.Random(419)
    checked = 0
    shares_second_est = False
    for _ in range(80):
        ms = tuple(x for options in domain.routes for x in rng.choice(options))
        group = e.build_witnesses(ms, single_os=True, work_metrics=True)
        assert group.fastest == e.build_witnesses(ms).fastest
        assert group.payload["decoded_rows"] == 3
        for row in group.payload["os_ssgs"]:
            checked += 1
            assert row["origin"] == "all_prefill_then_decode"
            est = group.payload["frontier"]
            shares_second_est |= len(est) > 1 and row["starts"] == est[1]["starts"]
            assert group.fastest is not None and row["starts"] != group.fastest["starts"]
            g = Genotype(ms, tuple(o // 2 for o in row["order"]))
            starts = tuple(row["starts"])
            assert decode(p, g).starts == starts
            exact = evaluate(p, g, Schedule(starts))
            assert exact.feasible and exact.objectives == (row["flow"], row["bill"])
            assert exact.tou == row["tou"] and exact.demand == tuple(row["demand"])
            assert exact.windows == tuple(map(tuple, row["windows"]))
    assert checked and shares_second_est
    with pytest.raises(ValueError, match="independent"):
        e.build_witnesses(ms, single_os=True, paired_os=True)


def test_seed_os_keeps_slots_frame_and_exact_certificate_bounds() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    opts: dict[str, Any] = dict(est_only=True, optimize_est=True, max_proposals=0)
    base = spatial_search.search_spatial(p, 31002, 60, **opts)
    certs: dict[MS, ParentCertificate] = {}
    new = spatial_search.search_spatial(p, 31002, 60, single_os=True, certified_by_ms=certs, **opts)
    assert new["initialization"] == base["initialization"]
    assert new["initial_frame"] == base["initial_frame"]
    assert [r["ms"] for r in new["library"]] == [r["ms"] for r in base["library"]]
    assert new["counts"]["distinct_ms_evaluated"] == len(certs) == len(new["initialization"])
    assert set(certs) == {row["ms"] for row in new["library"]}
    assert new["counts"]["seed_os_exact"] > 0
    assert (
        new["counts"]["python_exact_checks"] - base["counts"]["python_exact_checks"]
        == new["counts"]["seed_os_exact"]
    )
    with pytest.raises(ValueError, match="Single OS"):
        spatial_search.search_spatial(p, 3, 60, single_os=True, native_prescreen=True, **opts)


def test_seed_os_does_not_publish_if_staging_overruns(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    original = spatial_search.Archive.consider
    seen = 0
    clock = [0.0]

    def consider(self: Any, candidate: Any) -> bool:
        nonlocal seen
        result = original(self, candidate)
        if candidate.origin.startswith("os_ssgs:"):
            seen += 1
            clock[0] = 65.0
        return result

    monkeypatch.setattr(spatial_search.Archive, "consider", consider)
    opts: dict[str, Any] = dict(
        est_only=True, optimize_est=True, max_proposals=0, clock=lambda: clock[0]
    )
    old = spatial_search.search_spatial(p, 31002, 60, **opts)
    new = spatial_search.search_spatial(p, 31002, 60, single_os=True, **opts)
    assert seen == 1
    assert new["archive"] == old["archive"]
    assert new["initial_frame"] == new["search_frame"] == old["initial_frame"]
    assert new["counts"]["seed_os_exact"] == 1
    assert new["counts"].get("seed_os_insertions", 0) == 0


def test_parent_point_provenance_requires_exclusive_os() -> None:
    p = make_problem()
    domain = SpatialDomain(p)
    a = tuple(m for options in domain.routes for m in options[0])
    b = tuple(m for options in domain.routes for m in options[-1])
    c = CertifiedSkeletonCurve(a, ((1.0, 15.0), (5.0, 2.0)), (((5.0, 2.0), "os"),))
    d = SkeletonCurve(b, ((2.0, 10.0),))
    assert _geometry((c, d))[0] == (0, 0, 1, 0)
    assert _geometry((SkeletonCurve(a, ((1.0, 1.0),)), d)) == ((0, 0, 0, 0), (0, 1, 4), 0.0)
    for origin in ("os", "both"):
        curves = (replace(c, point_origin=(((5.0, 2.0), origin),)), d)
        actor = MSProposer(_scorer(parent=1), "actor", horizon=768, collect=False)
        assert (
            actor(domain, curves, 0, random.Random(1 + 7), random.Random(4)).parent_point_origin
            == origin
        )


def test_peak_window_uses_marginal_activity_with_parallel_jobs() -> None:
    original = make_problem()
    job = original.jobs[0]
    problem = replace(original, jobs=(job, job))
    domain = SpatialDomain(problem)
    ms = domain.routes[0][0] * 2
    region = domain.regions[ms[0]]
    starts = (40.0, 94.0, 40.0, 94.0)
    exact = evaluate(problem, Genotype(ms, (0, 0, 1, 1)), Schedule(starts))
    assert exact.feasible
    cert = ParentCertificate(starts, exact.windows, exact.objectives)
    assert peak_job_weights(domain, ms, cert, region, 0) == {0: 0.0, 1: 0.0}
    parent = SkeletonCurve(ms, (exact.objectives,))
    operators = LateOperators(("surgical_lns",), {ms: cert}, random.Random(0))
    operators.propose("surgical_lns", domain, (parent,), parent, ())
    assert operators.counts["peak_window_zero_weight_fallback"] == 1


def test_all_four_macros_keep_jobs_legal_and_touched_exact() -> None:
    p = make_problem()
    domain = SpatialDomain(p)
    a, b = (tuple(m for options in domain.routes for m in options[i]) for i in (0, -1))
    members = SkeletonCurve(a, ((1.0, 8.0),)), SkeletonCurve(b, ((2.0, 4.0),))
    rng = random.Random(31)
    spread = []
    for _ in range(30):
        ms = tuple(m for options in domain.routes for m in rng.choice(options))
        spread.append(SkeletonCurve(ms, ((1.5, 5.0),)))
    for kind in LATE_KINDS:
        seen = 0
        for seed, parent in enumerate((*members, *spread)):
            a_policy = LateOperators((kind,), {}, random.Random(seed))
            b_policy = LateOperators((kind,), {}, random.Random(seed))
            a_move = a_policy.propose(kind, domain, members, parent, (0, 1))
            b_move = b_policy.propose(kind, domain, members, parent, (0, 1))
            assert a_move == b_move
            if a_move.mutation is not None:
                seen += 1
                child = a_move.mutation
                assert domain.valid(child.ms)
                assert child.touched == tuple(
                    j
                    for j in range(len(p.jobs))
                    if child.ms[2 * j : 2 * j + 2] != parent.ms[2 * j : 2 * j + 2]
                )
        assert seen > 0, kind


def test_virtual_slot_uses_no_legacy_macro_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_problem()
    d = SpatialDomain(p)
    ms = tuple(m for options in d.routes for m in options[0])
    parent = SkeletonCurve(ms, ((1.0, 1.0),))
    ops = LateOperators(("surgical_lns",), {}, random.Random(16))
    actor = MSProposer(_scorer(macro=True), "actor", horizon=768, collect=False, late_ops=ops)
    monkeypatch.setattr("geo_llm_scheduler.neural_timing.ms_policy.Routes.sources", lambda *_: ())
    monkeypatch.setattr(
        actor, "_macro", lambda *_: pytest.fail("Virtual slot reached a legacy head")
    )
    actor(d, (parent,), 0, random.Random(9), random.Random(4))
    proposal = actor(d, (parent,), 4, random.Random(9), random.Random(4))
    assert proposal.family == "macro" and actor.total_macro == 1
    assert ops.counts["virtual_late_slot_draws"] == 1


def test_empty_late_pool_delegates_to_original_macro(monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_problem()
    d = SpatialDomain(p)
    ms = tuple(m for options in d.routes for m in options[0])
    parent = SkeletonCurve(ms, ((1.0, 1.0),))
    ops = LateOperators(("surgical_lns",), {}, random.Random(1))
    actor = MSProposer(_scorer(macro=True), "actor", horizon=768, collect=False, late_ops=ops)
    ref = MSProposer(_scorer(macro=True), "actor", horizon=768, collect=False)
    monkeypatch.setattr(ops, "legal", lambda *_: ())
    late_rng, original_rng = random.Random(9), random.Random(9)
    late_macro, original_macro = random.Random(4), random.Random(4)
    for step in range(8):
        actual = actor(d, (parent,), step, late_rng, late_macro)
        expected = ref(d, (parent,), step, original_rng, original_macro)
        assert actual == expected
    assert ops.counts["late_fallback_to_legacy"] == 1
    assert late_rng.getstate() == original_rng.getstate()
    assert late_macro.getstate() == original_macro.getstate()


def test_certificate_cache_tracks_only_live_members_after_evictions() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    certs: dict[MS, ParentCertificate] = {}
    outcome = spatial_search.search_spatial(
        p,
        31002,
        60,
        capacity=4,
        est_only=True,
        optimize_est=True,
        max_proposals=90,
        certified_by_ms=certs,
    )
    assert outcome["counts"]["library_updates"] > 0
    assert set(certs) == {entry["ms"] for entry in outcome["library"]}


def test_disabled_switches_match_frozen_actor_trace() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    zero = CPUScorer(((np.zeros((WIDTH, FEATURES)), np.zeros(WIDTH)),))
    actor = MSProposer(zero, "actor", horizon=768, collect=False)
    events = []

    def observe(row: dict[str, Any], front: list[tuple[float, float]]) -> None:
        actor.observe(row, front)
        events.append({k: v for k, v in row.items() if k not in ("elapsed_s", "evaluation_s")})

    res = spatial_search.search_spatial(
        p,
        31002,
        60,
        max_proposals=96,
        est_only=True,
        optimize_est=True,
        protect_macro_parent_slots=True,
        compact_seen=True,
        retain_proposal_trace=False,
        defer_archive_diagnostics=True,
        spatial_proposer=actor,
        on_proposal=observe,
    )
    payload = {
        k: res[k] for k in ("archive", "library", "initialization", "initial_frame", "search_frame")
    }
    payload["events"] = events
    payload["history"] = [
        {k: v for k, v in row.items() if k != "elapsed_s"} for row in res["history"]
    ]
    actual = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    # Frozen by executing the original 4d16994 actor/search against the same native ABI.
    assert actual == "e2254aabf5b4ac439b23a4752f682b0d35ee84a30c4159fa3a64dbe38a15b8ff"
