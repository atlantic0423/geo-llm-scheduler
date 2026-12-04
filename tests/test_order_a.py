"""V2.4 transaction, proposal law and adjudication regressions."""

from __future__ import annotations

import importlib.util
import random
from collections import Counter
from pathlib import Path

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, EvaluationResult, Genotype, Schedule
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import Frame, SkeletonCurve
from geo_llm_scheduler.neural_timing.ms_policy import MACRO, Routes
from geo_llm_scheduler.neural_timing.order_a import Descent, OrderAActor, select_endpoint_parent
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.second_est import SecondEST, SecondESTMode, SecondESTScreen
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal
from geo_llm_scheduler.neural_timing.spatial_lns import ParentCertificate
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial


def _candidate(flow: float, bill: float, start: float = 0.0) -> Candidate:
    return Candidate(
        Genotype((0, 0), (0, 0)),
        Schedule((start, start)),
        EvaluationResult(True, flow, bill, (), ()),
        "test",
    )


def test_second_screen_limits_near_ties_and_audits_every_32() -> None:
    screen = SecondESTScreen(enabled=True)
    archive = Archive()
    archive.consider(_candidate(1.0, 1.0))
    assert screen.decision(archive.members, (1 + 1.5e-9, 1 + 1.5e-9)) == "exact"
    assert [screen.decision(archive.members, (2.0, 2.0)) for _ in range(32)] == ["skip"] * 31 + [
        "audit"
    ]
    good = _candidate(2.0, 2.0, 1.0)
    screen.audit(archive, good, (2.0, 2.0))
    with pytest.raises(AssertionError, match="full certification"):
        screen.audit(archive, _candidate(0.9, 0.9, 1.0), (2.0, 2.0))
    assert (screen.eligible, screen.skipped, screen.audits) == (32, 31, 1)
    assert not screen.enabled


def test_second_native_certification_preserves_order_and_ssgs_replays_short() -> None:
    pytest.importorskip("_neural_timing")
    problem = make_problem()
    domain = SpatialDomain(problem)
    rng = random.Random(131)
    engine = BatchEngine(problem)
    checked: Counter[str] = Counter()
    for _ in range(128):
        ms = tuple(m for routes in domain.routes for m in rng.choice(routes))
        second = SecondEST.extract(engine.build_witnesses(ms))
        if second is not None:
            candidate = second.certify(engine, replay=True)
            assert candidate.genotype.os == tuple(o // 2 for o in second.order)
            assert candidate.schedule.starts == second.starts
            assert candidate.evaluation.objectives == second.objectives
            assert candidate.origin == "est2:" + second.origin
            checked[second.origin] += 1
    assert checked["short_remaining"] > 0


def _observed(
    mode: SecondESTMode,
    fixed: list[SpatialProposal] | None = None,
    *,
    explicit: bool = True,
) -> tuple[dict, dict[MS, ParentCertificate], list[SpatialProposal], list[dict]]:
    problem = make_problem()
    actor = OrderAActor(31002, "M0_base")
    cert: dict[MS, ParentCertificate] = {}
    rows: list[dict] = []
    proposals: list[SpatialProposal] = []

    def propose(domain, members, n, rng, macro_rng):
        result = actor(domain, members, n, rng, macro_rng) if fixed is None else fixed[n]
        proposals.append(result)
        return result

    def observe(row, front):
        actor.observe(row, front)
        rows.append({k: v for k, v in row.items() if k not in ("elapsed_s", "evaluation_s")})

    def boundary(view, rng, macro_rng):
        return mode

    kwargs = dict(second_est_mode=mode, order_a_boundary=boundary) if explicit else {}
    result = search_spatial(
        problem,
        31002,
        120,
        est_only=True,
        optimize_est=True,
        max_proposals=96,
        compact_seen=True,
        defer_archive_diagnostics=True,
        protect_macro_parent_slots=True,
        certified_by_ms=cert,
        spatial_proposer=propose,
        on_proposal=observe,
        **kwargs,
    )
    return result, cert, proposals, rows


def test_default_off_and_archive_only_preserve_parent_search() -> None:
    pytest.importorskip("_neural_timing")
    default, cert, original, trace = _observed("off", explicit=False)
    off, cert_off, _, trace_off = _observed("off")
    assert trace == [{k: v for k, v in row.items() if k != "order_a_child_ms"} for row in trace_off]
    for key in ("initialization", "initial_frame", "search_frame", "archive", "library"):
        assert default[key] == off[key]
    assert cert == cert_off

    e1, c1, _, _ = _observed("archive", original)
    assert e1["counts"]["est2_exact_work"]
    for key in ("initialization", "initial_frame", "search_frame", "library"):
        assert e1[key] == off[key]
    assert c1 == cert
    for mode in ("tight_lib", "lib"):
        arm, _, _, _ = _observed(mode, original)
        assert arm["archive"] == e1["archive"]
        assert arm["counts"]["distinct_ms_evaluated"] == e1["counts"]["distinct_ms_evaluated"]


def test_seed_second_est_does_not_publish_on_deadline(monkeypatch) -> None:
    pytest.importorskip("_neural_timing")
    world = make_problem()
    clock = [0.0]
    original = Archive.consider

    def interrupt(self, candidate):
        inserted = original(self, candidate)
        if candidate.origin.startswith("est2:"):
            clock[0] = 65.0
        return inserted

    monkeypatch.setattr(Archive, "consider", interrupt)
    kwargs = dict(est_only=True, optimize_est=True, max_proposals=0, clock=lambda: clock[0])
    before = search_spatial(world, 31002, 60, **kwargs)
    after = search_spatial(world, 31002, 60, second_est_mode="lib", **kwargs)
    for key in ("archive", "library", "initial_frame", "search_frame"):
        assert before[key] == after[key]
    assert after["counts"]["est2_exact_work"] == 1
    assert "seed_est2_committed" not in after["counts"]


def test_mode_endpoint_parent_mixture_and_cheap_legal_weights() -> None:
    members = tuple(SkeletonCurve((i, i), ((10.0 + i, 100.0 - i),)) for i in range(8))
    rng = random.Random(241)
    for cheap in (False, True):
        draws = Counter(
            select_endpoint_parent(members, cheap=cheap, rng=rng)[0].ms[0] for _ in range(12000)
        )
        assert set(draws) == (set(range(4, 8)) if cheap else set(range(4)))
        assert 0.55 < draws[7 if cheap else 0] / 12000 < 0.70
    actor = OrderAActor(31002, "M2_cheap")
    routes = Routes((), {}, {}, {}, [], (0, 1, 4))
    selected = Counter(actor._order_operator(1, routes) for _ in range(9000))
    assert tuple(selected[k] / 9000 for k in (0, 1, 4)) == pytest.approx(
        (0.5, 1 / 6, 1 / 3), abs=0.018
    )
    assert all(actor._order_operator(k, routes) == k for k in range(MACRO, MACRO + 3))


def test_m3_slot_uses_independent_support_and_reuses_partners(monkeypatch) -> None:
    p = make_problem()
    d = SpatialDomain(p)
    a = tuple(m for routes in d.routes for m in routes[0])
    b = tuple(m for routes in d.routes for m in routes[-1])
    parent = SkeletonCurve(a, ((1.0, 2.0),))
    members = (parent, SkeletonCurve(b, ((2.0, 1.0),)))
    actor = OrderAActor(31002, "M3_k0")
    context = Routes((), {}, {}, {}, [], ())
    checks = 0
    original = actor.recombine._partners

    def partners(*args):
        nonlocal checks
        checks += 1
        return original(*args)

    monkeypatch.setattr(actor.recombine, "_partners", partners)
    assert actor._order_macro_menu(d, members, parent, (), context, 3, ()) == ()
    assert actor._order_macro_menu(d, members, parent, (), context, 4, ()) == (MACRO,)
    assert isinstance(actor._order_macro(MACRO, d, members, parent, ()), SpatialProposal)
    assert checks == 1
    assert actor.telemetry["recombine_without_legacy_transfer"] == 1


def test_descent_precommit_reference_step_and_switch() -> None:
    actor = OrderAActor(31002, "M3_k10")
    p = Frame((0.0, 0.0), (10.0, 10.0))
    objective = (15.0, 5.0)
    ms = (0, 0)
    row = dict(
        outcome="rejected",
        operator="elite_gap_recombine",
        order_a_child_ms=ms,
        est_objectives=objective,
    )
    actor.pre_frame = p
    actor.observe(row, [])
    assert actor.descent is None
    actor.pre_frame = p.cover((objective,))
    actor.observe(row, [])
    assert actor.descent is not None
    actor.did_descent = True
    for outcome in ("duplicate", "empty", "no_witness"):
        actor.observe(dict(outcome=outcome), [])
    assert actor.descent.remaining == 7
    assert actor.descent.ms == ms
    actor.switch("M3_k10")
    assert actor.descent is None
    assert Descent.start(ms, (11.0, 5.0), p) is None


def test_a1_gate_rejects_loss_of_feasible_tight_cap_and_a2_spec_has_distinct_families() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_order_a", Path(__file__).resolve().parents[1] / "scripts" / "run_order_a.py"
    )
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    arm = dict(online_ms=100, hv=0.0, bill=3.0)
    panel = {c: dict(off=arm.copy(), archive=arm.copy()) for c in runner.CASES}
    assert runner._a1_gate(panel, "archive")["passed"]
    panel["F06_200"]["archive"]["bill"] = None
    assert not runner._a1_gate(panel, "archive")["passed"]
    assert len({c.split("_")[0] for c in runner.CASES}) == 8


def test_first_gate_freezes_seed_and_groupwise_baselines() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_order_a", Path(__file__).resolve().parents[1] / "scripts" / "run_order_a.py"
    )
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    panel = {}
    features = {}
    for i, case in enumerate(runner.CASES):
        features[case] = [float(i >= 4), 0, 0, 0, 0]
        values = {m: {"hv": 0.5} for m in runner.MODES}
        values["M1_tight"]["hv"] = 1.0 if i < 4 else 0.94
        values["M2_cheap"]["hv"] = 0.96 if i < 4 else 1.0
        panel[case] = {str(seed): {m: r.copy() for m, r in values.items()} for seed in runner.SEEDS}
    gate = runner._first_gate(panel, features)
    assert gate["pass_second"] and gate["baseline"] == "M2_cheap"
    assert gate["xseed"] == pytest.approx(0.02)
    assert gate["drop1"] == pytest.approx(0.12 / 7)
    assert gate["lofo"] == pytest.approx(0.02)
    for case in runner.CASES[:4]:
        panel[case]["31003"]["M1_tight"]["hv"] = 0.93
    failed = runner._first_gate(panel, features)
    assert failed["winners"] == gate["winners"]
    assert failed["xseed"] < 0 and not failed["pass_second"]
