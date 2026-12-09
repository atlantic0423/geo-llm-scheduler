"""Cell arithmetic, no-label coalition, and reproducible bounded search."""

import os
import sys
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter
from types import ModuleType

import numpy as np
import pytest
from scipy.optimize import linprog

from geo_llm_scheduler.domain.models import (
    Genotype,
    Job,
    PowerModel,
    ProblemInstance,
    Profile,
    Region,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain, apply_moves
from research.pdcs import lp1b_kernel as kernel
from research.pdcs.oneb import EPS, b, cert, certify, f, independent, oneb, proven_lower, row
from research.pdcs.v2py.coalition import CoalitionSearch
from research.pdcs.v2py.engine import PythonBatchEngine
from research.pdcs.v2py.prefix import Est
from research.pdcs.v2py.spatial_search_iso import search_spatial


def timing_fixture(model):
    """Two servers share a peak area and a third server stays idle until global tail."""
    tariff = (Tariff(0.0, 500.0, 4.0), Tariff(500.0, 800.0, 1.0), Tariff(800.0, 3600.0, 0.5))
    jobs = (
        Job("tail", 0.0, Profile(100.0, 0.65, 2.0), Profile(1100.0, 0.40, 2.0)),
        Job("movable", 320.0, Profile(100.0, 0.45, 3.0), Profile(160.0, 0.6, 3.0), 20.0),
    )
    p = ProblemInstance(
        jobs,
        (Region("R1", tariff, 2.5), Region("R2", tariff, 3.0)),
        (
            ServingInstance("A", 0, 12.0, 0.5, 4.0),
            ServingInstance("B", 0, 10.0, 0.25, 3.0),
            ServingInstance("idle", 1, 10.0, 0.35, 4.0),
        ),
        model,
    )
    q = certify(p, Genotype((0, 0, 1, 1), (0, 0, 1, 1)), (0.0, 100.0, 380.0, 480.0), "fixture")
    assert q.evaluation.feasible
    return p, q


@pytest.mark.parametrize("beta", [1.0, 0.7, 0.35, 0.0])
@pytest.mark.parametrize("kappas", [(1.0, 1.0), (1.0, 0.35), (0.8, 0.2)])
def test_model_exact_and_zero_gap(beta, kappas):
    p, q = timing_fixture(PowerModel(beta, *kappas))
    engine = PythonBatchEngine(p)
    key = engine._tie_key(q.genotype.ms, Est(q.schedule.starts, (0, 1, 2, 3), f(q), "probe"))
    assert abs(key - b(q)) < 1e-11
    g = engine.build_witnesses(q.genotype.ms)
    assert g.candidate is not None
    assert abs(
        engine._tie_key(q.genotype.ms, engine._decode(q.genotype.ms, "spt")) - b(g.candidate)
    ) < 1e-11 or _both_est_exact(engine, q)
    cap = f(q) + 7.0
    v, report = oneb(p, q, cap)
    assert v is not None, report
    assert report["solves"] == 1 and report["safe_gap"] == 0
    assert abs(report["target_bill"] - b(v)) < 1e-7
    assert independent(p, row(q), cap, row(v), report) <= 1e-7


def _both_est_exact(engine, q):
    for policy in ("spt", "zero_target"):
        decoded = engine._decode(q.genotype.ms, policy)
        assert decoded is not None
        ev = certify(engine.problem, q.genotype, decoded.starts, "decoder")
        assert ev.evaluation.feasible
        assert abs(engine._tie_key(q.genotype.ms, decoded) - b(ev)) < 1e-11
    return True


def test_dual_signed_finite_differences_and_single_solver_call():
    p, q = timing_fixture(PowerModel(0.35, 1.0, 0.35))
    called = 0

    def solver(*args, **kw):
        nonlocal called
        called += 1
        return linprog(*args, **kw)

    cap = f(q) + 7.0
    maps = []
    c, note = oneb(p, q, cap, solver=solver, dual_out=maps)
    assert c is not None, note
    assert called == len(maps) == 1
    dual = maps[0]
    assert dual.flow_dual < -1e-6 and abs(dual.flow_residual) < 1e-8
    eps = 1e-3
    before, _ = oneb(p, q, cap - eps)
    after, _ = oneb(p, q, cap + eps)
    assert before is not None and after is not None
    flow_fd = (b(after) - b(before)) / (2 * eps)
    assert flow_fd == pytest.approx(dual.flow_dual, abs=2e-9)

    cell = kernel.initial_cell(p, q.genotype, q.schedule)
    obj, lhs, rhs, bounds, labels, _ = kernel.build_model(
        p, q.genotype, q.schedule, q.evaluation, cap, cell, 0.0
    )
    peak = max(dual.active_peaks, key=lambda k: abs(dual.peak_duals[k]))
    assert dual.peak_duals[peak] < 0
    k = labels.index(("IV_peak", *peak))
    rates = []
    for perturbation in (-eps, eps):
        shifted = rhs.copy()
        shifted[k] += perturbation
        fit = linprog(obj, A_ub=lhs, b_ub=shifted, bounds=bounds, method="highs-ds")
        assert fit.success
        rates.append(fit.fun)
    peak_fd = (rates[1] - rates[0]) / (2 * eps)
    assert peak_fd == pytest.approx(dual.peak_duals[peak], abs=2e-9)
    assert all(
        abs(dual.peak_duals[k]) <= 1e-9 and dual.peak_residuals[k] > 1e-8
        for k in dual.slack_zero_windows
    )
    with pytest.raises(TypeError):
        dual.peak_duals[peak] = 0
    print(
        "flow FD",
        flow_fd,
        "signed dual",
        dual.flow_dual,
        "peak FD",
        peak_fd,
        "signed dual",
        dual.peak_duals[peak],
    )


def block_fixture(beta=1.0):
    """Assignment has eight interchangeable unlabeled migrants and a demand entry wall."""
    tariff = (Tariff(0.0, 3600.0, 0.8),)
    jobs = tuple(
        Job(f"sample-{i * 13 + 71}", 0.0, Profile(590.0, 0.1, 1.0), Profile(10.0, 0.1, 1.0))
        for i in Random(521).sample(range(30), 8)
    )
    p = ProblemInstance(
        jobs,
        (Region("source", tariff, 25.0), Region("receiver", tariff, 20.0)),
        (ServingInstance("s", 0, 10.0, 0.1, 3.0), ServingInstance("r", 1, 10.0, 0.1, 3.0)),
        PowerModel(beta, 1.0, 0.35),
    )
    engine = PythonBatchEngine(p)
    q = engine.build_witnesses((0, 0) * len(jobs)).candidate
    assert q is not None
    return p, q, engine


def test_blind_block_uses_same_size_grid_and_crosses_a_real_exact_barrier():
    p, q, engine = block_fixture()
    domain = SpatialDomain(p)

    def propose(arm):
        return CoalitionSearch(domain, Random(17)).propose(q, arm)

    direct = propose("coalition_nodual")
    rand = propose("random_block")
    assert direct == propose("coalition_nodual") and rand == propose("random_block")
    assert (
        [len(x.mutation.touched) for x in direct]
        == [len(x.mutation.touched) for x in rand]
        == [4, 8]
    )
    assert all(domain.valid(x.mutation.ms) for x in direct + rand)
    assert any(x.atomic_sizes == (2, 2, 2, 2) for x in direct)
    single = apply_moves(p, q.genotype.ms, "single", {1: (1, 1)})
    after_one = engine.build_witnesses(single.ms).candidate
    after_four = engine.build_witnesses(direct[0].mutation.ms).candidate
    after_all = engine.build_witnesses(direct[-1].mutation.ms).candidate
    assert b(after_one) > b(q) and b(after_four) > b(q) and b(after_all) < b(q)
    assert f(after_all) == f(q)
    aligned = engine.aligned_candidate(after_all.genotype.ms, direct[-1].anchors)
    assert aligned is not None and aligned.evaluation.feasible
    print(
        "barrier Bill parent, single, 4, 8", *(b(x) for x in (q, after_one, after_four, after_all))
    )
    p0, q0, _ = block_fixture(0.0)
    assert all(
        k == 1
        for x in CoalitionSearch(SpatialDomain(p0), Random(17)).propose(q0, "coalition_nodual")
        for k in x.atomic_sizes
    )


def test_search_repeat_at_logical_budget():
    p, _, _ = block_fixture(0.35)
    outputs = [
        search_spatial(p, 219, 15.0, est_only=True, optimize_est=True, max_proposals=35)
        for _ in range(2)
    ]
    a, d = outputs
    assert a["initialization"] == d["initialization"]
    assert a["archive"] == d["archive"]
    assert a["counts"] == d["counts"]


def test_legacy_historical_regression():
    root = os.environ.get("PDCS_LEGACY_FIXTURES")
    if not root:
        pytest.skip("Set PDCS_LEGACY_FIXTURES to the isolated historical comparison inputs")
    raw = Path(root)
    module = ModuleType("_pdcs_legacy_fixture_kernel")
    sys.modules[module.__name__] = module
    try:
        exec(
            compile((raw / "lp1b_kernel.py").read_bytes(), str(raw / "lp1b_kernel.py"), "exec"),
            module.__dict__,
        )
        old = dict(
            kernel=module,
            np=np,
            proven_lower=proven_lower,
            EPS=EPS,
            b=b,
            f=f,
            cert=cert,
            certify=certify,
            perf_counter=perf_counter,
            guard=lambda: None,
        )
        old_text = (
            (raw / "oneb.py").read_text(encoding="utf-8").replace("from runtime import *", "")
        )
        exec(compile(old_text, str(raw / "oneb.py"), "exec"), old)
        for setup in (timing_fixture, lambda m: block_fixture()[:2]):
            p, q = setup(PowerModel(1.0, 0.6, 0.2))
            for factor in (0.998, 1.0, 1.02, 1.05, 1.10, 1.25, 1.5, 2.0):
                cap = f(q) * factor
                previous, base = old["oneb"](p, q, cap)
                current, new = oneb(p, q, cap)
                assert current == previous
                assert {k: v for k, v in new.items() if k in base and not k.endswith("_s")} == {
                    k: v for k, v in base.items() if not k.endswith("_s")
                }
    finally:
        sys.modules.pop(module.__name__, None)


def test_coalition_spreads_one_cheap_segment_and_certifies_undrifted_anchors():
    base, _, _ = block_fixture()
    source = Region("source", (Tariff(0.0, 3600.0, 4.0),), 20.0)
    receiver = Region("receiver", (Tariff(0.0, 350.0, 10.0), Tariff(350.0, 3600.0, 0.2)), 18.0)
    jobs = tuple(
        replace(j, prefill=Profile(250.0, 0.8, 1.0), decode=Profile(80.0, 0.8, 1.0))
        for j in base.jobs
    )
    p = replace(base, jobs=jobs, regions=(source, receiver))
    engine = PythonBatchEngine(p)
    root = engine.build_witnesses((0, 0) * len(p.jobs)).candidate
    assert root is not None
    search = CoalitionSearch(SpatialDomain(p), Random(4))
    assert {0, 1, 2} <= search._window_targets(root, 1, (0,), None).keys()
    assert search._window_targets(root, 1, (0,), None)[0] == 350.0
    blocks = search.propose(root, "coalition_nodual")
    assert [len(x.mutation.touched) for x in blocks] == [4, 8]
    final = blocks[-1]
    assert len(set(final.atom_windows)) >= 2
    assert final.anchors is not None and min(final.anchors[::2]) >= 350.0
    direct = certify(p, replace(root.genotype, ms=final.mutation.ms), final.anchors, "trial")
    assert direct.evaluation.feasible
    aligned = engine.aligned_candidate(final.mutation.ms, final.anchors)
    assert aligned is not None and aligned.schedule.starts == final.anchors


def test_seen_top_route_explores_another_without_exceeding_common_sizes():
    p, root, _ = block_fixture()
    other = replace(p.regions[1], name="alternative", demand_rate=21.0)
    p = replace(
        p,
        regions=(*p.regions, other),
        instances=(*p.instances, replace(p.instances[1], name="alternative", region=2)),
    )
    root = certify(p, root.genotype, root.schedule.starts, "fixture")
    search = CoalitionSearch(SpatialDomain(p), Random(1))
    first = search.propose(root, "coalition_nodual")
    assert {x.receiver for x in first} == {1}
    log = []
    forbidden = {x.mutation.ms for x in first}
    result = search.propose(root, "coalition_nodual", seen=forbidden.__contains__, route_log=log)
    assert {x.receiver for x in result} == {2}
    assert [len(x.mutation.touched) for x in result] == [4, 8]
    assert log[0]["seen"] == 2 and log[1]["emitted"] == [4, 8]
    assert search.propose(root, "coalition_nodual", allowed=lambda: False) == ()


@pytest.mark.parametrize(
    "budget, min_lp", [(5.0, 0.4), (18.0, 1.2), (120.0, 2.5), (1200.0, 24.0), (2400.0, 48.0)]
)
def test_stage_deadlines_reserve_lp_and_preserve_total_budget(budget, min_lp):
    from research.pdcs.v2py.tail import stage_deadlines

    upper, tail = stage_deadlines(budget)
    assert 0 < upper < tail < budget
    assert tail - upper == pytest.approx(0.04 * budget)
    assert budget - tail >= min_lp


def test_pulse_admission_reuses_the_certified_candidate(monkeypatch):
    from research.pdcs.v2py import spatial_search_iso as search

    p, root, _ = block_fixture(0.35)

    def repeated_exact(*args):
        pytest.fail("The archive admission path must use the immutable exact score")

    monkeypatch.setattr(search, "evaluate", repeated_exact, raising=False)

    class Pulse:
        arm = "pdcs_full"
        ledger = []

        def due(self, *unused):
            return "fixture" if not self.ledger else None

        def run(self, label, domain, members, started, cutoff, admit, seen):
            self.ledger.append({"roots": []})
            admit(root)
            return ()

    result = search.search_spatial(
        p, 17, 15.0, est_only=True, optimize_est=True, capacity=2, max_proposals=2, pulse=Pulse()
    )
    assert result["counts"]["pulse_exact_reuses"] == 1


def test_terminal_dispatch_reserve_stops_before_a_known_expensive_step(monkeypatch):
    from random import Random

    from geo_llm_scheduler.archive.pareto import Archive
    from geo_llm_scheduler.neural_timing import terminal_refine

    p, root, _ = block_fixture()
    archive = Archive()
    archive.consider(root)

    def expensive_proposal(*args):
        pytest.fail("A proposal that cannot fit in the handoff window was dispatched")

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("costly", expensive_proposal),))
    result, ledger, history = terminal_refine.refine_archive(
        p, archive, Random(4), lambda: 0.95, 1.0, dispatch_floor_s={"costly": 0.1}
    )
    assert result is archive and not history
    assert ledger["stop"] == "dispatch_guard" and ledger["calls"] == []


def test_terminal_cap_anchor_accepts_mixed_serialized_order_types():
    from research.pdcs.oneb import cap_anchor

    common = dict(flow=10.0, bill=3.0, ms=(0, 0, 1, 1))
    explicit = dict(common, os=(0, 1, 0, 1))
    default = dict(common, os=[0, 0, 1, 1])
    assert cap_anchor([explicit, default], 10.0) is default
    assert cap_anchor([explicit, default], 9.0) is default
