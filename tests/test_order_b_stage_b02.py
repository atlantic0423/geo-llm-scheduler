"""V2.1 conflict bounds, rollback, and preregistered paired verdict boundaries."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from geo_llm_scheduler.domain.models import (
    Genotype,
    Job,
    ProblemInstance,
    Profile,
    Region,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.order_b_conflict import (
    ConflictRepair,
    _State,
    repair_conflict_parity,
)
from geo_llm_scheduler.neural_timing.order_b_parity_decision import (
    MAIN_CASES,
    Bills,
    decide,
    paired_gain,
    progress,
)
from geo_llm_scheduler.neural_timing.pools import legal_paths
from geo_llm_scheduler.scheduling.ssgs import decode


def _machine(region: int, name: str, phases: tuple[int, ...] = (0, 1)) -> ServingInstance:
    return ServingInstance(name, region, 16.0, 0.5, 1.0, phases)


def _problem(jobs: tuple[Job, ...], machines: tuple[ServingInstance, ...]) -> ProblemInstance:
    regions = tuple(
        Region(str(r), (Tariff(0, 10000, 1),), 0)
        for r in range(1 + max(m.region for m in machines))
    )
    return ProblemInstance(jobs, regions, machines)


def test_seven_axis_bound_and_effective_exact_capacity() -> None:
    p = Profile(100, 0.7, 6.4)
    d = Profile(110, 0.4, 11.2)
    joined = _problem((Job("j0", 0, p, d),), (_machine(0, "a"),))
    axes = ConflictRepair(joined).recompute((0, 0)).machine[0]
    assert axes[0] == pytest.approx(114)
    assert axes[1] == pytest.approx(117)
    assert tuple(axes[2:]) == (100, 110, 210, 110, 210)
    mixed = _problem(
        (Job("j0", 0, p, Profile(10, 0.1, 1)), Job("j1", 0, Profile(100, 0.4, 11.2), p)),
        (_machine(0, "a"), _machine(0, "b")),
    )
    mixed_axis = ConflictRepair(mixed).recompute((0, 1, 0, 1)).machine[0]
    assert tuple(mixed_axis[2:]) == (100, 100, 200, 100, 0)

    near = Profile(100, 0.5000000002, 8.0)
    exact = _problem((Job("j0", 0, near, near), Job("j1", 0, near, near)), (_machine(0, "a"),))
    genotype = Genotype((0, 0, 0, 0), (0, 1, 0, 1))
    schedule = decode(exact, genotype)
    assert evaluate(exact, genotype, schedule).feasible
    assert schedule.horizon(exact) == 200
    assert np.all(ConflictRepair(exact).recompute(genotype.ms).machine <= 200)


def test_region_prefill_and_decode_pools() -> None:
    p, d = Profile(100, 0.8, 8), Profile(40, 0.8, 8)
    prob = _problem(
        (Job("a", 0, p, d), Job("b", 0, p, d)),
        (
            _machine(0, "p", (0,)),
            _machine(0, "d0", (1,)),
            _machine(0, "d1", (1,)),
        ),
    )
    axes = ConflictRepair(prob).recompute((0, 1, 0, 2))
    assert axes.pools[0] == pytest.approx((280 / 3, 200, 40))
    assert axes.region[0] == 200
    assert all(a != b for route in legal_paths(prob) for a, b in route)


def test_incremental_matches_fsum_and_removes_unique_maximum() -> None:
    rng = random.Random(102)
    problem = _problem(
        tuple(
            Job(str(i), 0, Profile(i + 10.1, 0.57, 7.88), Profile(i + 5.3, 0.4, 9.1))
            for i in range(40)
        ),
        (_machine(0, "a"), _machine(0, "b"), _machine(1, "c")),
    )
    prepared = ConflictRepair(problem)
    state = _State(prepared, (0, 0) * 40)
    state.apply(39, 2, 2)
    assert state.axes().machine[0, 6] == pytest.approx(91.4)
    state.apply(38, 1, 1)
    assert state.axes().machine[0, 6] == pytest.approx(89.4)
    for _ in range(200):
        colocated = [j for j, (x, y) in enumerate(state.assignments) if x == y]
        j = rng.choice(colocated)
        m = int(state.assignments[j, 0])
        candidate = rng.choice([x for x in range(3) if x != m])
        phase = rng.choice((0, 1, 2)) if m < 2 and candidate < 2 and len(colocated) > 1 else 2
        state.apply(j, candidate, phase)
        observed = state.axes()
        rebuilt = prepared.recompute(state.skeleton())
        np.testing.assert_allclose(observed.machine, rebuilt.machine, atol=1e-12, rtol=0)
        np.testing.assert_allclose(observed.pools, rebuilt.pools, atol=1e-12, rtol=0)


def test_a_legal_unraised_and_b_rolls_back_plateau() -> None:
    p = Profile(100, 0.6, 9.6)
    jobs = Job("a", 0, p, p, 60), Job("b", 0, p, p, 60)
    isolated = _problem(jobs, (_machine(0, "a"), _machine(0, "b"), _machine(1, "c")))
    config = ConflictRepair(isolated)
    start = (0, 0, 2, 2)
    result = config.repair(start, allow_a=False, allow_b=True)
    assert result.ms == start and result.b_moves == 0 and result.b_rolled_back == 1
    assert config.repair(start, allow_a=False, allow_b=True) == result
    a = config.repair((0, 0, 0, 0), allow_a=True, allow_b=False)
    assert a.a_moves > 0 and a.b_moves == 0
    assert config.recompute(a.ms).peak <= config.recompute((0, 0, 0, 0)).peak
    assert all(a.ms[2 * j : 2 * j + 2] in path for j, path in enumerate(legal_paths(isolated)))
    only = _problem(jobs[:1], (_machine(0, "a"), _machine(0, "b")))
    fixed = repair_conflict_parity(only, (0, 0), allow_a=False, allow_b=True)
    assert fixed in legal_paths(only)[0]
    assert ConflictRepair(only).recompute(fixed).peak == 100
    with pytest.raises(ValueError, match="Illegal"):
        config.repair((0, 2, 0, 0), allow_a=True, allow_b=True)


def test_all_26_frozen_specialist_controls_do_not_split() -> None:
    workspace = Path(__file__).resolve().parents[3]
    old = workspace / "outputs/order_b_stage_b01_20261204/cases"
    public = workspace / "outputs/stress_bench_v2_dev_20261129/dev_30"
    if not old.is_dir() or not public.is_dir():
        pytest.skip("Frozen, local public Dev evidence required for this integration test")
    count = 0
    for case in ("F04_50", "F04_100", "F03_50"):
        cfg = ConflictRepair(load_instance(public / f"{case}.json"))
        rows = json.loads((old / f"{case}.json").read_bytes())["rows"]
        for row in rows:
            if row["source"] not in ("static_balanced", "v2_frozen"):
                continue
            count += 1
            for a, b in ((True, False), (False, True), (True, True)):
                ms = tuple(row["ms"])
                result = cfg.repair(ms, allow_a=a, allow_b=b)
                assert result.b_moves == 0
                assert sum(p != d for p, d in zip(result.ms[::2], result.ms[1::2])) == row["splits"]
    assert count == 26


def test_priority_is_mutually_exclusive_and_observes_convergence() -> None:
    h, baseline = 10.0, 9.0
    not_met = progress(Bills(9.51, 9.51, 9.8, 9.8), h, baseline)
    strong = Bills(9.49, 9.49, 9.8, 9.75)
    strong_metrics = progress(strong, h, baseline)
    close_at_half = progress(Bills(9.50, 9.50, 9.51, 9.51), h, baseline)
    bad_convergence = progress(Bills(9.70, 9.49, 9.8, 9.75), h, baseline)
    assert close_at_half.passes and close_at_half.converged
    pair = paired_gain(strong, Bills(9.8, 9.8, 9.8, 9.8), 1)
    assert pair.bill_passes and pair.unlock_passes

    assert decide({"v2_ab": dict(zip(MAIN_CASES, (not_met, strong_metrics)))}, {}).verdict == (
        "PARITY_WALL_UNBROKEN"
    )
    fits = {"v2_ab": dict.fromkeys(MAIN_CASES, strong_metrics)}
    pairs = {"v2_ab": dict.fromkeys(MAIN_CASES, pair)}
    assert decide(fits, pairs).verdict == "PARITY_UNLOCKS_NEURAL_OS"
    assert decide(
        {**fits, "static_a_only": dict.fromkeys(MAIN_CASES, close_at_half)}, pairs
    ).verdict == ("PARITY_PLUS_RULES_SUFFICE")
    fits["v2_ab"]["F08_200"] = bad_convergence
    decision = decide(fits, pairs)
    assert decision.verdict == "INCONCLUSIVE"
    assert decision.reasons["v2_ab"] == ("CONVERGENCE_NOT_MET",)


def test_existing_os_gain_and_rescue_pairing() -> None:
    panels = (
        (
            6.351646666666666,
            6.282966666666668,
            6.291646666666666,
            6.292646666666666,
            6.346646666666666,
            6.347646666666666,
        ),
        (
            14.474366666666668,
            14.193246666666667,
            14.324366666666668,
            14.324366666666668,
            14.384366666666668,
            14.384366666666668,
        ),
    )
    source, controls = {}, {}
    for case, (h, b, o, o0, c, c0) in zip(MAIN_CASES, panels, strict=True):
        cand = Bills(o, o, c, c)
        source[case] = progress(cand, h, b)
        controls[case] = paired_gain(cand, Bills(o0, o0, c0, c0), h - b)
        assert controls[case].delta_unlock == 0
    decision = decide({"v2_ab": source}, {"v2_ab": controls})
    assert decision.verdict == "INCONCLUSIVE"
    assert "ATTRIBUTION_EXISTING_OS_NOT_SPLIT_UNLOCKED" in decision.reasons["v2_ab"]
    rescue = Bills(9.8, 9.7, None, None)
    miss = Bills(None, None, None, None)
    assert paired_gain(rescue, miss, 1).unique_unlock_rescue
    assert paired_gain(rescue, rescue, 1).unlock_noninferior
    assert not paired_gain(rescue, rescue, 1).unlock_passes
    assert not paired_gain(rescue, Bills(9.7, 9.7, 9.7, 9.7), 1).unique_unlock_rescue
    exact_boundary = paired_gain(Bills(9.5, 9.5, 9.54, 9.54), Bills(9.54, 9.54, 9.56, 9.56), 0.2)
    assert exact_boundary.bill_passes and exact_boundary.unlock_passes
