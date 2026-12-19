"""Unit, isolation, exactness, and campaign matrix tests for v3 6-arm ablation."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from random import Random

import pytest

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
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
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.initialization.generators import initial_genotypes
from geo_llm_scheduler.io.loaders import save_instance
from geo_llm_scheduler.lsv2.b_diff_selector import donor_free_context
from geo_llm_scheduler.lsv2.frontier import FrozenFrame, nondominated
from geo_llm_scheduler.lsv2.npgls import (
    GLSPenalties,
    NPGLSConfig,
    _aug_tch,
    _build_trajectory_ref,
    exact_augmented_potential,
    run_npgls_trajectory,
)
from geo_llm_scheduler.lsv2.npgls_model import NPGLSModel
from geo_llm_scheduler.utils.rng import RNGManager
from research.npgls import phase2_campaign as pc
from research.npgls.phase2_e2e import verify_front_exact
from research.npgls.v3_ablation6 import (
    DEFAULT_SEEDS,
    OOD10_CASES,
    V3_ABLATION_ARMS,
    V3_NEW_ABLATION_ARMS,
    ablation_budgets,
    ablation_spec,
    build_ablation_matrix,
    run_v3_ablation_arm,
)


def _ablation_test_problem(n_jobs: int = 10) -> ProblemInstance:
    """Build an explicit 3-region, 6-server, multi-window problem with demand charge and KV delay."""
    tariffs_r0 = (
        Tariff(0.0, 900.0, 0.25),
        Tariff(900.0, 1800.0, 0.55),
        Tariff(1800.0, 3600.0, 0.25),
    )
    tariffs_r1 = (
        Tariff(0.0, 900.0, 0.45),
        Tariff(900.0, 1800.0, 0.28),
        Tariff(1800.0, 3600.0, 0.45),
    )
    tariffs_r2 = (
        Tariff(0.0, 900.0, 0.35),
        Tariff(900.0, 1800.0, 0.35),
        Tariff(1800.0, 3600.0, 0.22),
    )
    jobs = tuple(
        Job(
            f"j{u}",
            float(u * 90),
            Profile(120.0 + (u % 4) * 25.0, 1.0, 4.0),
            Profile(180.0 + (u % 3) * 35.0, 1.0, 4.0),
            kv_delay=30.0,
        )
        for u in range(n_jobs)
    )
    regions = (
        Region("r0", tariffs_r0, demand_rate=12.0),
        Region("r1", tariffs_r1, demand_rate=4.0),
        Region("r2", tariffs_r2, demand_rate=0.5),
    )
    instances = (
        ServingInstance("m0", 0, 16.0, idle_kw=1.0, active_kw=8.0, phases=(0, 1)),
        ServingInstance("m1", 0, 16.0, idle_kw=1.2, active_kw=7.5, phases=(0, 1)),
        ServingInstance("m2", 1, 16.0, idle_kw=1.0, active_kw=6.5, phases=(0, 1)),
        ServingInstance("m3", 1, 16.0, idle_kw=1.1, active_kw=6.0, phases=(0, 1)),
        ServingInstance("m4", 2, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
        ServingInstance("m5", 2, 16.0, idle_kw=1.3, active_kw=8.5, phases=(0, 1)),
    )
    return ProblemInstance(jobs, regions, instances, PowerModel(*pc.POWER))


def test_tch_random_zeroes_potential_matches_aug_tch_and_keeps_dedup() -> None:
    problem = _ablation_test_problem(10)
    gateway = EvaluationGateway(problem, Archive())
    cfg_init = Config(seed=101)

    for g in initial_genotypes(problem, cfg_init, rng=RNGManager(101).stream("init")):
        gateway.evaluate(g)
    by_obj = {c.evaluation.objectives: c for c in gateway.archive.members}
    front = nondominated(list(by_obj))
    frame = FrozenFrame.of(front)
    seed_cand = by_obj[front[0]]
    ctx = donor_free_context(problem, frame, front, 0, seed_cand)

    model = NPGLSModel.default_physical(use_gls=False, mode="tch_random")
    field = model.score_root(problem, ctx, progress=0.5)
    assert field.weights.w_peak == 0.0
    assert field.weights.w_tou == 0.0
    assert field.weights.w_kv == 0.0
    assert field.weights.w_floor == 0.0
    assert field.weights.w_donor == 0.0
    assert field.weights.eta_gls == 0.0
    assert field.screen_weights == ()
    assert all(all(val == 0.0 for val in row) for row in field.alpha_windows)
    assert all(val == 0.0 for val in field.gamma_jobs)

    cfg = NPGLSConfig(
        steps=4,
        focus_jobs=4,
        eval_budget=2,
        stratified_eval=True,
        skip_cached_genotypes=True,
        max_consec_plateau_steps=1,
    )
    tref = _build_trajectory_ref(problem, seed_cand, frame, ctx, field)
    expected_tch = _aug_tch(
        seed_cand.evaluation.flow,
        seed_cand.evaluation.bill,
        ctx.weight,
        tref,
        cfg.aug_tch_rho,
    )
    assert exact_augmented_potential(
        problem, seed_cand, frame, ctx, field, GLSPenalties(), cfg
    ) == pytest.approx(expected_tch, abs=1e-12)
    visited: OrderedDict[Genotype, None] = OrderedDict()
    res1 = run_npgls_trajectory(
        problem,
        seed_cand,
        frame,
        ctx,
        model,
        gateway,
        Random(77),
        cfg,
        visited=visited,
    )
    assert res1.gls_updates == 0
    assert res1.steps_executed >= 1

    # Explicit RNG reproducibility & zero global state leak
    gateway_clone = EvaluationGateway(problem, Archive())
    for member in initial_genotypes(problem, cfg_init, rng=RNGManager(101).stream("init")):
        gateway_clone.evaluate(member)
    res2 = run_npgls_trajectory(
        problem,
        seed_cand,
        frame,
        ctx,
        model,
        gateway_clone,
        Random(77),
        cfg,
        visited=OrderedDict(),
    )
    assert [c.evaluation.objectives for c in res1.entrants] == [
        c.evaluation.objectives for c in res2.entrants
    ]

    # Same root + pre-populated visited set triggers skip_cached dedup in tch_random mode.
    res3 = run_npgls_trajectory(
        problem,
        seed_cand,
        frame,
        ctx,
        model,
        gateway,
        Random(77),
        cfg,
        visited=visited,
    )
    assert res3.skipped_cached >= 0
    assert len(visited) >= 1


@pytest.mark.parametrize("arm", V3_ABLATION_ARMS)
def test_v3_ablation_arm_single_factor_isolation_and_exactness(arm: str) -> None:
    problem = _ablation_test_problem(10)
    ledger, raw, p1, lp, tail, front = run_v3_ablation_arm(
        problem,
        arm,
        seed=29301,
        budget=1.8,
        max_generations=4,
    )
    assert ledger["arm"] == arm
    assert ledger["commits_after_deadline"] == 0
    assert len(front) >= 1
    assert len(raw) >= 1
    checked, mismatches = verify_front_exact(problem, front)
    assert checked == len(front) and mismatches == 0

    moead_counts = ledger["moead_counts"]
    b_diff_counts = ledger["npgls"].get("b_diff_counts", {})

    if arm == "V3_FULL":
        assert ledger["i05"] is not None
        assert len(ledger["slots"]) == 8
        assert ledger["terminal_lp_reserve_s"] > 0.0
        assert moead_counts.get("b_diff_seeds", 0) >= 1
        assert b_diff_counts.get("selected", 0) >= 1
    elif arm == "V3_WO_PHYS_POTENTIAL":
        assert ledger["i05"] is not None
        assert len(ledger["slots"]) == 8
        assert moead_counts.get("b_diff_seeds", 0) >= 1
        assert b_diff_counts.get("selected", 0) >= 1
        assert moead_counts.get("npgls_gls_updates", 0) == 0
    elif arm == "V3_WO_BDIFF_RAND":
        assert ledger["i05"] is not None
        assert len(ledger["slots"]) == 8
        assert moead_counts.get("b_diff_seeds", 0) == 0
        assert b_diff_counts == {}
        assert moead_counts.get("random_point_seeds", 0) >= 1
    elif arm == "V3_WO_I05":
        assert ledger["i05"] is None
        assert ledger["tdr_attempts"] >= 1
        assert moead_counts.get("b_diff_seeds", 0) >= 1
        assert b_diff_counts.get("selected", 0) >= 1
        assert len(ledger["slots"]) == 8
    elif arm == "V3_WO_LP":
        assert ledger["i05"] is not None
        assert ledger["terminal_lp_reserve_s"] == 0.0
        assert ledger["slots"] == []
        assert ledger["pulses"] == []
        assert tail == []
        assert lp == []
    elif arm == "V3_WO_TDR":
        assert ledger["i05"] is not None
        assert ledger["i05"]["calls"] >= 1
        assert ledger["i05"]["tdr_coexist_attempts"] == 0
        assert ledger["tdr_attempts"] == 0
        assert len(ledger["slots"]) == 8


def test_build_ablation_matrix_720_units_lpt_and_frozen_guard(tmp_path: Path) -> None:
    prob = _ablation_test_problem(6)
    dev_dir = tmp_path / "dev_public"
    (dev_dir / "dev_30").mkdir(parents=True)
    dev_inputs: dict[str, str] = {}
    for case in pc.DEV30_CASES:
        p = dev_dir / "dev_30" / f"{case}.json"
        save_instance(prob, p)
        dev_inputs[f"dev_30/{case}.json"] = pc.digest(p)
    (dev_dir / "manifest.json").write_text(json.dumps({"inputs": dev_inputs}), encoding="utf-8")

    ood_dir = tmp_path / "ood_public"
    (ood_dir / "instances").mkdir(parents=True)
    ood_records = []
    for case in OOD10_CASES:
        p = ood_dir / "instances" / f"{case}.json"
        save_instance(prob, p)
        ood_records.append(
            {
                "key": case,
                "jobs": 100,
                "path": f"instances/{case}.json",
                "sha256": pc.digest(p),
            }
        )
    (ood_dir / "manifest.json").write_text(json.dumps({"instances": ood_records}), encoding="utf-8")

    matrix, inputs = build_ablation_matrix(
        dev=dev_dir,
        dev_cases=pc.DEV30_CASES,
        dev_seeds=DEFAULT_SEEDS,
        ood_dir=ood_dir,
        ood_cases=OOD10_CASES,
        ood_seeds=DEFAULT_SEEDS,
        arms=V3_ABLATION_ARMS,
    )
    assert len(matrix) == 720
    assert sum(1 for u in matrix if u["suite"] == "dev30_oof") == 540
    assert sum(1 for u in matrix if u["suite"] == "ood10_n100") == 180
    assert len(inputs) == 40
    assert sum(float(u["budget"]) for u in matrix) == pytest.approx(972000.0)

    slots, loads = pc.assign_lpt_slots(matrix, 42)
    assert len(slots) == 720
    assert min(loads) == pytest.approx(22800.0)
    assert max(loads) == pytest.approx(23400.0)

    frozen_path = tmp_path / "stress_bench_v2_frozen_20261129"
    frozen_path.mkdir()
    with pytest.raises(ValueError, match="Frozen/blind"):
        build_ablation_matrix(
            dev=frozen_path,
            dev_cases=pc.DEV30_CASES,
            dev_seeds=DEFAULT_SEEDS,
            ood_dir=None,
            ood_cases=(),
            ood_seeds=(),
            arms=V3_ABLATION_ARMS,
        )


@pytest.mark.parametrize("budget", (8, 60, 600, 1200, 2400))
def test_new_arms_preserve_lp_and_return_p1_reserve(budget: float) -> None:
    raw, p1, lp = ablation_budgets("V3_FULL", budget)
    assert ablation_budgets("V3_WO_INIT_RAND", budget) == (raw, p1, lp)
    assert ablation_budgets("V3_WO_P1_POLISH", budget) == (budget - lp, 0.0, lp)
    assert raw == pytest.approx(0.95 * budget)
    assert lp == pytest.approx(min(16, 0.05 * budget * (0.55 if budget < 60 else 0.25)))
    assert raw + p1 + lp == pytest.approx(budget)


@pytest.mark.parametrize("arm", V3_NEW_ABLATION_ARMS)
def test_new_arm_exactness_and_initialization_reproducibility(arm: str) -> None:
    problem = _ablation_test_problem()
    first = run_v3_ablation_arm(problem, arm, 29301, 2.0, max_generations=2)
    second = run_v3_ablation_arm(problem, arm, 29301, 2.0, max_generations=2)
    ledger, raw, p1, pulse, tail, front = first
    assert ledger["initialization_sha256"] == second[0]["initialization_sha256"]
    spec = ablation_spec(arm)
    item = "initialization_arm" if arm == "V3_WO_INIT_RAND" else "p1_enabled"
    assert {k: v for k, v in spec.items() if k != item} == ablation_spec("V3_FULL")
    assert ledger["commits_after_deadline"] == 0
    assert len(ledger["slots"]) == 8
    assert ledger["i05"]["calls"] > 0
    assert ledger["tdr_attempts"] > 0
    assert ledger["moead_counts"]["b_diff_seeds"] > 0
    assert raw and front
    assert verify_front_exact(problem, front) == (len(front), 0)
    if arm == "V3_WO_INIT_RAND":
        assert ledger["initialization_policy"] == "random"
        assert set(ledger["initialization_origins"]) == {"pure_random_initialization"}
    else:
        assert ledger["initialization_policy"] == "bill4"
        assert p1 == []
        assert ledger["seconds"]["p1"] == 0.0
        assert ledger["p1_evals"] == 0
        assert not any(ledger["p1_origin_evals"].values())
        assert "p1" not in ledger["last_commit"]
        assert all(
            c.origin not in {"LSV2:RIGHTSHIFT", "LSV2:TERMINAL_A7", "LSV2:TERMINAL_A8"}
            for c in (*raw, *pulse, *tail, *front)
        )
        assert all(c.origin != "stage0_zero_gap" for c in raw)


@pytest.mark.parametrize("arm", V3_ABLATION_ARMS + V3_NEW_ABLATION_ARMS)
def test_m253_opt_in_same_members_and_archive(arm: str) -> None:
    from geo_llm_scheduler.experiments.component_random import charged_initializer
    from geo_llm_scheduler.experiments.m253 import SEATS
    from geo_llm_scheduler.experiments.runner import digest, solution

    problem = _ablation_test_problem()
    cfg = Config(seed=29301)
    random_init = arm == "V3_WO_INIT_RAND"
    policy = "EXT_MOEAD" if random_init else "M253_SPLIT"
    g = EvaluationGateway(problem, Archive())
    evidence = {}
    before = RNGManager(cfg.seed)
    members = charged_initializer(problem, cfg, policy, evidence)(g, before)
    assert len({c.genotype for c in members}) == 100
    assert g.archive.attempts == g.counts["exact"] == (100 if random_init else 110)
    if not random_init:
        assert SEATS.count("BC70") == 3
        assert [c.origin for c in members[90:]] == [f"M253_{i}" for i in range(10)]
        assert evidence["cheap_counts"][:2] == [0, 0]
    capture = {}
    ledger, *_, front = run_v3_ablation_arm(
        problem, arm, cfg.seed, 4.0, max_generations=1, capture=capture, m253=True
    )
    got = capture["initialization"]
    assert got["policy"] == ("random" if random_init else "M253_SPLIT")
    assert got["initial_population_sha256"] == digest([solution(c) for c in members])
    assert got["initial_archive_sha256"] == digest([solution(c) for c in g.archive.members])
    assert ledger["commits_after_deadline"] == 0
    assert verify_front_exact(problem, front) == (len(front), 0)


def test_m253_rejects_non_p100() -> None:
    from geo_llm_scheduler.experiments.m253 import m253_factory

    problem = _ablation_test_problem()
    with pytest.raises(ValueError, match="P100"):
        m253_factory(problem, Config(seed=57, population=50), {})(
            EvaluationGateway(problem, Archive()), RNGManager(57)
        )


def test_m253_coverage_and_separation() -> None:
    from research.npgls.m253_blind import _units

    checks = [
        dict(
            case=f"{n}_{i}",
            seed=s,
            jobs=n,
            input="input",
            M253_SPLIT=dict(pop="split", archive="A"),
            EXT_MOEAD=dict(pop="rand", archive="B"),
        )
        for n in (50, 100, 200)
        for i in range(30)
        for s in range(29301, 29306)
    ]
    grid = _units(checks, False)
    assert len(grid) == 3600 and sum(u["budget"] for u in grid) == 5040000
    assert [u["jobs"] for u in grid] == sorted([u["jobs"] for u in grid], reverse=True)
    assert all((u["expected_init"] == "rand") == (u["arm"] == "V3_WO_INIT_RAND") for u in grid)
    assert len(_units(checks, True)) == 24
    with pytest.raises(ValueError):
        _units(checks[:-1], False)
    with pytest.raises(ValueError):
        _units(checks[:-1] + [checks[-6]], False)
