"""Phase 0 tests for MOEAD-B-DIFF selector, unbiased atomic N-PGLS, and MoeadMixin seam."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import pytest

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import (
    Candidate,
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
from geo_llm_scheduler.engine.run import run as run_engine
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import s4_decouple
from geo_llm_scheduler.initialization.generators import generate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.io.validation import validate_genotype
from geo_llm_scheduler.lsv2.b_diff_selector import (
    BDiffConfig,
    BDiffSelector,
    assignment_signature,
    donor_free_context,
    hamming_ms_distance,
    kv_delay_share,
    tie_saturation,
)
from geo_llm_scheduler.lsv2.frontier import FrozenFrame, nondominated
from geo_llm_scheduler.lsv2.moead_search import MoeadMixin, MoeadOptions, with_moead
from geo_llm_scheduler.lsv2.npgls import (
    GLSPenalties,
    NPGLSConfig,
    _build_step_snapshot,
    _build_trajectory_ref,
    _cmax_idle_tou_delta,
    _queue_insert_stats,
    _uncovered_fraction,
    estimate_move_delta,
    exact_augmented_potential,
    extract_move_delta_features,
    generate_atomic_moves,
    materialize_move,
    run_npgls_trajectory,
    select_focus_jobs,
    update_gls_penalties,
)
from geo_llm_scheduler.lsv2.npgls_model import (
    LearnedWeights,
    NPGLSModel,
    extract_context_vector,
    get_problem_cache,
)
from geo_llm_scheduler.lsv2.npgls_train import (
    PreferenceBatch,
    TrajBOPOConfig,
    build_preference_batch,
    evaluate_offline_ranking,
    learned_weights_to_params,
    params_to_learned_weights,
    score_moves_numpy,
    train_traj_bopo,
    traj_bopo_loss_and_grad,
)
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.rng import RNGManager


def _public_dev_dir() -> Path:
    """Resolve optional local public dev_30/contract_28 directory without machine-specific paths."""
    override = os.environ.get("GEO_LLM_PUBLIC_DEV_DIR")
    if override:
        return Path(override)
    for parent in Path(__file__).resolve().parents[1:4]:
        candidate = parent / "outputs" / "stress_bench_v2_dev_20261129"
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parents[1] / "outputs" / "stress_bench_v2_dev_20261129"


PUBLIC_DEV_DIR = _public_dev_dir()
CONTRACT_28_DIR = PUBLIC_DEV_DIR / "contract_28"


def _tie_peak_plateau_problem() -> ProblemInstance:
    """Two-region, two-window tie-peak synthetic counterexample.

    Region 0 has high demand_rate (100 CNY/kW) and low TOU (0.10 CNY/kWh).
    Region 1 has zero demand_rate and slightly higher TOU (0.12 CNY/kWh).
    Job 0 runs in [0, 900) and Job 1 runs in [900, 1800). Starting with both in
    Region 0 creates a strict two-window tie peak (10 kW in w0 and w1):
    moving EITHER job alone to Region 1 leaves the other window at 10 kW,
    keeping Demand Charge unchanged while increasing TOU by +0.05 CNY.
    Only a 2-step atomic chain escaping the flat/uphill 1-step bill barrier
    collapses the peak and saves ~1000 CNY.
    """
    tariffs_r0 = (Tariff(0.0, 3600.0, 0.10),)
    tariffs_r1 = (Tariff(0.0, 3600.0, 0.12),)
    jobs = (
        Job("j0", 0.0, Profile(450.0, 0.5, 4.0), Profile(450.0, 0.5, 4.0), kv_delay=0.0),
        Job("j1", 900.0, Profile(450.0, 0.5, 4.0), Profile(450.0, 0.5, 4.0), kv_delay=0.0),
    )
    regions = (
        Region("r0", tariffs_r0, demand_rate=100.0),
        Region("r1", tariffs_r1, demand_rate=0.0),
    )
    instances = (
        ServingInstance("m0", 0, 16.0, idle_kw=0.0, active_kw=10.0, phases=(0, 1)),
        ServingInstance("m1", 1, 16.0, idle_kw=0.0, active_kw=10.0, phases=(0, 1)),
    )
    return ProblemInstance(jobs, regions, instances, PowerModel(beta=1.0))


def _heavy_kv_region_problem() -> ProblemInstance:
    """Single-region multi-server problem with heavy KV delay for unbiased M2 tests."""
    tariffs = (Tariff(0.0, 3600.0, 0.50),)
    jobs = tuple(
        Job(
            f"j{u}",
            float(u * 20),
            Profile(40.0, 0.4, 4.0),
            Profile(60.0, 0.4, 4.0),
            kv_delay=120.0,
        )
        for u in range(4)
    )
    regions = (
        Region("r0", tariffs, demand_rate=25.0),
        Region("r1", tariffs, demand_rate=15.0),
    )
    instances = (
        ServingInstance("r0_m0", 0, 16.0, idle_kw=1.0, active_kw=11.0, phases=(0, 1)),
        ServingInstance("r0_m1", 0, 16.0, idle_kw=1.0, active_kw=11.0, phases=(0, 1)),
        ServingInstance("r0_m2", 0, 16.0, idle_kw=1.0, active_kw=11.0, phases=(0, 1)),
        ServingInstance("r1_m0", 1, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
        ServingInstance("r1_m1", 1, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
    )
    return ProblemInstance(
        jobs, regions, instances, PowerModel(beta=0.35, kappa_prefill=0.8, kappa_decode=0.5)
    )


def _eval_candidate(
    problem: ProblemInstance, genotype: Genotype, origin: str = "test"
) -> Candidate:
    sched = decode(problem, genotype)
    ev = evaluate(problem, genotype, sched)
    assert ev.feasible
    return Candidate(genotype, sched, ev, origin)


def test_b_diff_metrics_and_donor_selection():
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 0, 1, 1, 2, 2, 3, 3))
    g1 = Genotype((0, 0, 1, 1, 2, 2, 0, 0), (0, 0, 1, 1, 2, 2, 3, 3))
    g2 = Genotype((3, 3, 4, 4, 3, 3, 4, 4), (0, 0, 1, 1, 2, 2, 3, 3))
    c0 = _eval_candidate(problem, g0)
    c1 = _eval_candidate(problem, g1)
    c2 = _eval_candidate(problem, g2)

    assert hamming_ms_distance(assignment_signature(g0), assignment_signature(g0)) == 0.0
    assert hamming_ms_distance(assignment_signature(g0), assignment_signature(g2)) == 2.0
    assert tie_saturation(((10.0, 9.9, 5.0), (8.0, 4.0)), ratio=0.98) == pytest.approx(1.5)
    assert kv_delay_share(problem, c0) > 0.0
    assert kv_delay_share(problem, c1) == 0.0

    by_obj = {
        c0.evaluation.objectives: c0,
        c1.evaluation.objectives: c1,
        c2.evaluation.objectives: c2,
    }
    front = nondominated(list(by_obj))
    frame = FrozenFrame.of(front)

    sel = BDiffSelector(BDiffConfig(neighborhood_size=4, pool_size=8))
    ctx_a = sel.select(problem, frame, front, by_obj, [c0, c1, c2], Random(42))
    ctx_b = sel.select(problem, frame, front, by_obj, [c0, c1, c2], Random(42))
    assert ctx_a.seed_index == ctx_b.seed_index
    assert ctx_a.donor_diff_jobs == ctx_b.donor_diff_jobs
    assert ctx_a.regime in ("CLIFF", "PEAK_LOCK", "KV_TAIL")

    # I05 cone backoff should raise i05_rate on the targeted weight cone only
    assert sel.i05_rate(0.1) == 0.0
    for _ in range(8):
        sel.record_i05_outcome(0.1, True)
    assert sel.i05_rate(0.1) > 0.99
    assert sel.i05_rate(0.9) == 0.0

    # Shuffled donor mode stays deterministic and returns a valid donor
    sel_shuf = BDiffSelector(BDiffConfig(shuffle_donor=True))
    ctx_s1 = sel_shuf.select(problem, frame, front, by_obj, [c0, c1, c2], Random(9))
    ctx_s2 = sel_shuf.select(problem, frame, front, by_obj, [c0, c1, c2], Random(9))
    assert ctx_s1.donor_candidate == ctx_s2.donor_candidate


def test_npgls_model_modes_serialization_and_lp_calibration():
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 0, 1, 1, 2, 2, 3, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)

    phys = NPGLSModel.default_physical(use_gls=True)
    f_phys = phys.score_root(problem, ctx, progress=0.3)
    assert f_phys.weights.w_peak > 0.0 and f_phys.weights.eta_gls > 0.0
    assert len(f_phys.gamma_jobs) == len(problem.jobs)

    no_gls = NPGLSModel.default_physical(use_gls=False)
    assert no_gls.score_root(problem, ctx).weights.eta_gls == 0.0

    # LP window dual calibration must monotonically boost targeted window alpha
    duals = tuple(tuple(2.0 for _ in row) for row in c0.evaluation.windows)
    f_cal = phys.score_root(problem, ctx, progress=0.3, lp_window_duals=duals)
    for r, row in enumerate(f_phys.alpha_windows):
        for w_idx, base_a in enumerate(row):
            assert f_cal.alpha_windows[r][w_idx] > base_a

    # Learned weights round-trip
    lw = LearnedWeights(
        w1=tuple(tuple(0.05 for _ in range(10)) for _ in range(4)),
        b1=(0.0, 0.0, 0.0, 0.0),
        w2=tuple(tuple(0.1 for _ in range(4)) for _ in range(6)),
        b2=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
        wa=tuple(tuple(0.05 for _ in range(8)) for _ in range(3)),
        wb=tuple(tuple(0.05 for _ in range(10)) for _ in range(3)),
        v_win=(0.5, 0.2, 0.1, 0.3),
        b_win=0.0,
    )
    lw_rt = LearnedWeights.from_dict(lw.to_dict())
    assert lw_rt == lw
    learned_model = NPGLSModel(mode="learned", learned=lw_rt, use_gls=True)
    f_learned = learned_model.score_root(problem, ctx)
    assert f_learned.weights.w_peak > 0.0 and all(0.0 < g < 1.0 for g in f_learned.gamma_jobs)

    with pytest.raises(ValueError):
        NPGLSModel(mode="learned", learned=None)


def test_m2_intra_unbiased_completeness_and_m1_precedence():
    """Verify ZERO peak/busy pre-filtering in M2_INTRA and strict P<D in M1_OS."""
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)
    model = NPGLSModel.default_physical()
    field = model.score_root(problem, ctx)
    cfg = NPGLSConfig(focus_jobs=4, os_shift_radius=2)
    ref = _build_trajectory_ref(problem, c0, frame, ctx, field)
    snap = _build_step_snapshot(problem, c0, ctx, field, GLSPenalties(), ref, cfg)
    focus = select_focus_jobs(snap, cfg.focus_jobs)
    moves = generate_atomic_moves(snap, focus, Random(7))

    # Every generated move must pass strict validate_genotype and preserve Counter(os)
    for mv in moves:
        g_mv = materialize_move(c0.genotype, mv)
        validate_genotype(problem, g_mv)
        assert Counter(g_mv.os) == Counter({u: 2 for u in range(len(problem.jobs))})

    # M2_INTRA must cover EVERY eligible same-region server for both P and D of every focused job
    m2_pairs = {
        (mv.job, mv.ms_changes[0][0], mv.ms_changes[0][2]) for mv in moves if mv.kind == "M2_INTRA"
    }
    for u in focus:
        reg = problem.instances[g0.ms[2 * u]].region
        for op in (2 * u, 2 * u + 1):
            for m_elig in problem.eligible(op, region=reg):
                if m_elig != g0.ms[op]:
                    assert (u, op, m_elig) in m2_pairs

    # Verify M1_OS moves were generated and screening returns finite numbers
    m1_moves = [mv for mv in moves if mv.kind == "M1_OS"]
    assert m1_moves
    for mv in moves:
        est = estimate_move_delta(snap, mv)
        assert est == est  # finite check (not NaN)


def test_tie_peak_plateau_escape_counterexample():
    """Prove pure atomic N-PGLS escapes a 2-window tie-peak plateau where 1-step greedy stalls."""
    problem = _tie_peak_plateau_problem()
    g_root = Genotype((0, 0, 0, 0), (0, 0, 1, 1))
    archive = Archive()
    gateway = EvaluationGateway(problem, archive)
    root = gateway.evaluate(g_root, origin="seed")
    assert root.evaluation.feasible
    assert len(root.evaluation.windows[0]) >= 2
    assert root.evaluation.windows[0][0] == pytest.approx(10.0)
    assert root.evaluation.windows[0][1] == pytest.approx(10.0)

    # Confirm 1-step greedy exact bill CANNOT improve from g_root
    for single_move_ms in ((1, 1, 0, 0), (0, 0, 1, 1)):
        one_step = evaluate(
            problem,
            Genotype(single_move_ms, g_root.os),
            decode(problem, Genotype(single_move_ms, g_root.os)),
        )
        assert one_step.feasible
        assert one_step.bill > root.evaluation.bill

    front = [root.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, root)
    ctx = replace(ctx, weight=(0.1, 0.9))  # Bill-oriented ray
    model = NPGLSModel.default_physical(use_gls=True)
    cfg = NPGLSConfig(steps=4, focus_jobs=2, cross_region_jobs=2, eval_budget=2)

    res = run_npgls_trajectory(problem, root, frame, ctx, model, gateway, Random(11), cfg)
    assert res.final_candidate.evaluation.feasible
    assert res.plateau_steps >= 1
    assert res.plateau_escapes == 1
    assert res.bill_gain > 900.0
    assert res.final_candidate.evaluation.bill < 10.0


def test_heavy_kv_colocation_via_unbiased_m2():
    """Verify unbiased M2_INTRA + H_theta colocates split P/D on heavy-KV jobs."""
    problem = _heavy_kv_region_problem()
    g_root = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 0, 1, 1, 2, 2, 3, 3))
    archive = Archive()
    gateway = EvaluationGateway(problem, archive)
    root = gateway.evaluate(g_root, origin="seed")
    front = [root.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = replace(donor_free_context(problem, frame, front, 0, root), weight=(0.8, 0.2))
    model = NPGLSModel.default_physical(use_gls=True)
    cfg = NPGLSConfig(steps=6, focus_jobs=4, eval_budget=2)

    res = run_npgls_trajectory(problem, root, frame, ctx, model, gateway, Random(13), cfg)
    assert res.final_candidate.evaluation.feasible
    assert res.flow_gain > 100.0
    assert res.accepted_by_kind.get("M2_INTRA", 0) >= 1
    assert len(res.entrants) >= 1


def test_gls_penalty_update_lifts_potential_on_stall():
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 0, 1, 1, 2, 2, 3, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)
    field = NPGLSModel.default_physical(use_gls=True).score_root(problem, ctx)
    cfg = NPGLSConfig()
    ref = _build_trajectory_ref(problem, c0, frame, ctx, field)
    pen = GLSPenalties()
    pot_before = exact_augmented_potential(problem, c0, frame, ctx, field, pen, cfg, ref=ref)
    snap = _build_step_snapshot(problem, c0, ctx, field, pen, ref, cfg)
    bumped = update_gls_penalties(snap)
    assert bumped is not None and pen.updates == 1
    pot_after = exact_augmented_potential(problem, c0, frame, ctx, field, pen, cfg, ref=ref)
    assert pot_after > pot_before


@pytest.mark.skipif(not CONTRACT_28_DIR.exists(), reason="contract_28 directory not present")
def test_contract_28_zero_illegal_atomic_moves():
    """Verify 0 illegal genotypes and 0 infeasible exact decodes across all 28 contract instances."""
    files = sorted(p for p in CONTRACT_28_DIR.glob("*.json") if p.name != "manifest.json")
    assert len(files) == 28
    model = NPGLSModel.default_physical(use_gls=True)
    cfg = NPGLSConfig(steps=2, focus_jobs=4, cross_region_jobs=2, eval_budget=2)

    total_moves = 0
    valid_instances = 0
    rejected_instances = 0
    for idx, path in enumerate(files):
        try:
            problem = load_instance(path)
        except ValueError:
            rejected_instances += 1
            continue
        rng = RNGManager(100 + idx).stream("i")
        genes: list[Genotype] = []
        seen_g: set[Genotype] = set()
        for mode in (0, 1, 2, 7):
            g = generate(problem, mode, rng, 0.1)
            if g not in seen_g:
                seen_g.add(g)
                genes.append(g)
            if len(genes) >= 3:
                break
        archive = Archive()
        gateway = EvaluationGateway(problem, archive)
        try:
            cands = [gateway.evaluate(g, origin="init") for g in genes]
        except ValueError:
            rejected_instances += 1
            continue
        valid_instances += 1
        assert all(c.evaluation.feasible for c in cands)
        by_obj = {c.evaluation.objectives: c for c in cands}
        front = nondominated(list(by_obj))
        frame = FrozenFrame.of(front)
        sel = BDiffSelector()
        ctx = sel.select(problem, frame, front, by_obj, cands, Random(idx))
        field = model.score_root(problem, ctx)
        ref = _build_trajectory_ref(problem, ctx.seed_candidate, frame, ctx, field)
        snap = _build_step_snapshot(
            problem, ctx.seed_candidate, ctx, field, GLSPenalties(), ref, cfg
        )
        focus = select_focus_jobs(snap, cfg.focus_jobs)
        moves = generate_atomic_moves(snap, focus, Random(idx))
        total_moves += len(moves)
        for mv in moves:
            validate_genotype(problem, materialize_move(ctx.seed_candidate.genotype, mv))
        try:
            res = run_npgls_trajectory(
                problem, ctx.seed_candidate, frame, ctx, model, gateway, Random(idx), cfg
            )
        except ValueError as exc:
            # Some contract instances intentionally cap tariff horizon tightly.
            if "Tariff coverage ends before batch" in str(exc):
                continue
            raise
        assert res.final_candidate.evaluation.feasible
        assert all(e.evaluation.feasible for e in res.entrants)
    assert valid_instances >= 20
    assert valid_instances + rejected_instances == 28
    assert total_moves > 0


def test_moead_seam_modes_determinism_and_i05_bucket_isolation():
    """End-to-end check for B00/B10/B01/B11/SHUF/NO-GLS and 3-bucket I05 accounting."""
    problem = _heavy_kv_region_problem()
    cal = {"rho": 0.001, "h": 0.01, "w_cutoff": 1.5}

    class _DetClock:
        def __init__(self) -> None:
            self.t = 0.0

        def __call__(self) -> float:
            self.t += 0.001
            return self.t

    def _run_opt(opt: MoeadOptions, seed: int = 5):
        cfg = Config(
            population=8,
            neighborhood=4,
            generations=6,
            seconds=None,
            exact_evaluation_cap=90,
            seed=seed,
        )
        search = s4_decouple.make_search(s4_decouple.TERMINAL, cfg, cal)
        search.timer = _DetClock()
        with_moead(search, opt)
        res = run_engine(problem, cfg, interleave=search)
        return res, search

    # B00 backward compatibility: no 'npgls' key in moead_summary
    res_b00, s_b00 = _run_opt(MoeadOptions())
    assert "npgls" not in s_b00.moead_summary()
    assert res_b00.archive.members

    # B10 (b_diff + legacy)
    res_b10, s_b10 = _run_opt(MoeadOptions(seed_mode="b_diff", ls_engine="legacy"))
    assert res_b10.archive.members and "npgls" in s_b10.moead_summary()

    # B01 (gap + npgls)
    res_b01, s_b01 = _run_opt(MoeadOptions(seed_mode="gap", ls_engine="npgls", npgls_steps=3))
    assert res_b01.archive.members and s_b01.moead_counts.get("npgls_trajectories", 0) >= 1

    # B11 (b_diff + npgls) full engine run + strict wall-clock-free episode determinism
    opt_b11 = MoeadOptions(
        seed_mode="b_diff", ls_engine="npgls", npgls_steps=3, isolate_i05_bucket=True
    )
    res_1, s_1 = _run_opt(opt_b11, seed=7)
    assert res_1.archive.members and all(m.evaluation.feasible for m in res_1.archive.members)
    assert s_1.moead_counts.get("b_diff_seeds", 0) >= 1
    assert s_1.moead_counts.get("npgls_trajectories", 0) >= 1

    # Strict episode-level determinism under identical initial archive, clock, and RNG seed
    def _det_episode(seed: int) -> tuple[list[tuple[float, float]], list[Genotype]]:
        cfg = Config(population=8, neighborhood=4, seconds=None, exact_evaluation_cap=90, seed=seed)
        srch = s4_decouple.make_search(s4_decouple.TERMINAL, cfg, cal)
        srch.timer = _DetClock()
        with_moead(srch, opt_b11)
        arch = Archive()
        gw = EvaluationGateway(problem, arch)
        st = RNGManager(seed)
        pop = [
            gw.evaluate(generate(problem, m % 8, st.stream("init"), 0.1), origin="init")
            for m in range(8)
        ]
        srch(pop, gw, st, lambda: 0.0)
        srch(pop, gw, st, lambda: 2.0)
        assert srch.moead_counts.get("npgls_trajectories", 0) >= 1
        return (
            [m.evaluation.objectives for m in arch.members],
            [m.genotype for m in arch.members],
        )

    assert _det_episode(19) == _det_episode(19)

    # Controls: NO-GLS, SHUF-AI, SHUF-DONOR
    for ctrl in (
        MoeadOptions(seed_mode="b_diff", ls_engine="npgls", npgls_steps=2, npgls_use_gls=False),
        MoeadOptions(seed_mode="b_diff", ls_engine="npgls", npgls_steps=2, npgls_mode="shuf_ai"),
        MoeadOptions(
            seed_mode="b_diff", ls_engine="npgls", npgls_steps=2, b_diff_shuffle_donor=True
        ),
    ):
        res_c, _ = _run_opt(ctrl, seed=7)
        assert all(m.evaluation.feasible for m in res_c.archive.members)

    # Verify 3-bucket N7 I05 isolation does not leak I05 gain into evo bucket
    cfg_iso = Config(population=8, neighborhood=4, seconds=None, exact_evaluation_cap=20, seed=3)
    search_iso = s4_decouple.make_search(s4_decouple.TERMINAL, cfg_iso, cal)
    with_moead(
        search_iso,
        MoeadOptions(
            seed_mode="b_diff",
            ls_engine="npgls",
            share_mode="equimarginal",
            isolate_i05_bucket=True,
        ),
    )
    assert isinstance(search_iso, MoeadMixin)
    arch = Archive()
    gw = EvaluationGateway(problem, arch)
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 0, 1, 1, 2, 2, 3, 3))
    g1 = Genotype((0, 0, 1, 1, 2, 2, 0, 0), (0, 0, 1, 1, 2, 2, 3, 3))
    c0 = gw.evaluate(g0, origin="initialization")
    c_i05_ref = _eval_candidate(problem, g1, origin="I05:group")
    search_iso.frame = FrozenFrame.of([c0.evaluation.objectives, c_i05_ref.evaluation.objectives])
    search_iso._setup([c0], gw, RNGManager(3))
    gw.evaluate(g1, origin="I05:group")
    assert search_iso._mgain["evo"] == 0.0
    assert search_iso.moead_counts.get("i05_insertions", 0) == 1
    assert search_iso._b_diff_selector is not None
    assert (
        search_iso._b_diff_selector.i05_rate(
            search_iso.frame.weight_for(c_i05_ref.evaluation.objectives)[0]
        )
        > 0.0
    )


def test_lazy_materialization_and_problem_cache_equivalence():
    """Verify ProblemCache and lazy Genotype materialization are bit-identical to eager path."""
    problem = _heavy_kv_region_problem()
    pc = get_problem_cache(problem)
    for o in range(problem.operation_count):
        for m in range(len(problem.instances)):
            assert pc.load_kw(o, m) == pytest.approx(problem.load_kw(o, m), abs=0.0)
    for r, reg in enumerate(problem.regions):
        for t in (0.0, 100.0, 1800.0, 3599.0, 4000.0):
            expected = reg.tariffs[-1].price
            for seg in reg.tariffs:
                if seg.start <= t < seg.end:
                    expected = seg.price
                    break
            assert pc.tariff_at(r, t) == expected

    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)
    field = NPGLSModel.default_physical().score_root(problem, ctx)
    cfg = NPGLSConfig(focus_jobs=4, os_shift_radius=2)
    ref = _build_trajectory_ref(problem, c0, frame, ctx, field)
    snap = _build_step_snapshot(problem, c0, ctx, field, GLSPenalties(), ref, cfg)
    focus = select_focus_jobs(snap, cfg.focus_jobs)

    eager = generate_atomic_moves(snap, focus, Random(21), materialize=True)
    lazy = generate_atomic_moves(snap, focus, Random(21), materialize=False)
    assert len(eager) == len(lazy) > 0
    for mv_e, mv_l in zip(eager, lazy):
        assert mv_l.genotype is None
        assert mv_e.genotype == materialize_move(c0.genotype, mv_l)
        assert estimate_move_delta(snap, mv_e) == estimate_move_delta(snap, mv_l)


def test_b_diff_wide_gap_donor_never_collapses():
    """Smooth cliff kernel + gap-facing bridge must always return a structural donor across gaps."""
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 0, 1, 1, 2, 2, 0, 0), (0, 0, 1, 1, 2, 2, 3, 3))
    g1 = Genotype((3, 3, 4, 4, 3, 3, 4, 4), (0, 0, 1, 1, 2, 2, 3, 3))
    c0 = _eval_candidate(problem, g0)
    c1 = _eval_candidate(problem, g1)
    by_obj = {c0.evaluation.objectives: c0, c1.evaluation.objectives: c1}
    front = nondominated(list(by_obj))
    if len(front) == 2:
        frame = FrozenFrame.of(front)
        sel = BDiffSelector(BDiffConfig(tau0=0.05))
        ctx = sel.select(problem, frame, front, by_obj, [c0, c1], Random(5))
        assert ctx.donor_candidate is not None
        assert len(ctx.donor_diff_jobs) > 0

    # Extreme endpoints on fronts with >= 3 points must be protected from inward donor pull
    by_obj3 = {
        (100.0, 20.0): c0,
        (150.0, 15.0): c1,
        (200.0, 10.0): c0,
    }
    front3 = [(100.0, 20.0), (150.0, 15.0), (200.0, 10.0)]
    frame3 = FrozenFrame.of(front3)
    sel3 = BDiffSelector(BDiffConfig(protect_endpoints=True))
    rng3 = Random(9)
    saw_end = False
    saw_mid = False
    for _ in range(40):
        ctx3 = sel3.select(problem, frame3, front3, by_obj3, [], rng3, end_bonus=2.0)
        if ctx3.seed_index in (0, 2):
            assert ctx3.donor_candidate is None and ctx3.donor_diff_jobs == ()
            saw_end = True
        else:
            assert ctx3.donor_candidate is not None
            saw_mid = True
    assert saw_end and saw_mid
    assert sel3.counts.get("endpoint_donor_protected", 0) > 0


def test_residual_zero_weights_and_numpy_python_exact_equivalence():
    """Verify zero residual weights match phys_only and NumPy forward matches Python to 1e-12."""
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)
    cfg = NPGLSConfig(focus_jobs=4, os_shift_radius=2)

    m_phys = NPGLSModel.default_physical(use_gls=True)
    m_zero = NPGLSModel(mode="learned", learned=LearnedWeights.zeros(hidden=8), use_gls=True)
    f_phys = m_phys.score_root(problem, ctx, progress=0.4)
    f_zero = m_zero.score_root(problem, ctx, progress=0.4)
    assert f_phys.weights == f_zero.weights
    assert f_phys.alpha_windows == f_zero.alpha_windows
    assert f_phys.gamma_jobs == f_zero.gamma_jobs

    ref_p = _build_trajectory_ref(problem, c0, frame, ctx, f_phys)
    snap_p = _build_step_snapshot(problem, c0, ctx, f_phys, GLSPenalties(), ref_p, cfg)
    ref_z = _build_trajectory_ref(problem, c0, frame, ctx, f_zero)
    snap_z = _build_step_snapshot(problem, c0, ctx, f_zero, GLSPenalties(), ref_z, cfg)
    moves = generate_atomic_moves(snap_p, (0, 1, 2, 3), Random(3), materialize=False)
    for mv in moves:
        assert estimate_move_delta(snap_p, mv) == pytest.approx(
            estimate_move_delta(snap_z, mv), abs=1e-12
        )

    # Non-zero random weights: NumPy vectorized forward MUST match Python inference to 1e-12
    rng_np = np.random.default_rng(77)
    theta_dim = 8 * 10 + 8 + 6 * 8 + 6 + 16 * 8 + 16
    theta = rng_np.normal(0.0, 0.25, size=(theta_dim,))
    lw = params_to_learned_weights(theta, hidden=8)
    theta_rt, h_rt = learned_weights_to_params(lw)
    assert h_rt == 8 and np.allclose(theta, theta_rt, atol=1e-12)

    m_lrn = NPGLSModel(mode="learned", learned=lw, use_gls=True)
    f_lrn = m_lrn.score_root(problem, ctx, progress=0.4)
    ref_l = _build_trajectory_ref(problem, c0, frame, ctx, f_lrn)
    snap_l = _build_step_snapshot(problem, c0, ctx, f_lrn, GLSPenalties(), ref_l, cfg)
    z_vec = np.asarray(extract_context_vector(problem, ctx, progress=0.4), dtype=np.float64)
    pw_vec = np.asarray(
        [
            f_phys.weights.w_peak,
            f_phys.weights.w_tou,
            f_phys.weights.w_kv,
            f_phys.weights.w_floor,
            f_phys.weights.w_donor,
            f_phys.weights.eta_gls,
        ],
        dtype=np.float64,
    )
    phis = np.asarray([extract_move_delta_features(snap_p, mv) for mv in moves], dtype=np.float64)
    np_scores = score_moves_numpy(
        theta,
        8,
        np.repeat(z_vec[None, :], len(moves), axis=0),
        np.repeat(pw_vec[None, :], len(moves), axis=0),
        phis,
    )
    py_scores = np.asarray([estimate_move_delta(snap_l, mv) for mv in moves], dtype=np.float64)
    assert np.max(np.abs(np_scores - py_scores)) < 1e-12


def test_traj_bopo_analytical_gradient_and_convergence():
    """Central finite-difference check (< 1e-6) and L-BFGS-B training convergence test."""
    rng = np.random.default_rng(123)
    cfg = TrajBOPOConfig(hidden=6, kappa=10.0, l2_reg=1e-3, max_iter=60, seed=123)
    n_pairs = 18
    batch = PreferenceBatch(
        z_ctx=rng.uniform(0.0, 1.0, size=(n_pairs, 10)),
        phys_w=rng.uniform(0.05, 0.9, size=(n_pairs, 6)),
        phi_pos=rng.normal(-0.05, 0.2, size=(n_pairs, 16)),
        phi_neg=rng.normal(0.05, 0.2, size=(n_pairs, 16)),
        pair_weight=rng.uniform(1.0, 3.0, size=(n_pairs,)),
    )
    theta_dim = 6 * 10 + 6 + 6 * 6 + 6 + 16 * 6 + 16
    theta = rng.normal(0.0, 0.2, size=(theta_dim,))
    _, grad_an = traj_bopo_loss_and_grad(theta, batch, cfg)

    eps = 1e-6
    max_err = 0.0
    for idx in range(theta_dim):
        t_plus = theta.copy()
        t_minus = theta.copy()
        t_plus[idx] += eps
        t_minus[idx] -= eps
        l_plus, _ = traj_bopo_loss_and_grad(t_plus, batch, cfg)
        l_minus, _ = traj_bopo_loss_and_grad(t_minus, batch, cfg)
        fd = (l_plus - l_minus) / (2.0 * eps)
        err = abs(grad_an[idx] - fd)
        if err > max_err:
            max_err = err
    assert max_err < 1e-6

    # Synthetic separable state ranking convergence
    states = []
    for _ in range(25):
        z = rng.uniform(0.0, 1.0, size=(10,)).tolist()
        pw = [0.4, 0.2, 0.3, 0.1, 0.05, 0.08]
        moves = []
        for _ in range(6):
            phi = rng.normal(0.0, 0.3, size=(16,))
            # True value strongly driven by hidden nonlinear feature interaction (pure physical channels)
            val = float(-0.8 * phi[10] - 0.6 * phi[3] + 0.5 * z[0] * phi[11])
            moves.append({"phi": phi.tolist(), "value": val})
        states.append({"z_ctx": z, "phys_w": pw, "moves": moves})

    tr_batch = build_preference_batch(states)
    lw, info = train_traj_bopo(tr_batch, cfg)
    assert info["final_loss"] < info["initial_loss"]
    m_phys = evaluate_offline_ranking(states, None)
    m_lrn = evaluate_offline_ranking(states, lw)
    assert m_lrn["pairwise_acc"] > m_phys["pairwise_acc"]
    assert m_lrn["top2_capture"] >= m_phys["top2_capture"]


def test_physics_proxy_coexecutable_floor_os_priority_and_cmax_idle():
    """Guard against boolean floor zeroing, OS-priority inversion, Cmax idle omission, and 1e25 HV spikes."""
    # 1. Uncovered busy-floor fraction: 1s overlap on 100s op leaves 0.99 uncovered (never 0.0)
    mach_ops_1s = ((10.0, 11.0, 2),)
    pmax_1s = (11.0,)
    assert _uncovered_fraction(mach_ops_1s, pmax_1s, 0.0, 100.0, exclude_op=0) == pytest.approx(
        0.99, abs=1e-9
    )

    # Resource-conflicting op covering [0, 100] cannot co-execute -> uncovered must remain 1.0
    full_conflict = ((0.0, 100.0, 2),)
    pmax_full = (100.0,)
    conflict_prob = ProblemInstance(
        jobs=(
            Job("j0", 0.0, Profile(100.0, 0.8, 4.0), Profile(100.0, 0.8, 4.0), kv_delay=0.0),
            Job("j1", 0.0, Profile(100.0, 0.8, 4.0), Profile(100.0, 0.8, 4.0), kv_delay=0.0),
        ),
        regions=(Region("r0", (Tariff(0.0, 10000.0, 1.0),), demand_rate=1.0),),
        instances=(ServingInstance("r0_m0", 0, 16.0, idle_kw=0.2, active_kw=1.0, phases=(0, 1)),),
        power_model=PowerModel(beta=1.0, kappa_prefill=1.0, kappa_decode=1.0),
    )
    cpc = get_problem_cache(conflict_prob)
    assert _uncovered_fraction(
        full_conflict, pmax_full, 0.0, 100.0, exclude_op=0, pc=cpc, machine=0, check_op=0
    ) == pytest.approx(1.0, abs=1e-9)

    # 2. OS-priority-aware queue insertion: higher OS priority is not delayed, lower OS priority waits
    waits_z = (0.0, 0.0, 0.0, 0.0)
    w_hi, pushed_hi = _queue_insert_stats(
        full_conflict,
        pmax_full,
        est=0.0,
        dur=50.0,
        exclude_op=0,
        pc=cpc,
        machine=0,
        check_op=0,
        waits=waits_z,
        op_pos=(0, 1, 2, 3),  # op 0 has higher OS priority than op 2
    )
    assert w_hi == pytest.approx(0.0, abs=1e-9)
    assert pushed_hi == 1

    w_lo, pushed_lo = _queue_insert_stats(
        full_conflict,
        pmax_full,
        est=0.0,
        dur=50.0,
        exclude_op=0,
        pc=cpc,
        machine=0,
        check_op=0,
        waits=waits_z,
        op_pos=(3, 4, 0, 1),  # op 2 has higher OS priority than op 0
    )
    assert w_lo == pytest.approx(100.0, abs=1e-9)
    assert pushed_lo == 0

    # 3. Cmax idle TOU delta: +3600s on 0.2 kW idle at 1.0 CNY/kWh = +0.20 CNY
    assert _cmax_idle_tou_delta(cpc, 100.0, 3700.0) == pytest.approx(0.2, abs=1e-9)

    # 4. Degenerate FrozenFrame HV spike (> max_hv_guard) is filtered out by build_preference_batch
    bad_state = {
        "z_ctx": [0.5] * 10,
        "phys_w": [0.2] * 6,
        "moves": [
            {"phi": [0.0] * 16, "value": 1e25, "hv_gain": 1e25},
            {"phi": [0.1] * 16, "value": -0.01, "hv_gain": 0.0},
        ],
    }
    filtered = build_preference_batch([bad_state])
    assert len(filtered.pair_weight) == 0


def test_guided_group_proposal_i05_attribution_and_n7_isolation():
    """Verify GuidedVariation.last_used_group routes structural I05 children to B-DIFF & N7 bucket."""
    from geo_llm_scheduler.lsv2.guided_variation import GuidedOptions, GuidedVariation

    problem = _heavy_kv_region_problem()
    cfg = Config(population=8, neighborhood=4, generations=2, seconds=20.0, seed=11)
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    g1 = Genotype((0, 0, 1, 1, 2, 2, 3, 3), (0, 0, 1, 1, 2, 2, 3, 3))
    c0 = _eval_candidate(problem, g0)
    arch = Archive()
    arch.consider(c0)
    gw = EvaluationGateway(problem, arch)
    pop = [c0] * 8
    streams = RNGManager(11)

    cal = {"rho": 0.001, "h": 0.01, "w_cutoff": 1.5}
    search = s4_decouple.make_search(s4_decouple.TERMINAL, cfg, cal)
    with_moead(
        search,
        MoeadOptions(
            terminal_ops=("A7", "A8"),
            seed_mode="b_diff",
            ls_engine="npgls",
            share_mode="equimarginal",
            isolate_i05_bucket=True,
        ),
    )
    assert isinstance(search, MoeadMixin)
    search._setup(pop, gw, streams)
    search.frame = FrozenFrame.of([c0.evaluation.objectives])

    seen_flag: list[bool] = []

    def fake_group_proposal(*_args):
        return g1

    guided = GuidedVariation(
        cfg,
        GuidedOptions(probability=1.0, controller="fixed", record_paths=False),
        gain_probe=search.last_gain,
        group_proposal=fake_group_proposal,
        group_coexist=False,
    )
    search.guided = guided

    orig_sink = gw.candidate_sink

    def spy_sink(cand: Candidate) -> None:
        seen_flag.append(guided.last_used_group)
        if orig_sink is not None:
            orig_sink(cand)

    gw.candidate_sink = spy_sink

    lambdas = tuple((i / 7.0, 1.0 - i / 7.0) for i in range(8))
    child = guided(pop, 0, (0, 1, 2, 3), lambdas, gw, streams)
    assert child is not None
    assert child.origin == "structural"
    assert seen_flag == [True]
    assert guided.last_used_group is False
    assert search._b_diff_selector is not None
    assert sum(search._b_diff_selector._i05_calls) > 0.0
    assert search._mgain["evo"] == 0.0


def test_phase2_lp_dual_extraction_weights_and_smoke_wiring(tmp_path: Path):
    """Test read-only ShadowPulse dual extraction, weight SHA verification, and Phase 2 wiring."""
    import json

    from geo_llm_scheduler.lsv2.shadow_lp import ShadowPulse
    from research.npgls.phase2_e2e import (
        extract_window_duals_from_pulse,
        load_frozen_weights,
        run_phase2_arm,
        verify_front_exact,
    )

    # 1. Read-only dual extraction from ShadowPulse ledger
    pulse = ShadowPulse("early_lp_only", 60.0, Random(7))
    assert extract_window_duals_from_pulse(pulse, n_regions=2) is None
    pulse.ledger.append(
        {
            "roots": [
                {"dual": {"peak_rows": [[0, 1, -2.0, 0.0], [0, 3, -4.0, 0.0], [1, 2, -0.5, 0.0]]}}
            ]
        }
    )
    pulse.ledger.append({"roots": [{"dual": {"peak_rows": [[0, 0, 0.0, 1.0]]}}]})
    duals = extract_window_duals_from_pulse(pulse, n_regions=2)
    assert duals is not None
    assert len(duals) == 2
    assert duals[0] == pytest.approx((0.0, 0.5, 0.0, 1.0), abs=1e-12)
    assert duals[1] == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)

    # 2. Frozen weight loading and SHA mismatch guard
    lw = LearnedWeights.zeros(hidden=8)
    w_file = tmp_path / "weights.json"
    w_file.write_text(json.dumps(lw.to_dict()), encoding="utf-8")
    loaded, digest = load_frozen_weights(w_file)
    assert loaded == lw and len(digest) == 64
    with pytest.raises(ValueError, match="SHA256"):
        load_frozen_weights(w_file, expected_sha256="0" * 64)

    # 3. End-to-end Phase 2 arm wiring with LP dual provider + independent exact check
    dev_f02 = PUBLIC_DEV_DIR / "dev_30" / "F02_50.json"
    if dev_f02.exists():
        problem = load_instance(dev_f02)
    else:
        tariffs = (Tariff(0.0, 1800.0, 0.4), Tariff(1800.0, 86400.0, 1.2))
        problem = ProblemInstance(
            jobs=tuple(
                Job(f"j{u}", 0.0, Profile(30.0 + u, 0.3, 3.0), Profile(50.0 + u, 0.3, 3.0), 40.0)
                for u in range(16)
            ),
            regions=(
                Region("r0", tariffs, demand_rate=20.0),
                Region("r1", tariffs, demand_rate=15.0),
            ),
            instances=(
                ServingInstance("r0_m0", 0, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
                ServingInstance("r0_m1", 0, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
                ServingInstance("r1_m0", 1, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
                ServingInstance("r1_m1", 1, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
            ),
            power_model=PowerModel(beta=0.35, kappa_prefill=0.8, kappa_decode=0.5),
        )
    cal = {"rho": 0.001, "h": 0.01, "w_cutoff": 1.5}
    ledger, raw, p1, lp, tail, front = run_phase2_arm(
        problem,
        "NPGLS_B11_LEARNED_DUAL_LP",
        seed=29101,
        budget=6.0,
        calibration=cal,
        weights=lw,
        weights_sha256=digest,
        lp_dual_gain=0.35,
    )
    assert ledger["commits_after_deadline"] == 0
    assert ledger["weights_sha256"] == digest
    assert len(ledger["slots"]) == 8
    assert len(front) >= 1
    checked, mismatches = verify_front_exact(problem, front)
    assert checked == len(front) and mismatches == 0


def test_phase2_campaign_routing_lpt_and_guards(tmp_path: Path):
    """Verify strict Leave-Family-Out routing, weights manifest guard, forbidden paths, and LPT."""
    import hashlib
    import json

    from research.npgls.phase2_campaign import (
        DEV30_CASES,
        OOD24_CASES,
        assign_lpt_slots,
        resolve_weights_for_unit,
    )

    assert len(DEV30_CASES) == 30
    assert len(OOD24_CASES) == 24

    wdir = tmp_path / "weights"
    wdir.mkdir()
    manifest_files: dict[str, str] = {}
    for idx in range(5):
        lw = LearnedWeights.zeros(hidden=8)
        name = f"fold_{idx}_weights.json"
        raw = json.dumps(lw.to_dict(), sort_keys=True).encode("utf-8")
        (wdir / name).write_bytes(raw)
        manifest_files[name] = hashlib.sha256(raw).hexdigest()
    full_raw = json.dumps(LearnedWeights.zeros(hidden=8).to_dict(), sort_keys=True).encode("utf-8")
    (wdir / "dev30_full_weights.json").write_bytes(full_raw)
    manifest_files["dev30_full_weights.json"] = hashlib.sha256(full_raw).hexdigest()

    # Non-learned arms must never load weights
    for arm in ("GS4_I05_shadow_lp", "NPGLS_B01_GAP_LP", "NPGLS_B11_PHYS_LP"):
        assert resolve_weights_for_unit("dev30_oof", "F01_50", arm, wdir, manifest_files) == (
            None,
            None,
            None,
        )

    # Strict Leave-Family-Out routing on dev30_oof and zero-shot full weights on ood24
    _, wf0, sha0 = resolve_weights_for_unit(
        "dev30_oof", "F01_50", "NPGLS_B11_LEARNED_LP", wdir, manifest_files
    )
    assert wf0 == "fold_0_weights.json" and sha0 == manifest_files["fold_0_weights.json"]
    _, wf4, sha4 = resolve_weights_for_unit(
        "dev30_oof", "F10_200", "NPGLS_B11_LEARNED_DUAL_LP", wdir, manifest_files
    )
    assert wf4 == "fold_4_weights.json" and sha4 == manifest_files["fold_4_weights.json"]
    _, wfull, shaf = resolve_weights_for_unit(
        "ood24", "mx_n200_f02_r01", "NPGLS_B11_SHUF_LP", wdir, manifest_files
    )
    assert wfull == "dev30_full_weights.json" and shaf == manifest_files["dev30_full_weights.json"]

    # Tampered SHA256 and frozen/blind paths must raise
    bad_manifest = dict(manifest_files)
    bad_manifest["fold_0_weights.json"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        resolve_weights_for_unit("dev30_oof", "F02_100", "NPGLS_B11_LEARNED_LP", wdir, bad_manifest)
    frozen_dir = tmp_path / "stress_bench_v2_frozen_test"
    frozen_dir.mkdir()
    with pytest.raises(ValueError, match="forbidden"):
        resolve_weights_for_unit("ood24", "mx_n050_f02_r01", "NPGLS_B11_LEARNED_LP", frozen_dir)

    # Exact 504-run LPT balance check on 38 workers (18,000..18,600 s per core)
    synthetic = [{"budget": b} for b in ([2400.0] * 168 + [1200.0] * 168 + [600.0] * 168)]
    slots, loads = assign_lpt_slots(synthetic, 38)
    assert len(slots) == 504
    assert min(loads) == 18000.0 and max(loads) == 18600.0


def test_phase2b_cross_trajectory_dedup_and_root_cooldown():
    """Cross-trajectory dedup must eliminate duplicate cache hits; exhausted roots must cool down."""
    from collections import OrderedDict

    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    archive = Archive()
    gateway = EvaluationGateway(problem, archive, decode_cache_size=64)
    assert gateway.has_cached(g0) is False
    c0 = gateway.evaluate(g0, origin="seed")
    assert gateway.has_cached(g0) is True

    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)
    model = NPGLSModel.default_physical(use_gls=True)
    cfg = NPGLSConfig(
        steps=2,
        focus_jobs=2,
        eval_budget=2,
        skip_cached_genotypes=True,
        focus_temperature=0.35,
        move_temperature=0.20,
        stratified_eval=True,
        max_consec_plateau_steps=1,
    )
    visited: OrderedDict[Genotype, None] = OrderedDict()
    rng = Random(123)
    total_skipped = 0
    for _ in range(4):
        res = run_npgls_trajectory(
            problem, c0, frame, ctx, model, gateway, rng, cfg, visited=visited
        )
        total_skipped += res.skipped_cached
    assert gateway.counts.get("ssgs_cache_hits", 0) == 0
    assert total_skipped > 0
    assert len(visited) > 0

    # Root cooldown must sharply suppress an exhausted root relative to a fresh peer
    c1 = _eval_candidate(problem, Genotype((3, 3, 4, 4, 3, 3, 4, 4), (0, 0, 1, 1, 2, 2, 3, 3)))
    by_obj = {(100.0, 20.0): c0, (200.0, 10.0): c1}
    front2 = [(100.0, 20.0), (200.0, 10.0)]
    frame2 = FrozenFrame.of(front2)
    sel = BDiffSelector(BDiffConfig(visit_decay=1.0, exhaust_penalty=4.0))
    for _ in range(5):
        sel.record_root_visit((100.0, 20.0), produced_entrants=False, exhausted=True)
    picks = [
        sel.select(problem, frame2, front2, by_obj, [], Random(k)).seed_index for k in range(50)
    ]
    assert picks.count(1) > picks.count(0)


def test_phase2b_online_adapter_stratified_and_plateau_guard():
    """Verify OnlineNPGLSAdapter gradient sign, OS/MS bandit shift, plateau escape, and Phase 2B arm."""
    from geo_llm_scheduler.lsv2.npgls import OnlineNPGLSAdapter
    from research.npgls.phase2_e2e import run_phase2_arm, verify_front_exact

    # 1. Online adapter bandit must adapt toward higher-yielding class (OS vs MS)
    adapter = OnlineNPGLSAdapter()
    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx = donor_free_context(problem, frame, front, 0, c0)
    field = NPGLSModel.default_physical().score_root(problem, ctx)
    cfg = NPGLSConfig(focus_jobs=4, os_shift_radius=2)
    ref = _build_trajectory_ref(problem, c0, frame, ctx, field)
    snap = _build_step_snapshot(problem, c0, ctx, field, GLSPenalties(), ref, cfg)
    moves = generate_atomic_moves(snap, (0, 1), Random(7), materialize=False)
    m1 = next(m for m in moves if m.kind == "M1_OS")
    m2 = next(m for m in moves if m.kind == "M2_INTRA")

    for _ in range(30):
        adapter.observe(snap, m1, reward=1.0, entered_archive=True, hv_delta=0.05)
        adapter.observe(snap, m2, reward=0.0, entered_archive=False, hv_delta=0.0)
    # All multiplicative log-weights remain strictly bounded and preserve positive physical signs
    assert all(abs(v) <= adapter.log_clip + 1e-12 for v in adapter.log_mult)
    adapted_field = adapter.adapt_field(field)
    assert adapted_field.weights.w_peak >= 0.0 and adapted_field.weights.w_kv >= 0.0

    rng_b = Random(17)
    os_tot = 0
    ms_tot = 0
    for _ in range(100):
        n_os, n_ms = adapter.allocate_slots(ctx.weight[0], 2, rng_b)
        assert n_os + n_ms == 2
        os_tot += n_os
        ms_tot += n_ms
    # Bounded anti-starvation: winning class gets >50%, losing class never starves (>=75/200)
    assert os_tot > ms_tot and ms_tot >= 75

    # Verify linear HV/eval rate beats high-frequency micro-entries (count hacking protection)
    ad_hv = OnlineNPGLSAdapter()
    for _ in range(40):
        ad_hv.observe(snap, m1, reward=1.0, entered_archive=True, hv_delta=0.0001)
        ad_hv.observe(snap, m2, reward=1.0, entered_archive=True, hv_delta=0.05)
    assert ad_hv._hv_rate(0, 1) > ad_hv._hv_rate(0, 0) * 100.0

    # 2. Tightened plateau guard (max_consec_plateau_steps=1) must STILL escape 2-window tie-peak
    p_tie = _tie_peak_plateau_problem()
    g_root = Genotype((0, 0, 0, 0), (0, 0, 1, 1))
    arch = Archive()
    gw = EvaluationGateway(p_tie, arch)
    root = gw.evaluate(g_root, origin="seed")
    f_tie = [root.evaluation.objectives]
    fr_tie = FrozenFrame.of(f_tie)
    ctx_tie = replace(donor_free_context(p_tie, fr_tie, f_tie, 0, root), weight=(0.1, 0.9))
    cfg_tie = NPGLSConfig(
        steps=4,
        focus_jobs=2,
        cross_region_jobs=2,
        eval_budget=2,
        stratified_eval=True,
        max_consec_plateau_steps=1,
    )
    res_tie = run_npgls_trajectory(
        p_tie,
        root,
        fr_tie,
        ctx_tie,
        NPGLSModel.default_physical(use_gls=True),
        gw,
        Random(11),
        cfg_tie,
    )
    assert res_tie.plateau_escapes == 1 and res_tie.bill_gain > 900.0

    # 3. End-to-end NPGLS_B11_ONLINE_DUAL_LP wiring + exact verification
    cal = {"rho": 0.001, "h": 0.01, "w_cutoff": 1.5}
    lw = LearnedWeights.zeros(hidden=8)
    tariffs = (Tariff(0.0, 1800.0, 0.4), Tariff(1800.0, 86400.0, 1.2))
    prob_e2e = ProblemInstance(
        jobs=tuple(
            Job(f"j{u}", 0.0, Profile(30.0 + u, 0.3, 3.0), Profile(50.0 + u, 0.3, 3.0), 40.0)
            for u in range(16)
        ),
        regions=(Region("r0", tariffs, demand_rate=20.0), Region("r1", tariffs, demand_rate=15.0)),
        instances=(
            ServingInstance("r0_m0", 0, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
            ServingInstance("r0_m1", 0, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
            ServingInstance("r1_m0", 1, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
            ServingInstance("r1_m1", 1, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
        ),
        power_model=PowerModel(beta=0.35, kappa_prefill=0.8, kappa_decode=0.5),
    )
    ledger, _raw, _p1, _lp, _tail, front_out = run_phase2_arm(
        prob_e2e,
        "NPGLS_B11_ONLINE_DUAL_LP",
        seed=29102,
        budget=4.0,
        calibration=cal,
        weights=lw,
        weights_sha256="0" * 64,
        lp_dual_gain=0.35,
    )
    assert ledger["commits_after_deadline"] == 0
    assert len(ledger["slots"]) == 8
    assert ledger["npgls"]["online_adapter"]["observations"] > 0
    checked, mismatches = verify_front_exact(prob_e2e, front_out)
    assert checked == len(front_out) >= 1 and mismatches == 0


def test_incremental_front_hv_exact_equivalence_and_speed() -> None:
    """IncrementalFrontHV must match FrozenFrame.hv to <1e-12 across adversarial insertions."""
    from time import perf_counter

    from geo_llm_scheduler.lsv2.frontier import IncrementalFrontHV

    frame = FrozenFrame(ideal=(100.0, 10.0), nadir=(200.0, 30.0))
    rng = Random(20261210)

    # Empty front + boundary & adversarial insertions
    pts: list[tuple[float, float]] = []
    tracker = IncrementalFrontHV.from_points(frame, pts)
    assert tracker.area == 0.0

    adversarial = [
        (210.0, 15.0),  # x == REF (1.1) -> zero contribution
        (150.0, 32.0),  # y == REF (1.1) -> zero contribution
        (250.0, 40.0),  # outside REF -> zero contribution
        (150.0, 20.0),  # first interior point
        (150.0, 20.0),  # exact duplicate
        (150.0, 22.0),  # equal x, worse y (dominated)
        (150.0, 18.0),  # equal x, better y (evicts previous)
        (170.0, 18.0),  # equal y, worse x (dominated)
        (130.0, 18.0),  # equal y, better x (evicts previous)
        (190.0, 12.0),  # right tail
        (110.0, 28.0),  # left tail
    ]
    for _ in range(250):
        adversarial.append((rng.uniform(90.0, 220.0), rng.uniform(8.0, 34.0)))
    # Super-dominating point evicting dozens at once
    adversarial.append((95.0, 9.0))

    max_err = 0.0
    for pt in adversarial:
        hv_before = frame.hv(pts)
        d_inc = tracker.insert(pt)
        pts.append(pt)
        hv_after = frame.hv(pts)
        d_ref = hv_after - hv_before
        assert d_inc >= -1e-15
        max_err = max(max_err, abs(d_inc - d_ref), abs(tracker.area - hv_after))
    assert max_err < 1e-12, f"IncrementalFrontHV max error {max_err}"

    # Verify O(log A) speedup on a 2,000-point front
    large_front = [(100.0 + 0.05 * i, 30.0 - 0.01 * i) for i in range(2000)]
    tr_large = IncrementalFrontHV.from_points(frame, large_front)
    assert abs(tr_large.area - frame.hv(large_front)) < 1e-11
    probe_pts = [
        (100.0 + rng.uniform(0.0, 100.0), 10.0 + rng.uniform(0.0, 20.0)) for _ in range(80)
    ]

    t0 = perf_counter()
    for pt in probe_pts:
        tr_large.insert(pt)
    t_inc = perf_counter() - t0

    t1 = perf_counter()
    cur = list(large_front)
    for pt in probe_pts:
        cur.append(pt)
        _ = frame.hv(cur)
    t_full = perf_counter() - t1
    assert t_inc * 10.0 < t_full, (
        f"Expected >=10x speedup, got inc={t_inc:.4f}s vs full={t_full:.4f}s"
    )


def test_online_fast_cone_separation_scale_norm_and_e2e() -> None:
    """Verify cone-conditioned weights, active-only decay, incremental HV, and ONLINE_FAST_LP."""
    from geo_llm_scheduler.lsv2.npgls import OnlineNPGLSAdapter
    from research.npgls.phase2_e2e import run_phase2_arm, verify_front_exact

    problem = _heavy_kv_region_problem()
    g0 = Genotype((0, 1, 0, 1, 0, 1, 0, 1), (0, 1, 2, 3, 0, 1, 2, 3))
    c0 = _eval_candidate(problem, g0)
    front = [c0.evaluation.objectives]
    frame = FrozenFrame.of(front)
    ctx_flow = replace(donor_free_context(problem, frame, front, 0, c0), weight=(0.8, 0.2))
    ctx_bill = replace(donor_free_context(problem, frame, front, 0, c0), weight=(0.2, 0.8))
    field = NPGLSModel.default_physical().score_root(problem, ctx_flow)
    cfg = NPGLSConfig(focus_jobs=4, os_shift_radius=2)

    ref_f = _build_trajectory_ref(problem, c0, frame, ctx_flow, field)
    snap_f = _build_step_snapshot(problem, c0, ctx_flow, field, GLSPenalties(), ref_f, cfg)
    ref_b = _build_trajectory_ref(problem, c0, frame, ctx_bill, field)
    snap_b = _build_step_snapshot(problem, c0, ctx_bill, field, GLSPenalties(), ref_b, cfg)
    moves = generate_atomic_moves(snap_f, (0, 1), Random(7), materialize=False)
    m1 = next(m for m in moves if m.kind == "M1_OS")

    adapter = OnlineNPGLSAdapter(lr=0.08, l2_decay=0.015, log_clip=0.75, pair_balance_prob=0.65)
    # Exact identity at t=0 on both cones
    assert adapter.adapt_field(field, 0.8) == field
    assert adapter.adapt_field(field, 0.2) == field

    # Updates in flow cone must NOT mutate bill cone weights
    for _ in range(15):
        adapter.observe(snap_f, m1, reward=1.0, entered_archive=True, hv_delta=0.05)
    assert all(v == 0.0 for v in adapter.log_mult_cones[1])

    # Active-only decay: pre-set bill cone kv weight; M1_OS (d_kv == 0) must not erase it
    adapter.log_mult_cones[1][2] = 0.40
    for _ in range(25):
        adapter.observe(snap_b, m1, reward=0.0, entered_archive=False, hv_delta=0.0)
    assert adapter.log_mult_cones[1][2] == pytest.approx(0.40, abs=1e-12)

    # Trajectory incremental HV must match full FrozenFrame.hv to <1e-11
    arch = Archive()
    gw = EvaluationGateway(problem, arch)
    root = gw.evaluate(g0, origin="seed")
    hv_before_full = frame.hv([m.evaluation.objectives for m in arch.members])
    res_tr = run_npgls_trajectory(
        problem,
        root,
        frame,
        ctx_flow,
        NPGLSModel.default_physical(),
        gw,
        Random(13),
        NPGLSConfig(steps=4, focus_jobs=4, eval_budget=2, stratified_eval=True),
        online_adapter=adapter,
    )
    hv_after_full = frame.hv([m.evaluation.objectives for m in arch.members])
    assert abs(res_tr.hv_gain - max(0.0, hv_after_full - hv_before_full)) < 1e-11

    # End-to-end NPGLS_B11_ONLINE_FAST_LP: lp_dual_gain == 0.0, zero mismatches, online mults active
    cal = {"rho": 0.001, "h": 0.01, "w_cutoff": 1.5}
    tariffs = (Tariff(0.0, 1800.0, 0.4), Tariff(1800.0, 86400.0, 1.2))
    prob_e2e = ProblemInstance(
        jobs=tuple(
            Job(f"j{u}", 0.0, Profile(30.0 + u, 0.3, 3.0), Profile(50.0 + u, 0.3, 3.0), 40.0)
            for u in range(16)
        ),
        regions=(Region("r0", tariffs, demand_rate=20.0), Region("r1", tariffs, demand_rate=15.0)),
        instances=(
            ServingInstance("r0_m0", 0, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
            ServingInstance("r0_m1", 0, 16.0, idle_kw=1.0, active_kw=10.0, phases=(0, 1)),
            ServingInstance("r1_m0", 1, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
            ServingInstance("r1_m1", 1, 16.0, idle_kw=1.0, active_kw=9.0, phases=(0, 1)),
        ),
        power_model=PowerModel(beta=0.35, kappa_prefill=0.8, kappa_decode=0.5),
    )
    ledger, _raw, _p1, _lp, _tail, front_out = run_phase2_arm(
        prob_e2e,
        "NPGLS_B11_ONLINE_FAST_LP",
        seed=29102,
        budget=4.0,
        calibration=cal,
        weights=None,
        weights_sha256=None,
    )
    assert ledger["commits_after_deadline"] == 0
    assert ledger["lp_dual_updates"] == 0
    assert len(ledger["slots"]) == 8
    oa = ledger["npgls"]["online_adapter"]
    assert oa["observations"] > 0 and "mults_flow" in oa and "mults_bill" in oa
    checked, mismatches = verify_front_exact(prob_e2e, front_out)
    assert checked == len(front_out) >= 1 and mismatches == 0
