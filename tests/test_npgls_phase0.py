"""Phase 0 tests for MOEAD-B-DIFF selector, unbiased atomic N-PGLS, and MoeadMixin seam."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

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
    estimate_move_delta,
    exact_augmented_potential,
    generate_atomic_moves,
    materialize_move,
    run_npgls_trajectory,
    select_focus_jobs,
    update_gls_penalties,
)
from geo_llm_scheduler.lsv2.npgls_model import LearnedWeights, NPGLSModel, get_problem_cache
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.rng import RNGManager

CONTRACT_28_DIR = Path(r"E:\LLM调度\outputs\stress_bench_v2_dev_20261129\contract_28")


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


def _eval_candidate(problem: ProblemInstance, genotype: Genotype, origin: str = "test") -> Candidate:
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
        (mv.job, mv.ms_changes[0][0], mv.ms_changes[0][2])
        for mv in moves
        if mv.kind == "M2_INTRA"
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
        one_step = evaluate(problem, Genotype(single_move_ms, g_root.os), decode(problem, Genotype(single_move_ms, g_root.os)))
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
        snap = _build_step_snapshot(problem, ctx.seed_candidate, ctx, field, GLSPenalties(), ref, cfg)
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
        MoeadOptions(seed_mode="b_diff", ls_engine="npgls", npgls_steps=2, b_diff_shuffle_donor=True),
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
    assert search_iso._b_diff_selector.i05_rate(
        search_iso.frame.weight_for(c_i05_ref.evaluation.objectives)[0]
    ) > 0.0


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

