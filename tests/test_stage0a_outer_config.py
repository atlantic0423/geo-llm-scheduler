"""Unit tests, strict 3-tier fake-clock equivalence suite and wall-clock smoke for Stage 0A."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_component_search_v4 import CAL, panel

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.engine import run as run_module
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.engine.run import run
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.irace_target import metric_spec
from geo_llm_scheduler.experiments.stage0a_outer_config import (
    LS_S1_OPERATORS,
    STAGE0A_ARMS,
    STAGE0A_DIAG_SEEDS,
    STAGE0A_DIAGNOSTIC_INSTANCES,
    STAGE0A_LABELING_INSTANCES,
    TRACK1_ORDER,
    TRACK1_TEMPLATES,
    TRACK2_TEMPLATES,
    DynamicConfigController,
    OuterRateBandit,
    ScriptedSwitchPolicy,
    Stage0AInstanceSelector,
    StaticTemplatePolicy,
    audit_ls_s1,
    extract_static_instance_features,
    instance_family,
    make_ls_s1_search,
    resume_stage0a_from_checkpoint,
    run_stage0a_arm,
    run_static_ls_s1_reference,
    save_stage0a_checkpoint,
    verify_stage0a_disjointness,
    verify_stage0a_p0_checkpoints,
)
from geo_llm_scheduler.initialization.generators import initial_genotypes
from geo_llm_scheduler.lsv2 import search as search_module
from geo_llm_scheduler.lsv2.search import LSV2Search
from geo_llm_scheduler.moead.core import NormalizationContext, maximum, weights
from geo_llm_scheduler.moead.replacement import replacement_neighborhood
from geo_llm_scheduler.operators.base import ProposalBatch
from geo_llm_scheduler.utils.rng import RNGManager


class EventCostClock:
    """Deterministic event-cost base clock: pure clock reads NEVER advance time."""

    def __init__(self, initial: float = 0.0) -> None:
        self._now = float(initial)
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self._now

    def advance(self, dt: float) -> None:
        """Advance logical base clock exclusively for simulated work or I/O."""
        self._now += dt


def _install_event_cost_gateway(
    monkeypatch: pytest.MonkeyPatch,
    clock: EventCostClock,
    *,
    structural_dt: float = 1.0 / 64.0,
    timing_dt: float = 1.0 / 128.0,
) -> list[EventCostClock]:
    """Install one gateway wrapper whose target clock swaps without stacking."""
    active_clock = [clock]
    orig_eval = EvaluationGateway.evaluate

    def timed_evaluate(
        self: EvaluationGateway,
        genotype: Genotype,
        schedule: Schedule | None = None,
        origin: str = "structural",
        *,
        prefill_context: Any = None,
    ) -> Candidate:
        active_clock[0].advance(structural_dt if schedule is None else timing_dt)
        return orig_eval(self, genotype, schedule, origin, prefill_context=prefill_context)

    monkeypatch.setattr(EvaluationGateway, "evaluate", timed_evaluate)
    return active_clock


def _archive_signature(members: list[Candidate]) -> list[tuple[Any, ...]]:
    return [(c.genotype, c.schedule, c.evaluation) for c in members]


def _pop_signature(members: list[Candidate]) -> list[tuple[Any, ...]]:
    return [(c.genotype, c.schedule, c.evaluation) for c in members]


def _stream_states(streams: RNGManager) -> dict[str, Any]:
    return {name: rng.getstate() for name, rng in sorted(streams._streams.items())}


def _panel_report_metric(shift_scale: float = 1.0) -> dict[str, Any]:
    return metric_spec(
        [(100.0 * shift_scale, 1.0 * shift_scale), (1000.0 * shift_scale, 50.0 * shift_scale)],
        {"kind": "test_frozen_metric", "shift_scale": shift_scale},
    )


# ---------------- Default engine initialization order & contracts ----------------


def test_default_engine_initializer_runs_before_topology_unchanged():
    problem = panel()
    events: list[str] = []

    def init_cb(gateway: EvaluationGateway, streams: RNGManager) -> list[Candidate]:
        events.append("initializer")
        return [
            gateway.evaluate(g, origin="initialization")
            for g in initial_genotypes(
                problem, Config(generations=1), streams.stream("initialization")
            )
        ]

    def topo_cb(
        lams: tuple[tuple[float, float], ...], neighborhood: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
        events.append("topology")
        nb = tuple(
            tuple(sorted(range(len(lams)), key=lambda j: abs(j - i))[:neighborhood])
            for i in range(len(lams))
        )
        all_pool = tuple(tuple(range(len(lams))) for _ in range(len(lams)))
        return nb, all_pool

    res = run(problem, Config(generations=1), initializer=init_cb, topology=topo_cb)
    assert events == ["initializer", "topology"]
    assert res.offspring_count == 100


def test_locked_instances_disjointness_and_templates():
    verify_stage0a_disjointness()
    assert len(STAGE0A_LABELING_INSTANCES) == 18
    assert len(STAGE0A_DIAGNOSTIC_INSTANCES) == 6
    label_fams = {instance_family(x) for x in STAGE0A_LABELING_INSTANCES}
    diag_fams = {instance_family(x) for x in STAGE0A_DIAGNOSTIC_INSTANCES}
    assert label_fams == {"f01", "f02", "f04", "f05", "f06", "f07"}
    assert diag_fams == {"f09", "f10"}
    assert not (label_fams & diag_fams)

    assert set(TRACK1_TEMPLATES) == {"P0", "P1", "P2"}
    assert set(TRACK2_TEMPLATES) == {"F0", "F1", "F2", "F3"}
    assert TRACK1_TEMPLATES["P0"].replacement_cap == 2
    assert TRACK1_TEMPLATES["P1"].replacement_cap == 3
    assert TRACK1_TEMPLATES["P2"].replacement_cap == 3
    for tpl in TRACK1_ORDER:
        spec = TRACK1_TEMPLATES[tpl]
        assert spec.initialization == "quality_diversity_pool"
        assert spec.ls_width == 6 and spec.ls_depth == 1
        assert spec.terminal_target_order == "crowding_first"


def test_ls_s1_pure_uniform_real_counter_and_zero_q():
    cfg = TRACK1_TEMPLATES["P0"].engine_config(7, 60.0)
    search = make_ls_s1_search(TRACK1_TEMPLATES["P0"], cfg, CAL)
    assert isinstance(search, LSV2Search)
    assert tuple(search.config.operators) == LS_S1_OPERATORS
    assert search.config.selector == "uniform"
    assert search.config.budget == 6 and search.config.trajectory_steps == 1
    assert search.terminal_proposal_budget == 3
    assert search.terminal_share == 0.05
    assert search.polish_reflow is False and search.polish_after_episode is False
    audit0 = audit_ls_s1(search, RNGManager(7))
    assert audit0["uniform_select_count"] == audit0["executed_steps"] == 0
    assert audit0["q_select_count"] == 0 and audit0["q_pending_updates"] == 0

    # After simulated mismatch between executed steps and uniform draws, audit must raise
    search.counts["steps"] = 3
    with pytest.raises(AssertionError, match="uniform selection count"):
        audit_ls_s1(search)


def test_outer_rate_bandit_rules_budget_share_exploration_and_tie_break():
    bandit = OuterRateBandit(tau_min=15.0, epsilon=0.15, budget_seconds=600.0)
    assert bandit.select_initial() == "P0"
    assert not bandit.should_switch(0, 14.9, 10)
    assert not bandit.should_switch(0, 15.0, 0)
    assert bandit.should_switch(0, 15.0, 1)

    streams = RNGManager(123)
    assert bandit.choose_next(0, "P0", 0.10, 15.0, streams) == "P1"
    assert bandit.choose_next(1, "P1", 0.30, 15.0, streams) == "P2"
    assert bandit.budget_share_sums["P0"] == pytest.approx(15.0 / 600.0)
    assert bandit.rates()["P1"] == pytest.approx(0.30 / (15.0 / 600.0))

    # Pure exploration epsilon=1.0 consumes outer_bandit identically to standalone stream
    exp_bandit = OuterRateBandit(tau_min=15.0, epsilon=1.0, budget_seconds=600.0)
    s_exp = RNGManager(99)
    s_ref = RNGManager(99)
    assert exp_bandit.choose_next(0, "P0", 0.1, 15.0, s_exp) == "P1"
    assert exp_bandit.choose_next(1, "P1", 0.1, 15.0, s_exp) == "P2"
    # Warm-up windows 0 and 1 must NOT touch outer_bandit; window 2 -> 3 draws once!
    assert "outer_bandit" not in s_exp._streams
    ref_rng = s_ref.stream("outer_bandit")
    _ = ref_rng.random()
    expected_pick = TRACK1_ORDER[ref_rng.randrange(len(TRACK1_ORDER))]
    assert exp_bandit.choose_next(2, "P2", 0.1, 15.0, s_exp) == expected_pick
    assert s_exp.stream("outer_bandit").getstate() == ref_rng.getstate()

    # Deterministic tie-break P0 > P1 > P2 with epsilon=0
    tie_bandit = OuterRateBandit(tau_min=15.0, epsilon=0.0, budget_seconds=600.0)
    s2 = RNGManager(1)
    assert tie_bandit.choose_next(0, "P0", 0.20, 10.0, s2) == "P1"
    assert tie_bandit.choose_next(1, "P1", 0.20, 10.0, s2) == "P2"
    assert tie_bandit.choose_next(2, "P2", 0.20, 10.0, s2) == "P0"


def test_instance_selector_baselines_and_formal_54_validation():
    p_base = panel()  # 6 jobs
    p_high_dem = replace(
        p_base,
        regions=tuple(replace(r, demand_rate=r.demand_rate * 10.0) for r in p_base.regions),
    )
    p_small = replace(p_base, jobs=p_base.jobs[:3])  # 3 jobs
    feats = extract_static_instance_features(p_base)
    assert feats["n_jobs"] == 6.0
    assert feats == extract_static_instance_features(p_base)

    selector = Stage0AInstanceSelector().fit(
        [p_base, p_high_dem, p_small],
        [
            {"P0": 0.90, "P1": 0.95, "P2": 0.85},  # mean on 6-job: P0=0.85, P1=0.885, P2=0.905
            {"P0": 0.80, "P1": 0.82, "P2": 0.96},
            {"P0": 0.92, "P1": 0.91, "P2": 0.89},  # 3-job best = P0
        ],
    )
    assert selector.best_constant_arm == "P2"
    assert selector.best_by_scale[6] == "P2"
    assert selector.best_by_scale[3] == "P0"
    assert selector.select_arm(p_high_dem) in TRACK1_ORDER


# ---------------- Tier 1: Slot-by-slot static parity ----------------


@pytest.mark.parametrize("template_id", TRACK1_ORDER)
def test_tier1_slot_by_slot_static_parity_under_fake_clock(
    monkeypatch: pytest.MonkeyPatch, template_id: str
):
    problem = panel()
    seed = 17
    seconds = 4.0

    clock_ref = EventCostClock(0.0)
    bridge = _install_event_cost_gateway(monkeypatch, clock_ref)
    ref_searches: list[LSV2Search] = []
    ev_ref: dict[str, Any] = {}
    ref_events: list[tuple[Any, ...]] = []

    def obs_ref(event: str, data: dict) -> None:
        if event == "structure":
            ref_events.append(
                (event, data["generation"], data["subproblem"], data["parents"], data["target"])
            )
        elif event == "before_replacement":
            ref_events.append(
                (event, data["generation"], data["subproblem"], tuple(data["neighbors"]))
            )
        elif event == "offspring":
            row = data["row"]
            ref_events.append(
                (
                    event,
                    row["generation"],
                    row["subproblem"],
                    row["objectives"],
                    row["replaced"],
                    row["exact_count"],
                )
            )

    res_ref = run_static_ls_s1_reference(
        problem,
        template_id,
        seed,
        seconds,
        CAL,
        ev_ref,
        clock=clock_ref,
        search_timer=clock_ref,
        guided_timer=clock_ref,
        observer=obs_ref,
        search_sink=ref_searches.append,
    )

    clock_dyn = EventCostClock(0.0)
    bridge[0] = clock_dyn
    dyn_searches: list[LSV2Search] = []
    ev_dyn: dict[str, Any] = {}
    dyn_events: list[tuple[Any, ...]] = []

    def obs_dyn(event: str, data: dict) -> None:
        for _ in range(5):
            clock_dyn()
        if event == "structure":
            dyn_events.append(
                (event, data["generation"], data["subproblem"], data["parents"], data["target"])
            )
        elif event == "before_replacement":
            dyn_events.append(
                (event, data["generation"], data["subproblem"], tuple(data["neighbors"]))
            )
        elif event == "offspring":
            row = data["row"]
            dyn_events.append(
                (
                    event,
                    row["generation"],
                    row["subproblem"],
                    row["objectives"],
                    row["replaced"],
                    row["exact_count"],
                )
            )

    res_dyn = run_stage0a_arm(
        problem,
        "S0-P0-LS1",
        seed,
        seconds,
        CAL,
        ev_dyn,
        policy_override=StaticTemplatePolicy(template_id),
        clock=clock_dyn,
        search_timer=clock_dyn,
        guided_timer=clock_dyn,
        observer=obs_dyn,
        search_sink=dyn_searches.append,
    )

    assert clock_dyn.reads > clock_ref.reads
    assert clock_dyn() == clock_ref()
    assert dyn_events == ref_events and len(dyn_events) > 20
    assert _archive_signature(res_dyn.archive.members) == _archive_signature(
        res_ref.archive.members
    )
    assert _pop_signature(res_dyn.population) == _pop_signature(res_ref.population)
    assert dict(res_dyn.gateway.counts) == dict(res_ref.gateway.counts)
    assert dyn_searches[0].counts == ref_searches[0].counts
    assert dyn_searches[0].moead_counts == ref_searches[0].moead_counts
    assert dyn_searches[0].steps == ref_searches[0].steps
    assert dyn_searches[0].uniform_select_count == dyn_searches[0].counts.get("steps", 0)
    assert ev_dyn["ls_s1_audit"]["q_select_count"] == 0


# ---------------- Tier 2: Dynamic sorter, P0->P1->P0, GS4 failure fallback & terminal handoff ----------------


def test_dynamic_replacement_sorter_handles_random_and_fixed():
    problem = panel()
    cfg = TRACK1_TEMPLATES["P0"].engine_config(9, 10.0)
    search = make_ls_s1_search(TRACK1_TEMPLATES["P0"], cfg, CAL)
    ctrl = DynamicConfigController(StaticTemplatePolicy("P0"), search, cfg)
    gw = EvaluationGateway(problem, Archive())

    s_dyn = RNGManager(11)
    s_ref = RNGManager(11)
    ctrl.bind_streams(s_dyn)
    pop = [
        gw.evaluate(g, origin="initialization")
        for g in initial_genotypes(problem, cfg, RNGManager(12).stream("initialization"))
    ]
    lams = weights(cfg.population)
    ctx = NormalizationContext(gw.ideal, maximum(pop))
    nb = tuple(range(10))

    sorter = ctrl.make_replacement_sorter()
    assert sorter(pop, pop[0], nb, lams, ctx) == nb

    ctrl.active = replace(ctrl.active, replacement_order="random")
    got_random = sorter(pop, pop[0], nb, lams, ctx)
    exp_random = replacement_neighborhood("permuted", 0, pop[0], (nb,), lams, ctx, s_ref)
    assert got_random == exp_random
    assert s_dyn.stream("P2:replacement").getstate() == s_ref.stream("P2:replacement").getstate()


def test_tier2_mid_run_switch_real_reflow_caps_and_real_gs4_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    from geo_llm_scheduler.experiments import stage0a_outer_config as s0_mod
    from geo_llm_scheduler.lsv2.destroy_repair import TargetedDestroyRepair
    from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation

    problem = panel()
    clock = EventCostClock(0.0)
    _install_event_cost_gateway(monkeypatch, clock, structural_dt=1.0 / 32.0, timing_dt=1.0 / 64.0)

    engine_caps_seen: list[int] = []
    reflow_caps_seen: list[int] = []
    controllers: list[DynamicConfigController] = []
    searches: list[LSV2Search] = []
    fallback_weights_seen: list[tuple[float, ...]] = []
    parent_rules_under_fallback: list[str] = []

    orig_replace_neighbors = run_module.replace_neighbors
    orig_ls_replace = search_module.replace_neighbors
    orig_propose = TargetedDestroyRepair.propose
    orig_routing_prob = GuidedVariation.routing_probability
    orig_select_parents = s0_mod.select_parents

    def spy_replace_neighbors(
        population: list[Candidate],
        candidate: Candidate,
        neighborhood: tuple[int, ...],
        lambdas: tuple[tuple[float, float], ...],
        context: Any,
        cap: int,
    ) -> int:
        engine_caps_seen.append(cap)
        return orig_replace_neighbors(population, candidate, neighborhood, lambdas, context, cap)

    def spy_ls_replace_neighbors(
        population: list[Candidate],
        candidate: Candidate,
        neighborhood: tuple[int, ...],
        lambdas: tuple[tuple[float, float], ...],
        context: Any,
        cap: int,
    ) -> int:
        reflow_caps_seen.append(cap)
        return orig_ls_replace(population, candidate, neighborhood, lambdas, context, cap)

    def force_route_p1(self: GuidedVariation, now: float) -> float:
        if controllers and controllers[0].active.template_id == "P1":
            return 1.0
        return orig_routing_prob(self, now)

    def gated_propose(self, prob, incumbent, budget, cfg, rng):
        # Force a real GS4 empty-proposal fallback during P1!
        if budget == 1 and controllers and controllers[0].active.template_id == "P1":
            fallback_weights_seen.append(controllers[0].active.mutation_weights)
            return ProposalBatch()
        return orig_propose(self, prob, incumbent, budget, cfg, rng)

    def spy_select_parents(pop, birth, pool, rule, context, weight, rng):
        if controllers and controllers[0].active.template_id == "P1":
            parent_rules_under_fallback.append(rule)
        return orig_select_parents(pop, birth, pool, rule, context, weight, rng)

    from random import Random

    original_choices = Random.choices
    mutation_weights = []

    def spy_choices(self, population, weights=None, **kw):
        if (
            controllers
            and controllers[0].streams
            and self is controllers[0].streams._streams.get("variation")
            and controllers[0].active.template_id == "P1"
            and weights is not None
        ):
            mutation_weights.append(tuple(weights))
        return original_choices(self, population, weights, **kw)

    monkeypatch.setattr(Random, "choices", spy_choices)
    monkeypatch.setattr(run_module, "replace_neighbors", spy_replace_neighbors)
    monkeypatch.setattr(search_module, "replace_neighbors", spy_ls_replace_neighbors)
    monkeypatch.setattr(GuidedVariation, "routing_probability", force_route_p1)
    monkeypatch.setattr(TargetedDestroyRepair, "propose", gated_propose)
    monkeypatch.setattr(s0_mod, "select_parents", spy_select_parents)

    policy = ScriptedSwitchPolicy(["P0", "P1", "P0"], tau_min=1.0, min_slots=2)
    evidence: dict[str, Any] = {}
    res = run_stage0a_arm(
        problem,
        "S0-Bandit-LS1",
        seed=23,
        seconds=14.0,
        calibration=CAL,
        evidence=evidence,
        policy_override=policy,
        clock=clock,
        search_timer=clock,
        guided_timer=clock,
        search_sink=searches.append,
        controller_sink=controllers.append,
    )

    assert len(res.archive.members) >= 1
    commits = evidence["outer_controller"]["commits"]
    assert [c["template_id"] for c in commits] == ["P0", "P1", "P0"]
    assert [
        x for i, x in enumerate(engine_caps_seen) if i == 0 or x != engine_caps_seen[i - 1]
    ] == [2, 3, 2]
    # Prove LS reflow actually observed BOTH cap=2 and cap=3 across switches!
    assert {2, 3}.issubset(set(reflow_caps_seen))

    # Prove real GS4 fallback happened under P1 with w3 = (0.2, 0.2, 0.6) and tournament2!
    guided = searches[0].guided
    assert guided is not None
    assert guided.summary()["fallback_no_proposal"] >= 1
    assert (0.2, 0.2, 0.6) in fallback_weights_seen
    assert mutation_weights and set(mutation_weights) == {(0.2, 0.2, 0.6)}
    assert "tournament2" in parent_rules_under_fallback
    assert searches[0].terminal_started is not None
    assert searches[0].terminal_started >= 0.95 * 14.0 - 1e-12
    assert evidence["ls_s1_audit"]["q_select_count"] == 0


def test_tier2_terminal_enter_seals_bandit_even_on_zero_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exact boundary test for Blocker 5: crossing 0.95*B inside interleave and exhausting B."""
    problem = panel()
    clock = EventCostClock(0.0)
    bridge = _install_event_cost_gateway(
        monkeypatch, clock, structural_dt=1.0 / 32.0, timing_dt=1.0 / 32.0
    )
    _ = bridge
    searches: list[LSV2Search] = []
    controllers: list[DynamicConfigController] = []

    # Wrap _terminal_sweep to jump straight to B right after first terminal improvement enters archive!
    orig_sweep = LSV2Search._terminal_sweep

    def fast_terminal_exhaust(self, pop, gateway, streams, budget_elapsed):
        orig_sweep(self, pop, gateway, streams, budget_elapsed)
        # Ensure we hit >= seconds cleanly if not already past
        if self.engine_config.seconds is not None and clock() < self.engine_config.seconds:
            clock.advance(self.engine_config.seconds - clock())

    monkeypatch.setattr(LSV2Search, "_terminal_sweep", fast_terminal_exhaust)

    ev: dict[str, Any] = {}
    run_stage0a_arm(
        problem,
        "S0-Bandit-LS1",
        seed=5,
        seconds=8.0,
        calibration=CAL,
        evidence=ev,
        tau_min=1.0,
        clock=clock,
        search_timer=clock,
        guided_timer=clock,
        search_sink=searches.append,
        controller_sink=controllers.append,
    )
    ctrl = controllers[0]
    oc = ev["outer_controller"]
    reasons = [w["reason"] for w in oc["windows"]]
    assert "terminal_handoff" in reasons
    handoff_idx = reasons.index("terminal_handoff")
    # Bandit credits must NOT include any window after terminal_handoff!
    assert sum(ctrl.policy.pulls.values()) == handoff_idx + 1  # type: ignore[attr-defined]
    assert oc["handoff_latency_ms"]["status"] == "measured"


# ---------------- Tier 3: Non-zero I/O 3-way parity, identity, branching, suffix & 30->65 ----------------


def test_tier3_nonzero_io_three_way_parity_identity_branching_and_suffix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    problem = panel()
    seed = 31
    seconds = 12.0

    # 1. Uninterrupted P0 without checkpoints (init=1.5625s, pct30~3.6s mid-search, pct65~7.8s)
    clock_no_ckpt = EventCostClock(0.0)
    bridge = _install_event_cost_gateway(
        monkeypatch, clock_no_ckpt, structural_dt=1.0 / 128.0, timing_dt=1.0 / 256.0
    )
    ev_no_ckpt: dict[str, Any] = {}
    searches_no_ckpt: list[LSV2Search] = []
    ctrls_no_ckpt: list[DynamicConfigController] = []
    res_no_ckpt = run_stage0a_arm(
        problem,
        "S0-P0-LS1",
        seed,
        seconds,
        CAL,
        ev_no_ckpt,
        instance_id="panel6",
        clock=clock_no_ckpt,
        search_timer=clock_no_ckpt,
        guided_timer=clock_no_ckpt,
        search_sink=searches_no_ckpt.append,
        controller_sink=ctrls_no_ckpt.append,
    )
    assert ctrls_no_ckpt[0].streams is not None
    expected_rng = _stream_states(ctrls_no_ckpt[0].streams)

    # 2. Checkpointing P0 with SIMULATED +2.0s DISK I/O PER CHECKPOINT WRITE!
    clock_with_io = EventCostClock(0.0)
    bridge[0] = clock_with_io
    orig_save = save_stage0a_checkpoint

    def slow_save(path: Path, state: dict[str, Any], ctrl: DynamicConfigController, frac: float):
        active = bridge[0]
        active.advance(2.0)  # +2.0s simulated blocking pickle I/O!
        return orig_save(path, state, ctrl, frac)

    monkeypatch.setattr(
        "geo_llm_scheduler.experiments.stage0a_outer_config.save_stage0a_checkpoint", slow_save
    )

    ev_with_io: dict[str, Any] = {}
    searches_with_io: list[LSV2Search] = []
    ctrls_with_io: list[DynamicConfigController] = []
    res_with_io = run_stage0a_arm(
        problem,
        "S0-P0-LS1",
        seed,
        seconds,
        CAL,
        ev_with_io,
        instance_id="panel6",
        checkpoint_dir=tmp_path,
        checkpoint_fractions=(0.30, 0.65),
        checkpoint_tag="s0p0",
        clock=clock_with_io,
        search_timer=clock_with_io,
        guided_timer=clock_with_io,
        search_sink=searches_with_io.append,
        controller_sink=ctrls_with_io.append,
    )
    # Must exclude +4.0s I/O cleanly from solver budget so Path 1 == Path 2 bit-for-bit!
    assert ev_with_io["timing"]["checkpoint_io_clock_seconds"] == pytest.approx(4.0)
    assert ev_with_io["timing"]["solver_seconds"] == pytest.approx(
        ev_no_ckpt["timing"]["solver_seconds"]
    )
    assert _archive_signature(res_with_io.archive.members) == _archive_signature(
        res_no_ckpt.archive.members
    )
    assert _pop_signature(res_with_io.population) == _pop_signature(res_no_ckpt.population)
    assert dict(res_with_io.gateway.counts) == dict(res_no_ckpt.gateway.counts)
    assert searches_with_io[0].steps == searches_no_ckpt[0].steps
    assert _stream_states(ctrls_with_io[0].streams) == expected_rng  # type: ignore[arg-type]

    # Restore default fast save for resume tests
    monkeypatch.setattr(
        "geo_llm_scheduler.experiments.stage0a_outer_config.save_stage0a_checkpoint", orig_save
    )

    # 3. Verify unique filenames & resume from BOTH 30% and 65% (+128s shifted clock) == Path 1!
    ckpt30 = Path(ev_with_io["outer_controller"]["checkpoints"]["0.3"])
    ckpt65 = Path(ev_with_io["outer_controller"]["checkpoints"]["0.65"])
    assert ckpt30.name == f"s0p0_panel6_seed{seed}_pct30.pkl"
    assert ckpt65.name == f"s0p0_panel6_seed{seed}_pct65.pkl"

    for ckpt in (ckpt30, ckpt65):
        from geo_llm_scheduler.experiments.stage0a_outer_config import load_stage0a_checkpoint

        saved_payload = load_stage0a_checkpoint(ckpt)
        saved_exact = int(saved_payload["gateway"]["counts"]["exact"])
        saved_decoded_keys = [k for k, _ in saved_payload["gateway"]["decoded_items"]]

        clk_res = EventCostClock(128.0)
        bridge[0] = clk_res
        ev_res: dict[str, Any] = {}
        srch_res: list[LSV2Search] = []
        ctrl_res: list[DynamicConfigController] = []
        sink_calls = [0]

        def count_sink_obs(event: str, data: dict) -> None:
            if event == "candidate":
                sink_calls[0] += 1

        import geo_llm_scheduler.experiments.stage0a_outer_config as outer_module

        restored_cache = []
        engine_run = run

        def inspect_resume(*args, **kwargs):
            restored_cache.extend(kwargs["resume_state"]["gateway"]._decoded.items())
            return engine_run(*args, **kwargs)

        monkeypatch.setattr(outer_module, "run", inspect_resume)
        res_res = resume_stage0a_from_checkpoint(
            problem,
            ckpt,
            CAL,
            ev_res,
            instance_id="panel6",
            clock=clk_res,
            search_timer=clk_res,
            guided_timer=clk_res,
            observer=count_sink_obs,
            search_sink=srch_res.append,
            controller_sink=ctrl_res.append,
        )
        assert _archive_signature(res_res.archive.members) == _archive_signature(
            res_no_ckpt.archive.members
        )
        assert dict(res_res.gateway.counts) == dict(res_no_ckpt.gateway.counts)
        assert srch_res[0].steps == searches_no_ckpt[0].steps
        assert srch_res[0]._hv_frame == searches_no_ckpt[0]._hv_frame
        if srch_res[0]._hv_frame is not None:
            assert srch_res[0]._hv_frame is srch_res[0].frame
        assert restored_cache == saved_payload["gateway"]["decoded_items"]
        assert saved_decoded_keys == [k for k, _ in restored_cache]
        monkeypatch.setattr(outer_module, "run", engine_run)
        assert ctrl_res[0].study_policy is not None
        assert ctrl_res[0].study_policy.controller is not None
        assert ctrl_res[0].study_policy.controller.q is res_res.controller.q
        assert _stream_states(ctrl_res[0].streams) == expected_rng  # type: ignore[arg-type]
        assert sink_calls[0] == res_res.gateway.counts["exact"] - saved_exact

    # 4. Resuming from 30% with save_future_checkpoints=True generates 65% file!
    future_dir = tmp_path / "future65"
    clk_fut = EventCostClock(0.0)
    bridge[0] = clk_fut
    ev_fut: dict[str, Any] = {}
    resume_stage0a_from_checkpoint(
        problem,
        ckpt30,
        CAL,
        ev_fut,
        instance_id="panel6",
        clock=clk_fut,
        search_timer=clk_fut,
        guided_timer=clk_fut,
        save_future_checkpoints=True,
        checkpoint_dir_override=future_dir,
    )
    assert "0.65" in ev_fut["outer_controller"]["checkpoints"]
    assert Path(ev_fut["outer_controller"]["checkpoints"]["0.65"]).exists()

    # 5. Checkpoint identity rejection on wrong same-size instance or wrong calibration!
    wrong_problem = replace(
        problem,
        regions=(replace(problem.regions[0], demand_rate=999.0), *problem.regions[1:]),
    )
    with pytest.raises(ValueError, match="problem instance SHA256"):
        resume_stage0a_from_checkpoint(wrong_problem, ckpt30, CAL, {})
    with pytest.raises(ValueError, match="calibration SHA256"):
        resume_stage0a_from_checkpoint(problem, ckpt30, {**CAL, "rho": 0.999}, {})
    with pytest.raises(ValueError, match="expected instance_id"):
        resume_stage0a_from_checkpoint(problem, ckpt30, CAL, {}, instance_id="wrong_id")

    # 6. Clean 0B branching seals old window & independent suffix replicates diverge vs match!
    rep_archives = []
    for suffix_seed in (9001, 9001, 9002):
        clk_br = EventCostClock(0.0)
        bridge[0] = clk_br
        ev_br: dict[str, Any] = {}
        ctrl_br: list[DynamicConfigController] = []
        res_br = resume_stage0a_from_checkpoint(
            problem,
            ckpt30,
            CAL,
            ev_br,
            policy_override=StaticTemplatePolicy("P1"),
            suffix_replicate_seed=suffix_seed,
            clock=clk_br,
            search_timer=clk_br,
            guided_timer=clk_br,
            controller_sink=ctrl_br.append,
        )
        reasons = [w["reason"] for w in ev_br["outer_controller"]["windows"]]
        assert "branch_seal" in reasons
        last_commit = ev_br["outer_controller"]["commits"][-1]
        assert last_commit["template_id"] == "P1" and last_commit["reason"] == "branch_start"
        rep_archives.append(_archive_signature(res_br.archive.members))
    assert rep_archives[0] == rep_archives[1]
    assert rep_archives[0] != rep_archives[2]


def test_verify_stage0a_p0_checkpoints_matrix(tmp_path: Path):
    for inst_id in STAGE0A_DIAGNOSTIC_INSTANCES:
        for seed in STAGE0A_DIAG_SEEDS:
            for pct in (30, 65):
                (tmp_path / f"s0_p0_ls1_{inst_id}_seed{seed}_pct{pct}.pkl").write_bytes(b"ok")
    with pytest.raises(FileNotFoundError):
        verify_stage0a_p0_checkpoints(tmp_path)


# ---------------- Real wall-clock short smoke across all 5 arms ----------------


def test_real_wall_clock_five_arms_smoke_and_latency(tmp_path: Path):
    problem: ProblemInstance = panel()
    report_metric = _panel_report_metric(1.0)
    selector = Stage0AInstanceSelector().fit(
        [
            problem,
            replace(
                problem,
                regions=tuple(replace(r, demand_rate=r.demand_rate * 2.0) for r in problem.regions),
            ),
            replace(problem, jobs=problem.jobs[:3]),
        ],
        [
            {"P0": 0.90, "P1": 0.92, "P2": 0.89},
            {"P0": 0.85, "P1": 0.86, "P2": 0.91},
            {"P0": 0.88, "P1": 0.84, "P2": 0.83},
        ],
    )
    for arm in STAGE0A_ARMS:
        ev: dict[str, Any] = {}
        res = run_stage0a_arm(
            problem,
            arm,
            seed=32001,
            seconds=1.0,
            calibration=CAL,
            evidence=ev,
            instance_id="smoke_panel",
            selector=selector if arm == "S0-AS-LS1" else None,
            report_metric=report_metric,
            tau_min=0.15,
            checkpoint_dir=tmp_path if arm == "S0-P0-LS1" else None,
            checkpoint_fractions=(0.30, 0.65) if arm == "S0-P0-LS1" else (),
        )
        assert res.archive.members
        assert ev["external_report"]["external_hv"] >= 0.0
        for cand in res.archive.members:
            ex = evaluate(problem, cand.genotype, cand.schedule)
            assert ex.feasible and ex.objectives == cand.evaluation.objectives
        if "outer_controller" in ev:
            assert ev["ls_s1_audit"]["q_select_count"] == 0
            assert ev["ls_s1_audit"]["q_pending_updates"] == 0
            if arm == "S0-P0-LS1":
                assert len(ev["outer_controller"]["checkpoints"]) == 2
            if arm == "S0-Bandit-LS1":
                dec = ev["outer_controller"]["decision_latency_ms"]
                assert dec["status"] == "measured" and dec["count"] >= 2
                assert math.isfinite(dec["p95"]) and dec["p95"] < 1.0


def test_counterfactual_report_frame_isolation_and_latency_buckets(monkeypatch):
    p = panel()
    clock = EventCostClock()
    bridge = _install_event_cost_gateway(monkeypatch, clock)
    observations = []
    for scale in (1.0, 100.0):
        bridge[0] = EventCostClock()
        ev = {}
        result = run_stage0a_arm(
            p,
            "S0-Bandit-LS1",
            19,
            12,
            CAL,
            ev,
            clock=bridge[0],
            tau_min=0.75,
            report_metric=_panel_report_metric(scale),
        )
        oc = ev["outer_controller"]
        assert oc["decision_latency_ms"]["count"] == len(oc["decision_samples_ms"]) >= 3
        assert oc["poll_latency_ms"]["count"] > 0 and oc["handoff_latency_ms"]["count"] == 1
        observations.append(
            (
                oc["online_frame"],
                oc["windows"],
                oc["commits"],
                _archive_signature(result.archive.members),
                ev["final_rng_sha256"],
                ev["external_report"]["external_score"],
            )
        )
    assert observations[0][:-1] == observations[1][:-1]
    assert observations[0][-1] != observations[1][-1]
    ev = {}
    bridge[0] = EventCostClock()
    run_stage0a_arm(p, "S0-P0-LS1", 19, 12, CAL, ev, clock=bridge[0])
    stats = ev["outer_controller"]["decision_latency_ms"]
    assert stats["status"] == "uncovered" and stats["count"] == 0 and stats["p95"] is None


def test_as_inference_elapsed_includes_exact_delay_and_all_three_clocks(monkeypatch):
    p = panel()
    clk = EventCostClock()
    _install_event_cost_gateway(monkeypatch, clk)
    selector = Stage0AInstanceSelector()

    def delayed(problem):
        clk.advance(0.75)
        return "P0"

    monkeypatch.setattr(selector, "select_arm", delayed)
    starts = []

    def observe(event, data):
        if event == "initialization":
            starts.append((data["elapsed"], clk()))

    ev = {}
    result = run_stage0a_arm(
        p, "S0-AS-LS1", 19, 12, CAL, ev, selector=selector, clock=clk, observer=observe
    )
    assert starts[0][0] == starts[0][1] and result.elapsed == clk()
    assert ev["as_selection"]["inference_clock_seconds"] == 0.75


def _native_engine_fingerprint(native_run, module, monkeypatch):
    """Digest native event order, search effort, ordered solutions and each final stream."""
    from geo_llm_scheduler.experiments.runner import digest, solution

    clock = EventCostClock()
    monkeypatch.setattr(module, "perf_counter", clock)
    events = []
    streams = []

    def observe(event, data):
        events.append((event, data.get("subproblem"), data["elapsed"]))
        if event == "initialization":
            streams.append(data["streams"])
        clock.advance(1 / 128)

    result = native_run(
        panel(), Config(generations=2, population=12, neighborhood=6, seed=29), observer=observe
    )
    return digest(
        [
            events,
            result.offspring_count,
            result.elapsed,
            result.gateway.counts,
            streams[0].snapshot(),
            [solution(c) for c in result.population],
            [solution(c) for c in result.archive.members],
        ]
    )


def test_omitted_engine_seams_match_2f3a1cb_event_golden(monkeypatch):
    assert (
        _native_engine_fingerprint(run, run_module, monkeypatch)
        == "588b2f26d93f24ad53025662ca02c09cab727b366435ae21963ecb7886bb457d"
    )
