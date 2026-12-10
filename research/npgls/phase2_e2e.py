"""Equal-wall-clock Phase 2 orchestrator pairing GS4_I05_shadow_lp with MOEAD-B-DIFF x N-PGLS.

All six arms share the exact adopted ``95% raw + 5% (P1 + 8-slot 1B LP)`` wall-clock
protocol, ``PhaseGuard`` commit deadlines, ``ActiveClock``, ``ProposalRouter`` (I05 with
``gshare`` guardrails), and ``ShadowPulse("early_lp_only")`` pulse cadence from
:mod:`geo_llm_scheduler.experiments.gs4_i05_shadow_lp`.

The baseline arm ``GS4_I05_shadow_lp`` delegates directly to ``run_combined_with_front``
so the adopted official default remains bit-for-bit untouched.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.engine.evaluation import CommitDeadlineReached, EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.gs4_i05_shadow_lp import (
    CAPS,
    DEFAULT_V2_ARM,
    DEFAULT_V3_ARM,
    GENERATION_LIMITS,
    GS4_BASE_ARM,
    NPGLS_DEFAULT_MOEAD_OPTIONS,
    ActiveClock,
    PhaseGuard,
    ProposalRouter,
    extract_new_members,
    make_npgls_search,
    merge_archive,
    run_combined_with_front,
    tail_budgets,
)
from geo_llm_scheduler.experiments.rl23 import run_policy
from geo_llm_scheduler.experiments.s4_moead import arm_config, guided_options
from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation
from geo_llm_scheduler.lsv2.moead_search import MoeadMixin
from geo_llm_scheduler.lsv2.npgls_model import LearnedWeights
from geo_llm_scheduler.lsv2.shadow_lp import ShadowPulse, oneb
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.rng import RNGManager

DEFAULT_LP_DUAL_GAIN = 0.35

PHASE2_ARMS: tuple[str, ...] = (
    DEFAULT_V2_ARM,
    "NPGLS_B01_GAP_LP",
    "NPGLS_B11_PHYS_LP",
    "NPGLS_B11_LEARNED_LP",
    "NPGLS_B11_LEARNED_DUAL_LP",
    "NPGLS_B11_SHUF_LP",
    "NPGLS_B11_NOVEL_PHYS_LP",
    "NPGLS_B11_NOVEL_DUAL_LP",
    "NPGLS_B11_ONLINE_PHYS_LP",
    "NPGLS_B11_ONLINE_DUAL_LP",
    "NPGLS_B11_ONLINE_FAST_LP",
)

PHASE2B_ARMS: tuple[str, ...] = (
    DEFAULT_V2_ARM,
    "NPGLS_B11_SHUF_LP",
    "NPGLS_B11_NOVEL_PHYS_LP",
    "NPGLS_B11_NOVEL_DUAL_LP",
    "NPGLS_B11_ONLINE_PHYS_LP",
)

PHASE2C_ARMS: tuple[str, ...] = (
    DEFAULT_V2_ARM,
    "NPGLS_B11_NOVEL_PHYS_LP",
    "NPGLS_B11_ONLINE_FAST_LP",
)


def _seed_archive(values: list[Candidate]) -> Archive:
    archive = Archive()
    archive.members = list(values)
    return archive


def load_frozen_weights(
    path: Path, *, expected_sha256: str | None = None
) -> tuple[LearnedWeights, str]:
    """Load frozen Phase 1 ``LearnedWeights`` JSON and verify its SHA256 digest."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Weight SHA256 mismatch: expected {expected_sha256}, got {digest}")
    payload = json.loads(raw.decode("utf-8"))
    return LearnedWeights.from_dict(payload), digest


def extract_window_duals_from_pulse(
    pulse: ShadowPulse, n_regions: int
) -> tuple[tuple[float, ...], ...] | None:
    """Read-only extraction of normalized regional window duals from ``ShadowPulse`` ledger.

    Inspects the most recent pulse record containing non-trivial ``peak_rows`` shadow
    prices (falling back to earlier pulses if the newest pulse produced no binding
    peak duals), aggregates ``max |marginal|`` per ``(region, window)``, and normalizes
    each region's non-zero peak duals into ``[0.0, 1.0]`` for dimensionless calibration
    of ``NPGLSModel.score_root(..., lp_window_duals=...)``.
    """
    if n_regions <= 0 or not pulse.ledger:
        return None
    for record in reversed(pulse.ledger):
        roots = record.get("roots")
        if not roots:
            continue
        by_reg: list[dict[int, float]] = [{} for _ in range(n_regions)]
        found = False
        for root_ev in roots:
            dual = root_ev.get("dual")
            if not dual:
                continue
            for entry in dual.get("peak_rows", ()):
                if len(entry) < 3:
                    continue
                r_idx = int(entry[0])
                w_idx = int(entry[1])
                mag = abs(float(entry[2]))
                if 0 <= r_idx < n_regions and w_idx >= 0 and mag > 1e-9:
                    found = True
                    prev = by_reg[r_idx].get(w_idx, 0.0)
                    if mag > prev:
                        by_reg[r_idx][w_idx] = mag
        if not found:
            continue
        rows: list[tuple[float, ...]] = []
        for reg_map in by_reg:
            if not reg_map:
                rows.append(())
                continue
            max_w = max(reg_map)
            max_v = max(reg_map.values())
            inv_v = 1.0 / max_v if max_v > 1e-12 else 0.0
            row = [0.0] * (max_w + 1)
            for w_idx, val in reg_map.items():
                row[w_idx] = val * inv_v
            rows.append(tuple(row))
        return tuple(rows)
    return None


def verify_front_exact(problem: ProblemInstance, members: Sequence[Candidate]) -> tuple[int, int]:
    """Independently verify every witness via exact evaluator (plus SSGS for zero-delay witnesses).

    Timing-refined witnesses from P1 right-shift or 1B LP carry explicit non-zero
    ``intentional_wait`` in ``cand.schedule``; they are verified directly against
    ``evaluate(problem, cand.genotype, cand.schedule)`` (which checks all precedence,
    compute, VRAM, KV, and tariff/demand equations). Pure zero-delay witnesses are
    additionally re-decoded via ``ssgs.decode`` to verify exact SSGS consistency.
    """
    checked = 0
    mismatches = 0
    for cand in members:
        checked += 1
        ev = evaluate(problem, cand.genotype, cand.schedule)
        if not ev.feasible:
            mismatches += 1
            continue
        if abs(ev.flow - cand.evaluation.flow) > 1e-6 or abs(ev.bill - cand.evaluation.bill) > 1e-6:
            mismatches += 1
            continue
        if len(cand.schedule.intentional_wait) == 2 * len(problem.jobs) and not any(
            w > 1e-12 for w in cand.schedule.intentional_wait
        ):
            sched = decode(problem, cand.genotype)
            ev_ssgs = evaluate(problem, cand.genotype, sched)
            if (
                not ev_ssgs.feasible
                or abs(ev_ssgs.flow - cand.evaluation.flow) > 1e-6
                or abs(ev_ssgs.bill - cand.evaluation.bill) > 1e-6
            ):
                mismatches += 1
    return checked, mismatches


def _arm_moead_overrides(
    arm: str,
    *,
    weights: LearnedWeights | None,
    lp_dual_gain: float,
    npgls_steps: int,
    npgls_focus_jobs: int,
    npgls_eval_budget: int,
) -> dict[str, Any]:
    if arm == "NPGLS_B01_GAP_LP":
        return dict(
            seed_mode="gap",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="phys_only",
            npgls_weights=None,
            npgls_lp_dual_gain=0.0,
            isolate_i05_bucket=False,
        )
    if arm == "NPGLS_B11_PHYS_LP":
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="phys_only",
            npgls_weights=None,
            npgls_lp_dual_gain=0.0,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_LEARNED_LP":
        if weights is None:
            raise ValueError(f"{arm} requires frozen Phase 1 LearnedWeights")
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="learned",
            npgls_weights=weights,
            npgls_lp_dual_gain=0.0,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_LEARNED_DUAL_LP":
        if weights is None:
            raise ValueError(f"{arm} requires frozen Phase 1 LearnedWeights")
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="learned",
            npgls_weights=weights,
            npgls_lp_dual_gain=lp_dual_gain,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_SHUF_LP":
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="shuf_ai",
            npgls_weights=weights,
            npgls_lp_dual_gain=0.0,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_NOVEL_PHYS_LP":
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="phys_only",
            npgls_weights=None,
            npgls_lp_dual_gain=0.0,
            npgls_skip_cached=True,
            npgls_focus_temperature=0.35,
            npgls_move_temperature=0.20,
            npgls_stratified_eval=True,
            npgls_max_consec_plateau=1,
            npgls_online_adapt=False,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_NOVEL_DUAL_LP":
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="phys_only",
            npgls_weights=None,
            npgls_lp_dual_gain=0.25,
            npgls_skip_cached=True,
            npgls_focus_temperature=0.35,
            npgls_move_temperature=0.20,
            npgls_stratified_eval=True,
            npgls_max_consec_plateau=1,
            npgls_online_adapt=False,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_ONLINE_PHYS_LP":
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="phys_only",
            npgls_weights=None,
            npgls_lp_dual_gain=0.25,
            npgls_skip_cached=True,
            npgls_focus_temperature=0.35,
            npgls_move_temperature=0.20,
            npgls_stratified_eval=True,
            npgls_max_consec_plateau=1,
            npgls_online_adapt=True,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_ONLINE_FAST_LP":
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="phys_only",
            npgls_weights=None,
            npgls_lp_dual_gain=0.0,
            npgls_skip_cached=True,
            npgls_focus_temperature=0.35,
            npgls_move_temperature=0.20,
            npgls_stratified_eval=True,
            npgls_max_consec_plateau=1,
            npgls_online_adapt=True,
            npgls_online_lr=0.04,
            npgls_online_l2_decay=0.05,
            npgls_online_log_clip=0.35,
            npgls_online_pair_balance=1.0,
            isolate_i05_bucket=True,
        )
    if arm == "NPGLS_B11_ONLINE_DUAL_LP":
        if weights is None:
            raise ValueError(f"{arm} requires frozen Phase 1 LearnedWeights prior")
        return dict(
            seed_mode="b_diff",
            ls_engine="npgls",
            npgls_steps=npgls_steps,
            npgls_focus_jobs=npgls_focus_jobs,
            npgls_eval_budget=npgls_eval_budget,
            npgls_use_gls=True,
            npgls_mode="learned",
            npgls_weights=weights,
            npgls_lp_dual_gain=0.20,
            npgls_skip_cached=True,
            npgls_focus_temperature=0.35,
            npgls_move_temperature=0.20,
            npgls_stratified_eval=True,
            npgls_max_consec_plateau=1,
            npgls_online_adapt=True,
            isolate_i05_bucket=True,
        )
    raise ValueError(f"Unknown Phase 2 arm: {arm}")


def run_phase2_arm(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    budget: float,
    calibration: dict[str, Any] | None = None,
    *,
    weights: LearnedWeights | None = None,
    weights_sha256: str | None = None,
    lp_dual_gain: float = DEFAULT_LP_DUAL_GAIN,
    npgls_steps: int = 6,
    npgls_focus_jobs: int = 6,
    npgls_eval_budget: int = 2,
    max_generations: int | None = None,
    progress_sink: Callable[[EvaluationGateway], None] | None = None,
    capture: dict[str, Any] | None = None,
) -> tuple[
    dict[str, Any],
    list[Candidate],
    list[Candidate],
    list[Candidate],
    list[Candidate],
    list[Candidate],
]:
    """Execute one Phase 2 arm under the exact ``gs4_i05_shadow_lp`` inclusive clock.

    Returns ``(ledger, raw, p1, lp, tail, front)`` matching ``run_combined_with_front``.
    """
    if arm not in PHASE2_ARMS:
        raise ValueError(f"Unknown Phase 2 arm: {arm}")
    if arm == DEFAULT_V2_ARM:
        return run_combined_with_front(
            problem,
            DEFAULT_V2_ARM,
            seed,
            budget,
            calibration,
            max_generations=max_generations,
            progress_sink=progress_sink,
            capture=capture,
        )
    if arm == DEFAULT_V3_ARM and (npgls_steps, npgls_focus_jobs, npgls_eval_budget) == (6, 6, 2):
        return run_combined_with_front(
            problem,
            DEFAULT_V3_ARM,
            seed,
            budget,
            None,
            max_generations=max_generations,
            progress_sink=progress_sink,
            capture=capture,
        )

    wall = perf_counter
    start = wall()
    end = start + budget
    raw_budget, p1_budget, lp_budget = tail_budgets(budget, with_lp=True)
    timing_end = min(end, start + raw_budget + p1_budget)
    p1_cutoff = timing_end - start
    raw_end = start + raw_budget
    raw_guard = PhaseGuard(raw_budget, start, wall)
    p1_guard = PhaseGuard(p1_cutoff, start, wall)
    active = ActiveClock(wall)
    config = arm_config(GS4_BASE_ARM, seed, raw_budget)
    if max_generations is not None:
        config = replace(config, generations=max_generations)

    overrides = _arm_moead_overrides(
        arm,
        weights=weights,
        lp_dual_gain=lp_dual_gain,
        npgls_steps=npgls_steps,
        npgls_focus_jobs=npgls_focus_jobs,
        npgls_eval_budget=npgls_eval_budget,
    )
    search = make_npgls_search(config, replace(NPGLS_DEFAULT_MOEAD_OPTIONS, **overrides))
    assert isinstance(search, MoeadMixin)
    search.timer = active.active
    search.active_elapsed = lambda elapsed: elapsed - active.excluded

    opt = guided_options(GS4_BASE_ARM)
    assert opt is not None
    router = ProposalRouter(raw_end, wall)
    guided = GuidedVariation(
        config,
        opt,
        gain_probe=search.last_gain,
        terminal_probe=search.in_terminal,
        timer=active.active,
        group_proposal=router,
        group_coexist=True,
    )
    search.guided = guided

    pulse_rng = RNGManager(seed).stream("I05:shadow")
    pulse = ShadowPulse("early_lp_only", budget, pulse_rng, milestones=(0.35, 0.70))
    domain = SpatialDomain(problem)
    n_regions = len(problem.regions)
    latest_duals: list[tuple[tuple[float, ...], ...] | None] = [None]
    dual_updates = 0
    if overrides["npgls_lp_dual_gain"] > 0.0:
        search.lp_duals_provider = lambda: latest_duals[0]

    references: dict[str, Any] = {}
    init_evidence: dict[str, Any] = {}
    last_commit: dict[str, float] = {}
    processed = 0

    def setup(gateway: EvaluationGateway) -> None:
        references["gateway"] = gateway
        gateway.commit_guard = raw_guard

    def observer(event: str, data: dict[str, Any]) -> None:
        nonlocal processed, dual_updates
        if progress_sink is not None and "gateway" in data:
            progress_sink(data["gateway"])
        if event == "candidate":
            if raw_guard.passed_s is None:
                raise AssertionError("Raw candidate committed without passing deadline guard")
            last_commit["raw"] = raw_guard.passed_s
        if event == "initialization":
            references.update(population=data["population"], streams=data["streams"])
            pulse.initial_min_flow = min(c.evaluation.flow for c in data["population"])
        if event == "before_replacement":
            router.observe(data["subproblem"], data["candidate"])
        if event != "offspring":
            return
        processed = data["processed"]
        gw = data["gateway"]
        elapsed = wall() - start
        label = pulse.due(elapsed, raw_budget, processed, gw.archive.insertions)
        if label is None:
            return

        def run_pulse() -> None:
            nonlocal dual_updates
            pulse.run(
                label,
                domain,
                tuple(gw.archive.members),
                start,
                raw_budget,
                lambda _: None,
                lambda _: False,
            )
            if overrides["npgls_lp_dual_gain"] > 0.0:
                extracted = extract_window_duals_from_pulse(pulse, n_regions)
                if extracted is not None:
                    latest_duals[0] = extracted
                    dual_updates += 1

        active.run_excluded(run_pulse)

    stop_reason = "engine"
    try:
        raw_result = run_policy(
            problem,
            "BILL_PERMUTED",
            config,
            init_evidence,
            observer=observer,
            interleave=search,
            guided_offspring=guided,
            ordinary_path=guided.ordinary,
            gateway_setup=setup,
            started_at=start,
        )
    except CommitDeadlineReached:
        raw_result = None
        stop_reason = "deadline_guard"
    router.clear()
    if "population" not in references:
        raise RuntimeError("Initialization ran beyond its budget; no complete raw run")

    raw_gateway = references["gateway"]
    raw = list(raw_gateway.archive.members)
    raw_ideal = raw_gateway.ideal
    raw_fingerprint = tuple(raw)
    streams = references["streams"]
    raw_rng = streams.snapshot()
    raw_seconds = wall() - start

    timing_gateway = EvaluationGateway(problem, _seed_archive(raw))
    timing_gateway.ideal = raw_ideal
    timing_gateway.commit_guard = p1_guard

    def record_p1(_candidate: Candidate) -> None:
        if p1_guard.passed_s is None:
            raise AssertionError("P1 candidate committed without passing deadline guard")
        last_commit["p1"] = p1_guard.passed_s

    timing_gateway.candidate_sink = record_p1
    search.engine_config = arm_config(GS4_BASE_ARM, seed, p1_cutoff)
    if max_generations is not None:
        search.engine_config = replace(search.engine_config, generations=max_generations)
    search.timer = wall
    tick = wall()
    try:
        search._terminal_sweep(
            references["population"], timing_gateway, RNGManager(seed), lambda: wall() - start
        )
    except CommitDeadlineReached:
        pass
    p1_seconds = wall() - tick
    search.active_elapsed = None
    p1 = extract_new_members(timing_gateway.archive.members, raw_fingerprint)
    lp = list(pulse.lp_archive.members)
    pre_lp = merge_archive(timing_gateway.archive.members, lp)

    slots: list[dict[str, Any]] = []
    tail: list[Candidate] = []
    tail_tick = wall()
    lp_end = min(end, tail_tick + lp_budget)
    lo = min(c.evaluation.flow for c in pre_lp.members)
    hi = max(c.evaluation.flow for c in pre_lp.members)
    for i, cap in enumerate([*(lo * r for r in CAPS), hi]):
        now = wall()
        hard = min(lp_end, now + min(2.0, max(0.0, lp_end - now) / (8 - i)))
        anchor = min(
            pre_lp.members,
            key=lambda c: (
                c.evaluation.flow > cap + 1e-9,
                c.evaluation.bill if c.evaluation.flow <= cap + 1e-9 else c.evaluation.flow,
                c.evaluation.objectives,
                c.genotype.ms,
                c.genotype.os,
            ),
        )
        witness, note = oneb(problem, anchor, cap, deadline=hard, clock=wall, diagnostics=False)
        commit = wall()
        commit_elapsed = commit - start
        if witness is not None and commit < hard and commit_elapsed < budget:
            tail.append(witness)
            last_commit["terminal_lp"] = commit_elapsed
        else:
            witness = None
        slots.append(
            dict(
                cap=cap,
                success=witness is not None,
                outcome=note["outcome"],
                elapsed_s=commit_elapsed if witness is not None else None,
            )
        )
    tail_seconds = wall() - tail_tick
    if (
        tuple(raw_gateway.archive.members) != raw_fingerprint
        or raw_gateway.ideal != raw_ideal
        or raw_rng != streams.snapshot()
    ):
        raise AssertionError("Timing path changed raw archive, ideal or RNG")

    end_stamp = wall()
    raw_active = max(0.0, raw_seconds - active.excluded)
    init_s = raw_gateway.seconds["initialization"]
    ls_s = search.ls_seconds
    evo_s = max(0.0, raw_active - init_s - ls_s)
    commit_violations = sum(
        last_commit.get(key, 0.0) >= threshold
        for key, threshold in (
            ("raw", raw_budget),
            ("p1", p1_cutoff),
            ("terminal_lp", budget),
        )
    )
    commit_violations += sum(
        root.get("committed_s", 0.0) >= raw_budget for p in pulse.ledger for root in p["roots"]
    )
    if commit_violations:
        raise AssertionError("A candidate committed after its phase deadline")

    moead_rec = search.moead_summary()
    ledger: dict[str, Any] = dict(
        arm=arm,
        seed=seed,
        budget_s=budget,
        elapsed_s=end_stamp - start,
        raw_cutoff_s=raw_budget,
        p1_cutoff_s=p1_cutoff,
        p1_reserve_s=p1_budget,
        terminal_lp_reserve_s=lp_budget,
        raw_stop=stop_reason,
        last_commit=last_commit,
        commits_after_deadline=commit_violations,
        seconds=dict(
            init=init_s,
            evo=evo_s,
            ls=ls_s,
            pulse=active.excluded,
            p1=p1_seconds,
            terminal_lp=tail_seconds,
            other=max(0.0, end_stamp - start - raw_seconds - p1_seconds - tail_seconds),
        ),
        n7_diagnostics=dict(
            times=getattr(search, "_mtime", {}), gains=getattr(search, "_mgain", {})
        ),
        npgls=moead_rec.get("npgls", {}),
        moead_counts=moead_rec.get("counts", {}),
        lp_dual_updates=dual_updates,
        weights_sha256=weights_sha256,
        raw_ideal=raw_ideal,
        raw_rng_equal=True,
        raw_processed=processed,
        slots=slots,
        pulses=pulse.ledger,
        raw_exact=raw_gateway.counts["exact"],
        raw_late_uncommitted=raw_gateway.counts["late_uncommitted"],
        i05=dict(
            calls=router.calls,
            generated=router.generated,
            seconds=router.total_seconds,
            bracket_second=router.second,
            bracket_cancelled=router.cancelled,
            cache_hits=router.cache_hits,
            cache_misses=router.cache_misses,
            hot_index_seconds=router.hot_index_seconds,
            cold_index_seconds=router.cold_index_seconds,
            generation_limit_s=GENERATION_LIMITS.get(len(problem.jobs), 0.12),
            group_attempts=guided.group_attempts,
            group_fallbacks=guided.group_fallbacks,
            tdr_coexist_attempts=guided.tdr_coexist_attempts,
            final_group_share=guided.group_share(max(0.0, active.active() - guided.t0)),
            group_min_share=guided.group_min_share,
            group_max_share=guided.group_max_share,
            group_budget_soft_cap=guided.group_budget_soft_cap,
            group_budget_hard_cap=guided.group_budget_hard_cap,
            group_overhead_seconds=guided.group_overhead_seconds,
        ),
    )
    front = merge_archive(pre_lp.members, tail).members
    if capture is not None:
        capture.update(
            initialization=init_evidence,
            population=list(raw_result.population)
            if raw_result is not None
            else list(references["population"]),
            trace=raw_result.trace if raw_result is not None else [],
            counts=dict(raw_gateway.counts),
            component_seconds=dict(raw_gateway.seconds),
            q_table=None,
            local_search={
                "steps": search.steps,
                "polish": search.polish_steps,
                "moead": moead_rec,
            },
            config=config,
        )
    return ledger, raw, p1, lp, tail, front
