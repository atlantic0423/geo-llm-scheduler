"""Zero-learning 6-arm leave-one-out ablation campaign for working-default/v3."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import Candidate, PowerModel, ProblemInstance
from geo_llm_scheduler.engine.evaluation import CommitDeadlineReached, EvaluationGateway
from geo_llm_scheduler.experiments.gs4_i05_shadow_lp import (
    CAPS,
    DEFAULT_V3_ARM,
    GENERATION_LIMITS,
    GS4_BASE_ARM,
    NPGLS_DEFAULT_MOEAD_OPTIONS,
    ActiveClock,
    PhaseGuard,
    ProposalRouter,
    _seed_archive,
    arm_config,
    extract_new_members,
    guided_options,
    make_npgls_search,
    merge_archive,
    run_combined_with_front,
    tail_budgets,
)
from geo_llm_scheduler.experiments.rl23 import run_policy
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation
from geo_llm_scheduler.lsv2.moead_search import MoeadMixin
from geo_llm_scheduler.lsv2.shadow_lp import ShadowPulse, oneb
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.utils.rng import RNGManager
from research.i05.resources import check_workers, output_lock, physical_cpus
from research.npgls import phase2_campaign as pc
from research.npgls.phase2_e2e import verify_front_exact

V3_ABLATION_ARMS: tuple[str, ...] = (
    "V3_FULL",
    "V3_WO_PHYS_POTENTIAL",
    "V3_WO_BDIFF_RAND",
    "V3_WO_I05",
    "V3_WO_LP",
    "V3_WO_TDR",
)

V3_NEW_ABLATION_ARMS: tuple[str, ...] = ("V3_WO_INIT_RAND", "V3_WO_P1_POLISH")
V3_ALL_ABLATION_ARMS = V3_ABLATION_ARMS + V3_NEW_ABLATION_ARMS
_P1_ORIGINS = frozenset(("LSV2:RIGHTSHIFT", "LSV2:TERMINAL_A7", "LSV2:TERMINAL_A8"))

OOD10_CASES: tuple[str, ...] = tuple(f"mx_n100_f{i:02d}_r01" for i in range(1, 11))
DEFAULT_SEEDS: tuple[int, ...] = (29301, 29302, 29303)


def ablation_spec(arm: str) -> dict[str, Any]:
    """Return exact single-factor ablation configuration for a supported arm."""
    if arm not in V3_ALL_ABLATION_ARMS:
        raise ValueError(f"Unknown v3 ablation arm: {arm}")
    base: dict[str, Any] = {
        "base_arm": DEFAULT_V3_ARM,
        "seed_mode": "b_diff",
        "npgls_mode": "phys_only",
        "npgls_use_gls": True,
        "npgls_stratified_eval": True,
        "npgls_skip_cached": True,
        "i05_enabled": True,
        "tdr_enabled": True,
        "shadow_enabled": True,
    }
    if arm == "V3_FULL":
        return base
    if arm == "V3_WO_PHYS_POTENTIAL":
        return {**base, "npgls_mode": "tch_random", "npgls_use_gls": False}
    if arm == "V3_WO_BDIFF_RAND":
        return {**base, "seed_mode": "random_point"}
    if arm == "V3_WO_I05":
        return {**base, "i05_enabled": False}
    if arm == "V3_WO_LP":
        return {**base, "shadow_enabled": False}
    if arm == "V3_WO_TDR":
        return {**base, "tdr_enabled": False}
    if arm == "V3_WO_INIT_RAND":
        return {**base, "initialization_arm": "EXT_MOEAD"}
    return {**base, "p1_enabled": False}


def ablation_budgets(arm: str, budget: float) -> tuple[float, float, float]:
    """Return inclusive raw, P1 and terminal LP budgets for an ablation arm."""
    spec = ablation_spec(arm)
    raw, p1, lp = tail_budgets(budget, bool(spec["shadow_enabled"]))
    if not spec.get("p1_enabled", True):
        return budget - lp, 0.0, lp
    return raw, p1, lp


def run_v3_ablation_arm(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    budget: float,
    *,
    m253: bool = False,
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
    """Execute one zero-learning v3 ablation arm under exact inclusive wall-clock framing."""
    spec = ablation_spec(arm)
    if m253 and arm != "V3_WO_INIT_RAND":
        spec["initialization_arm"] = "M253_SPLIT"
    if arm == "V3_FULL":
        v3_ledger, v3_raw, v3_p1, v3_lp, v3_tail, v3_front = run_combined_with_front(
            problem,
            DEFAULT_V3_ARM,
            seed,
            budget,
            None,
            initialization_arm=spec.get("initialization_arm"),
            max_generations=max_generations,
            progress_sink=progress_sink,
            capture=capture,
        )
        normalized_ledger = dict(v3_ledger)
        normalized_ledger["arm"] = arm
        normalized_ledger["ablation_spec"] = spec
        return normalized_ledger, v3_raw, v3_p1, v3_lp, v3_tail, v3_front

    wall = perf_counter
    start = wall()
    end = start + budget
    shadow_enabled = bool(spec["shadow_enabled"])
    i05_enabled = bool(spec["i05_enabled"])
    tdr_enabled = bool(spec["tdr_enabled"])

    raw_budget, p1_budget, lp_budget = ablation_budgets(arm, budget)
    timing_end = min(end, start + raw_budget + p1_budget)
    p1_cutoff = timing_end - start
    raw_end = start + raw_budget
    p1_enabled = bool(spec.get("p1_enabled", True))
    raw_guard = PhaseGuard(raw_budget, start, wall)
    p1_guard = PhaseGuard(p1_cutoff, start, wall)
    active = ActiveClock(wall)
    config = arm_config(GS4_BASE_ARM, seed, raw_budget)
    if max_generations is not None:
        config = replace(config, generations=max_generations)

    options = replace(
        NPGLS_DEFAULT_MOEAD_OPTIONS,
        seed_mode=str(spec["seed_mode"]),
        npgls_mode=str(spec["npgls_mode"]),
        npgls_use_gls=bool(spec["npgls_use_gls"]),
        npgls_stratified_eval=bool(spec["npgls_stratified_eval"]),
        npgls_skip_cached=bool(spec["npgls_skip_cached"]),
    )
    search = make_npgls_search(config, options)
    assert isinstance(search, MoeadMixin)
    search.timer = active.active
    search.active_elapsed = lambda elapsed: elapsed - active.excluded
    search.terminal_share = None

    opt = guided_options(GS4_BASE_ARM)
    assert opt is not None
    router = ProposalRouter(raw_end, wall) if i05_enabled else None
    guided = GuidedVariation(
        config,
        opt,
        gain_probe=search.last_gain,
        terminal_probe=search.in_terminal,
        timer=active.active,
        group_proposal=router,
        group_coexist=i05_enabled and tdr_enabled,
    )
    search.guided = guided

    pulse_rng = RNGManager(seed).stream("I05:shadow")
    pulse = (
        ShadowPulse("early_lp_only", budget, pulse_rng, milestones=(0.35, 0.70))
        if shadow_enabled
        else None
    )
    domain = SpatialDomain(problem) if pulse is not None else None
    references: dict[str, Any] = {}
    init_evidence: dict[str, Any] = {}
    init_origins: Counter[str] = Counter()
    last_commit: dict[str, float] = {}
    processed = 0

    def setup(gateway: EvaluationGateway) -> None:
        references["gateway"] = gateway
        gateway.commit_guard = raw_guard

    def observer(event: str, data: dict[str, Any]) -> None:
        nonlocal processed
        if progress_sink is not None and "gateway" in data:
            progress_sink(data["gateway"])
        if event == "candidate":
            if raw_guard.passed_s is None:
                raise AssertionError("Raw candidate committed without passing deadline guard")
            last_commit["raw"] = raw_guard.passed_s
        if event == "initialization":
            references.update(population=data["population"], streams=data["streams"])
            if arm in V3_NEW_ABLATION_ARMS:
                init_origins.update(c.origin for c in data["population"])
            if pulse is not None:
                pulse.initial_min_flow = min(c.evaluation.flow for c in data["population"])
        if event == "before_replacement" and router is not None:
            router.observe(data["subproblem"], data["candidate"])
        if event != "offspring":
            return
        processed = data["processed"]
        if pulse is None or domain is None:
            return
        gw = data["gateway"]
        elapsed = wall() - start
        label = pulse.due(elapsed, raw_budget, processed, gw.archive.insertions)
        if label is None:
            return

        def run_pulse() -> None:
            pulse.run(
                label,
                domain,
                tuple(gw.archive.members),
                start,
                raw_budget,
                lambda _: None,
                lambda _: False,
            )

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
            initialization_arm=spec.get("initialization_arm"),
        )
    except CommitDeadlineReached:
        raw_result = None
        stop_reason = "deadline_guard"
    if router is not None:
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

    p1: list[Candidate] = []
    p1_seconds = 0.0
    p1_evals = 0
    timing_front = raw
    if p1_enabled:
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

        p1_evals = timing_gateway.counts["exact"]
        timing_front = timing_gateway.archive.members
    else:
        search.active_elapsed = None
    lp = list(pulse.lp_archive.members) if pulse is not None else []
    pre_lp = merge_archive(timing_front, lp)

    slots: list[dict[str, Any]] = []
    tail: list[Candidate] = []
    tail_tick = wall()
    lp_end = min(end, tail_tick + lp_budget)
    if shadow_enabled:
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
    if pulse is not None:
        commit_violations += sum(
            root.get("committed_s", 0.0) >= raw_budget for p in pulse.ledger for root in p["roots"]
        )
    if commit_violations:
        raise AssertionError("A candidate committed after its phase deadline")

    moead_rec = search.moead_summary()
    tdr_attempts = sum(cell.attempts for cell in guided.cells.values())
    ledger: dict[str, Any] = dict(
        arm=arm,
        ablation_spec=spec,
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
        raw_ideal=raw_ideal,
        raw_rng_equal=True,
        raw_processed=processed,
        slots=slots,
        pulses=pulse.ledger if pulse is not None else [],
        raw_exact=raw_gateway.counts["exact"],
        raw_late_uncommitted=raw_gateway.counts["late_uncommitted"],
        tdr_attempts=tdr_attempts,
        guided_slots=guided.slots,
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
        )
        if router is not None
        else None,
        npgls=moead_rec.get("npgls", {}),
        moead_counts=moead_rec.get("counts", {}),
        lp_dual_updates=0,
        weights_sha256=None,
    )
    front = merge_archive(pre_lp.members, tail).members
    if arm in V3_NEW_ABLATION_ARMS:
        p1_counts = {
            origin: timing_gateway.counts[f"exact:{origin}"] if p1_enabled else 0
            for origin in sorted(_P1_ORIGINS | {"stage0_zero_gap"})
        }
        ledger.update(
            initialization_policy=init_evidence["policy"],
            initialization_origins=dict(init_origins),
            initialization_sha256=init_evidence["initial_population_sha256"],
            p1_evals=p1_evals,
            p1_seconds=p1_seconds,
            p1_origin_evals=p1_counts,
        )
        if arm == "V3_WO_INIT_RAND" and (
            init_evidence["policy"] != "random"
            or set(init_origins) != {"pure_random_initialization"}
            or any(
                count
                for key, count in raw_gateway.counts.items()
                if key == "exact:bill_seed_BILL" or key.startswith("exact:initial_mode_")
            )
        ):
            raise AssertionError("Random ablation used a heuristic initializer")
        if not p1_enabled and (
            p1
            or p1_seconds
            or p1_evals
            or "p1" in last_commit
            or any(c.origin in _P1_ORIGINS for c in (*raw, *lp, *tail, *front))
            or any(c.origin == "stage0_zero_gap" for c in raw)
        ):
            raise AssertionError("P1 ablation produced a terminal polish candidate")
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


def build_ablation_matrix(
    *,
    dev: Path | None,
    dev_cases: Sequence[str],
    dev_seeds: Sequence[int],
    ood_dir: Path | None,
    ood_cases: Sequence[str],
    ood_seeds: Sequence[int],
    arms: Sequence[str],
    budget_override: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Construct strict LPT-ordered 6-arm ablation matrix and verify input hashes."""
    for arm in arms:
        if arm not in V3_ALL_ABLATION_ARMS:
            raise ValueError(f"Unknown v3 ablation arm: {arm}")
    units: list[dict[str, Any]] = []
    inputs: dict[str, str] = {}

    if dev is not None and dev_cases and dev_seeds:
        pc._assert_public_path(dev, "dev")
        for case in dev_cases:
            input_sha = pc.digest(pc._public(dev, "dev_30", case))
            jobs = int(case.split("_")[1])
            budget = float(budget_override if budget_override is not None else pc.BUDGET[jobs])
            inputs[f"dev30_oof:{case}"] = input_sha
            for seed in dev_seeds:
                for arm in arms:
                    units.append(
                        dict(
                            suite="dev30_oof",
                            case=case,
                            arm=arm,
                            seed=int(seed),
                            budget=budget,
                            jobs=jobs,
                        )
                    )

    if ood_dir is not None and ood_cases and ood_seeds:
        pc._assert_public_path(ood_dir, "ood_dir")
        for case in ood_cases:
            entry = pc._ood_entry(ood_dir, case)
            jobs = int(entry["jobs"])
            budget = float(budget_override if budget_override is not None else pc.BUDGET[jobs])
            inputs[f"ood10_n100:{case}"] = str(entry["sha256"])
            for seed in ood_seeds:
                for arm in arms:
                    units.append(
                        dict(
                            suite="ood10_n100",
                            case=case,
                            arm=arm,
                            seed=int(seed),
                            budget=budget,
                            jobs=jobs,
                        )
                    )

    units.sort(key=lambda u: (-float(u["budget"]), u["suite"], u["case"], u["seed"], u["arm"]))
    return units, inputs


def _load_unit_problem(
    dev: Path | None, ood_dir: Path | None, suite: str, case: str
) -> tuple[ProblemInstance, str]:
    if suite == "blind90_m253" and dev is not None:
        path = dev / "blind_90" / f"{case}.json"
        return replace(load_instance(path), power_model=PowerModel(*pc.POWER)), pc.digest(path)
    if suite == "dev30_oof":
        if dev is None:
            raise ValueError("dev directory required for dev30_oof")
        path = pc._public(dev, "dev_30", case)
        return pc._problem(dev, case, "dev_30"), pc.digest(path)
    if suite == "ood10_n100":
        if ood_dir is None:
            raise ValueError("ood-dir required for ood10_n100")
        entry = pc._ood_entry(ood_dir, case)
        prob = replace(load_instance(entry["resolved"]), power_model=PowerModel(*pc.POWER))
        return prob, str(entry["sha256"])
    raise ValueError(f"Unknown suite: {suite}")


def _run_unit(
    spec: tuple[Path | None, Path | None, Path, dict[str, Any], int, str],
) -> dict[str, Any]:
    dev, ood_dir, out, unit, cpu, source = spec
    pc.bind_worker(cpu)
    suite = str(unit["suite"])
    case = str(unit["case"])
    arm = str(unit["arm"])
    seed = int(unit["seed"])
    budget = float(unit["budget"])

    problem, input_sha = _load_unit_problem(dev, ood_dir, suite, case)
    m253 = suite == "blind90_m253"
    if m253 and (input_sha != unit["input"] or len(problem.jobs) != unit["jobs"]):
        raise ValueError("Blind90 input mismatch")
    settings: dict[str, Any] = dict(
        suite=suite,
        case=case,
        arm=arm,
        ablation_spec=ablation_spec(arm),
        seed=seed,
        budget=budget,
        power=list(pc.POWER),
        input=input_sha,
        source=source,
    )

    if m253:
        settings["policy"] = unit["policy"]
        settings["expected_init"] = unit["expected_init"]
    target = out / "runs" / f"{suite}__{case}-{seed}-{arm}.json"
    lock = target.with_suffix(".lock")
    hb_path = out / "heartbeats" / f"cpu_{cpu:02d}.json"
    pid = os.getpid()

    if target.exists():
        stored = pc._read(target)
        sha = stored.pop("sha256")
        if sha != pc._sha_json(stored) or stored["config_sha256"] != pc._sha_json(settings):
            raise RuntimeError(f"Incompatible or damaged checkpoint: {target}")
        for bucket in ("raw", "p1", "pulse", "tail", "front"):
            for row in stored[bucket]:
                pc._candidate(problem, row, structural=bucket == "raw")
        pc._atomic_write_json(
            hb_path,
            dict(
                state="resumed",
                pid=pid,
                cpu=cpu,
                suite=suite,
                case=case,
                arm=arm,
                seed=seed,
                updated_utc=pc._utc_now(),
            ),
        )
        return dict(stored["ledger"], suite=suite, case=case, resume=True)

    with output_lock(lock):
        started_t = perf_counter()
        started_utc = pc._utc_now()
        last_hb = [0.0]

        def write_hb(state: str, evals: int, archive_size: int) -> None:
            pc._atomic_write_json(
                hb_path,
                dict(
                    state=state,
                    pid=pid,
                    cpu=cpu,
                    suite=suite,
                    case=case,
                    arm=arm,
                    seed=seed,
                    budget_s=budget,
                    evals=evals,
                    archive_size=archive_size,
                    elapsed_s=round(perf_counter() - started_t, 2),
                    started_utc=started_utc,
                    updated_utc=pc._utc_now(),
                ),
            )

        write_hb("running", 0, 0)

        def progress_sink(gateway: EvaluationGateway) -> None:
            now = perf_counter()
            if now - last_hb[0] >= 10.0:
                last_hb[0] = now
                write_hb("running", int(gateway.counts["exact"]), len(gateway.archive.members))

        capture: dict[str, Any] = {}
        ledger, raw, p1, pulse, tail, front = run_v3_ablation_arm(
            problem,
            arm,
            seed,
            budget,
            progress_sink=progress_sink,
            m253=m253,
            capture=capture if m253 else None,
        )
        if m253:
            init = capture["initialization"]
            if (
                init["policy"] != unit["policy"]
                or init["initial_population_sha256"] != unit["expected_init"]
                or init["initial_archive_sha256"] != unit["expected_archive"]
            ):
                raise AssertionError("Blind90 mismatched initialization")
            ledger.update(
                initialization_policy=init["policy"],
                initialization_sha256=init["initial_population_sha256"],
                initialization_archive_sha256=init["initial_archive_sha256"],
            )
        if int(ledger.get("commits_after_deadline", 0)) != 0:
            raise AssertionError(f"Deadline violation in {suite}/{case}/{seed}/{arm}")

        front_checked, front_mismatches = verify_front_exact(problem, front)
        if front_mismatches != 0:
            raise AssertionError(
                f"verify_front_exact found {front_mismatches}/{front_checked} mismatches"
            )

        payload: dict[str, Any] = dict(
            settings=settings,
            config_sha256=pc._sha_json(settings),
            ledger=ledger,
            raw=[pc._row(c) for c in raw],
            p1=[pc._row(c) for c in p1],
            pulse=[pc._row(c) for c in pulse],
            tail=[pc._row(c) for c in tail],
            front=[pc._row(c) for c in front],
        )
        exact_checks = 0
        for bucket in ("raw", "p1", "pulse", "tail", "front"):
            for row in payload[bucket]:
                pc._candidate(problem, row, structural=bucket == "raw")
                exact_checks += 1
        for pulse_record in ledger.get("pulses", ()):
            for root in pulse_record.get("roots", ()):
                if root.get("admitted"):
                    for slot in ("anchor", "primal"):
                        pc._candidate(problem, root[slot], structural=False)
                        exact_checks += 1

        ledger.update(
            suite=suite,
            case=case,
            independent_exact=exact_checks,
            independent_front_checked=front_checked,
            independent_max_error=0.0,
        )
        pc._atomic_write_json(target, dict(payload, sha256=pc._sha_json(payload)))
        write_hb("completed", int(ledger.get("raw_exact", 0)), len(front))
        return dict(ledger, resume=False)


def _resolve_pins(workers: int, cpus: list[int] | None, *, preflight: bool) -> list[int] | None:
    if sys.platform == "linux" or not preflight or cpus is not None:
        return check_workers(workers, cpus)
    if workers < 1:
        raise ValueError("Worker count must be >= 1")
    if len(physical_cpus()) >= workers:
        return check_workers(workers, None)
    return None


def main() -> None:
    """Plan, preflight, and execute the zero-learning 6-arm v3 ablation campaign."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, default=None)
    p.add_argument("--ood-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=list(V3_ABLATION_ARMS))
    p.add_argument("--dev-cases", nargs="*")
    p.add_argument("--dev-seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    p.add_argument("--ood-cases", nargs="*")
    p.add_argument("--ood-seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    p.add_argument("--skip-dev", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--budget-override", type=float)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()

    pins = _resolve_pins(a.workers, a.cpus, preflight=a.preflight)
    dev_cases: Sequence[str] = (
        () if (a.skip_dev or a.dev is None) else (a.dev_cases or pc.DEV30_CASES)
    )
    ood_cases: Sequence[str] = () if a.ood_dir is None else (a.ood_cases or OOD10_CASES)

    matrix, inputs = build_ablation_matrix(
        dev=a.dev,
        dev_cases=dev_cases,
        dev_seeds=a.dev_seeds,
        ood_dir=a.ood_dir,
        ood_cases=ood_cases,
        ood_seeds=a.ood_seeds,
        arms=a.arms,
        budget_override=a.budget_override,
    )
    if not matrix:
        raise ValueError("Empty campaign matrix; specify --dev and/or --ood-dir units")

    worker_count = len(pins) if pins is not None else a.workers
    slots, loads = pc.assign_lpt_slots(matrix, worker_count)
    source = pc._sha_json(pc._source_npgls())
    inputs_sha = pc._sha_json(inputs)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pc.ROOT, text=True).strip()
    master: dict[str, Any] = dict(
        protocol="npgls-v3-ablation6-v1",
        arms=list(a.arms),
        matrix=matrix,
        source_sha256=source,
        inputs_sha256=inputs_sha,
        commit=commit,
        inputs=inputs,
        power=list(pc.POWER),
    )
    manifest = dict(master, config_sha256=pc._sha_json(master))

    if a.preflight:
        print(
            json.dumps(
                dict(
                    units=len(matrix),
                    dev_units=sum(1 for u in matrix if u["suite"] == "dev30_oof"),
                    ood_units=sum(1 for u in matrix if u["suite"] == "ood10_n100"),
                    workers=a.workers,
                    cpus=pins,
                    serial_seconds=sum(float(u["budget"]) for u in matrix),
                    lpt_min_worker_s=min(loads),
                    lpt_max_worker_s=max(loads),
                    commit=commit,
                    source_sha256=source,
                    inputs_sha256=inputs_sha,
                    config_sha256=manifest["config_sha256"],
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    assert pins is not None
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "runs").mkdir(exist_ok=True)
    (a.output / "heartbeats").mkdir(exist_ok=True)
    manifest_path = a.output / "manifest.json"
    if (
        manifest_path.is_file()
        and pc._read(manifest_path)["config_sha256"] != manifest["config_sha256"]
    ):
        raise ValueError("Resume manifest does not match")
    pc._atomic_write_json(manifest_path, manifest)

    started_utc = pc._utc_now()
    started_t = perf_counter()
    status_path = a.output / "status.json"

    def write_status(state: str, done_rows: list[dict[str, Any]], failed: int = 0) -> None:
        pc._atomic_write_json(
            status_path,
            dict(
                state=state,
                pid=os.getpid(),
                commit=commit,
                config_sha256=manifest["config_sha256"],
                workers=a.workers,
                cpus=pins,
                total_units=len(matrix),
                completed_units=len(done_rows),
                resumed_units=sum(1 for r in done_rows if r.get("resume")),
                failed_units=failed,
                dev_completed=sum(1 for r in done_rows if r.get("suite") == "dev30_oof"),
                ood_completed=sum(1 for r in done_rows if r.get("suite") == "ood10_n100"),
                lpt_min_worker_s=min(loads),
                lpt_max_worker_s=max(loads),
                elapsed_s=round(perf_counter() - started_t, 2),
                started_utc=started_utc,
                updated_utc=pc._utc_now(),
            ),
        )

    write_status("running", [])
    queue = [
        (a.dev, a.ood_dir, a.output, unit, pins[slots[i]], source) for i, unit in enumerate(matrix)
    ]

    results: list[dict[str, Any]] = []
    if a.workers == 1:
        for spec in queue:
            row = _run_unit(spec)
            results.append(row)
            write_status("running", results)
    else:
        pools = [ProcessPoolExecutor(max_workers=1) for _ in pins]
        try:
            future_map: dict[Future[dict[str, Any]], int] = {}
            for i, spec in enumerate(queue):
                fut = pools[slots[i]].submit(_run_unit, spec)
                future_map[fut] = i
            ordered: list[dict[str, Any] | None] = [None] * len(queue)
            for fut in as_completed(future_map):
                idx = future_map[fut]
                row = fut.result()
                ordered[idx] = row
                results = [r for r in ordered if r is not None]
                write_status("running", results)
            results = [r for r in ordered if r is not None]
        finally:
            for pool in pools:
                pool.shutdown()

    pc._atomic_write_json(a.output / "RUN_RECEIPTS.json", results)
    write_status("complete", results)
    files = sorted(
        x
        for x in (
            [a.output / "manifest.json", a.output / "RUN_RECEIPTS.json", a.output / "status.json"]
            + sorted((a.output / "runs").glob("*.json"))
        )
        if x.is_file()
    )
    (a.output / "SHA256SUMS").write_text(
        "".join(f"{pc.digest(x)}  {x.relative_to(a.output).as_posix()}\n" for x in files),
        encoding="utf-8",
    )
    print(
        json.dumps(
            dict(
                state="complete",
                completed=len(results),
                total=len(matrix),
                elapsed_s=round(perf_counter() - started_t, 2),
                commit=commit,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
