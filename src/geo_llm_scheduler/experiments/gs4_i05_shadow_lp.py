"""Adopted GS4 + I05 + ShadowPulse/1B-LP orchestrator with separate commit guards."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from time import perf_counter
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.engine.evaluation import CommitDeadlineReached, EvaluationGateway
from geo_llm_scheduler.experiments.lsv2_study import operator_config
from geo_llm_scheduler.experiments.rl23 import run_policy
from geo_llm_scheduler.experiments.s4_moead import arm_config, guided_options, make_search
from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation
from geo_llm_scheduler.lsv2.moead_search import MoeadMixin, MoeadOptions, with_moead
from geo_llm_scheduler.lsv2.qlearning import QLearningSearch
from geo_llm_scheduler.lsv2.residual_circuit import Frame, Group, RootIndex, generate, materialize
from geo_llm_scheduler.lsv2.search import LSV2Config, LSV2Search
from geo_llm_scheduler.lsv2.shadow_lp import ShadowPulse, oneb
from geo_llm_scheduler.moead.core import maximum
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.utils.rng import RNGManager

GS4_BASE_ARM = "GS4_GUIDED_RAND_SWITCH_D4"
DEFAULT_V2_ARM = "GS4_I05_shadow_lp"
DEFAULT_V3_ARM = "NPGLS_B11_NOVEL_PHYS_LP"
ARMS = ("GS4_base", "GS4_shadow_lp", "GS4_I05_raw", DEFAULT_V2_ARM, DEFAULT_V3_ARM)
CAPS = (1.0, 1.02, 1.05, 1.10, 1.25, 1.50, 2.0)
# Public 30-root calibration put the 100/200-task cold p95 at about
# 62/74 ms. These per-call ceilings allow headroom; raw commits have their own guard.
GENERATION_LIMITS = {50: 0.04, 100: 0.08, 200: 0.12}
NPGLS_DEFAULT_LSV2_CONFIG = LSV2Config(
    time_share=0.20,
    seed_rule="gap",
    seed_discount=0.5,
    end_bonus=1.0,
    flow_end_shares=(0.8, 0.15, 0.05),
    trajectory_steps=3,
    budget=3,
    frame_steps=50,
    operators=("A1", "A2", "A3", "A4", "A5", "P2_FLOW", "P2_MIXED"),
    polish_region="all",
    polish_targets="partial",
    polish_budget=3,
    polish_selection="fresh_region",
    polish_diagnostics=True,
    polish_method="common_fast",
    polish_pool_directions=False,
)
NPGLS_DEFAULT_MOEAD_OPTIONS = MoeadOptions(
    terminal_ops=("A7", "A8"),
    seed_mode="b_diff",
    trace=True,
    share_mode="equimarginal",
    ls_engine="npgls",
    npgls_steps=6,
    npgls_focus_jobs=6,
    npgls_eval_budget=2,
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


def make_npgls_search(
    config: Config,
    options: MoeadOptions = NPGLS_DEFAULT_MOEAD_OPTIONS,
) -> LSV2Search:
    """Build a Q-learning-free LSV2Search + MoeadMixin running MOEAD-B-DIFF x N-PGLS."""
    search = LSV2Search(
        NPGLS_DEFAULT_LSV2_CONFIG,
        config,
        operator_config(config.seed, config.seconds or 1.0),
        retain_steps=True,
    )
    search.polish_reflow = False
    search.polish_after_episode = False
    search.terminal_share = None
    with_moead(search, options)
    return search


@dataclass(slots=True)
class ActiveClock:
    """Expose inclusive wall time and subtract synchronous pulse work for feedback."""

    wall: Callable[[], float] = perf_counter
    excluded: float = 0.0
    paused: float | None = None

    def active(self) -> float:
        """Return monotonic time available to the structural search."""
        return (self.wall() if self.paused is None else self.paused) - self.excluded

    def run_excluded(self, call: Callable[[], None]) -> None:
        """Execute an isolated interval without changing the active clock."""
        if self.paused is not None:
            raise RuntimeError("Nested excluded interval")
        self.paused = self.wall()
        try:
            call()
        finally:
            self.excluded += self.wall() - self.paused
            self.paused = None


class PhaseGuard:
    """Single-read phase deadline guard reusing the passing check timestamp."""

    def __init__(
        self, limit: float, start: float, clock: Callable[[], float] = perf_counter
    ) -> None:
        """Bind a relative cutoff ``limit`` against run origin ``start``."""
        if limit <= 0:
            raise ValueError("Positive phase cutoff required")
        self.limit = limit
        self.start = start
        self.clock = clock
        self.passed_s: float | None = None

    def __call__(self) -> bool:
        """Record elapsed time and admit only strictly before ``limit``."""
        elapsed = self.clock() - self.start
        if elapsed >= self.limit:
            return False
        self.passed_s = elapsed
        return True


@dataclass(slots=True)
class Pending:
    """A second bracket point tied to one complete incumbent witness."""

    root: Candidate
    index: RootIndex
    group: Group
    first: Genotype


class RootIndexCache:
    """Bounded run-local cache keyed by complete immutable physical witness."""

    def __init__(self, capacity: int = 128) -> None:
        if capacity < 1:
            raise ValueError("Root cache capacity must be positive")
        self.capacity = capacity
        self.problem: ProblemInstance | None = None
        self.entries: OrderedDict[tuple[Any, ...], RootIndex] = OrderedDict()

    def lookup(self, problem: ProblemInstance, root: Candidate) -> tuple[RootIndex, bool]:
        """Return an index and whether this problem/MS/OS/timing was cached."""
        if self.problem is not problem:
            self.problem = problem
            self.entries.clear()
        key = (root.genotype, root.schedule.starts, root.evaluation)
        cached = self.entries.get(key)
        if cached is not None:
            self.entries.move_to_end(key)
            return cached, True
        index = RootIndex(problem, root)
        self.entries[key] = index
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return index, False

    def clear(self) -> None:
        """Discard every index at the run boundary."""
        self.entries.clear()
        self.problem = None


def tail_budgets(seconds: float, with_lp: bool) -> tuple[float, float, float]:
    """Return common raw seconds, reserved P1 seconds and reserved LP seconds."""
    if seconds <= 0:
        raise ValueError("Positive inclusive budget required")
    tail = 0.05 * seconds
    lp = min(16.0, tail * (0.55 if seconds < 60 else 0.25)) if with_lp else 0.0
    return 0.95 * seconds, tail - lp, lp


class ProposalRouter:
    """Adapt a bounded I05 batch to one guided child per unchanged MOEA/D slot."""

    def __init__(
        self,
        deadline: float,
        clock: Callable[[], float] = perf_counter,
        *,
        generation_limit: float | None = None,
    ) -> None:
        self.deadline = deadline
        self.clock = clock
        self.generation_limit = generation_limit
        self.cache = RootIndexCache()
        self.cache_hits = 0
        self.cache_misses = 0
        self.hot_index_seconds = 0.0
        self.cold_index_seconds = 0.0
        self.pending: dict[int, Pending] = {}
        self.generated = 0
        self.cancelled = 0
        self.second = 0
        self.first: dict[int, tuple[Genotype, float, float | None]] = {}
        self.missed: set[int] = set()
        self.calls = 0
        self.total_seconds = 0.0

    def observe(self, subproblem: int, candidate: Candidate) -> None:
        """Keep a bracket only when the first point falls short in true evaluation."""
        first = self.first.pop(subproblem, None)
        if first is None:
            return
        genotype, bill, cap = first
        value = candidate.evaluation
        if candidate.genotype != genotype or (
            value.feasible and (cap is None or value.flow <= cap) and bill - value.bill >= 0.02
        ):
            if self.pending.pop(subproblem, None) is not None:
                self.cancelled += 1
            return
        self.missed.add(subproblem)

    def clear(self) -> None:
        """Cancel all bracket reservations when the structure phase ends."""
        self.cancelled += len(self.pending)
        self.pending.clear()
        self.first.clear()
        self.missed.clear()
        self.cache.clear()

    def __call__(
        self,
        population: list[Candidate],
        slot: int,
        weights: tuple[tuple[float, float], ...],
        gateway: EvaluationGateway,
        streams: RNGManager,
    ) -> Genotype | None:
        """Generate at most one validated MS/OS genotype for this slot."""
        started = self.clock()
        if started >= self.deadline:
            self.clear()
            return None
        self.calls += 1
        try:
            root = population[slot]
            pending = self.pending.pop(slot, None)
            if pending is not None:
                failed = slot in self.missed
                self.missed.discard(slot)
                self.first.pop(slot, None)
                if failed and root == pending.root and self.clock() < self.deadline:
                    child = materialize(pending.index, pending.group)
                    if self.clock() < self.deadline:
                        self.second += 1
                        return child
                    self.cancelled += 1
                    return None
                self.cancelled += 1
            if not root.evaluation.feasible:
                return None
            tight = weights[slot][0] >= 0.8
            cap = 1.05 * gateway.ideal[0] if tight and isfinite(gateway.ideal[0]) else None
            frame = Frame(weights[slot], gateway.ideal, maximum(population), cap=cap, tight=tight)
            tick = self.clock()
            index, hit = self.cache.lookup(gateway.problem, root)
            spent = self.clock() - tick
            if hit:
                self.cache_hits += 1
                self.hot_index_seconds += spent
            else:
                self.cache_misses += 1
                self.cold_index_seconds += spent
            allowance = self.generation_limit or GENERATION_LIMITS.get(
                len(gateway.problem.jobs), 0.12
            )
            batch = generate(
                index,
                frame,
                streams,
                mode="AB_tightB",
                deadline=min(self.deadline, started + allowance),
                clock=self.clock,
            )
            first = next((g for g in batch.groups if g.bracket == 0), None)
            if first is None or self.clock() >= self.deadline:
                return None
            genotype = materialize(index, first)
            if self.clock() >= self.deadline:
                return None
            self.generated += 1
            for group in batch.groups:
                if (
                    group.bracket
                    and group.k_star == len(first.moves)
                    and group.moves[: len(first.moves)] == first.moves
                ):
                    self.pending[slot] = Pending(root, index, group, genotype)
                    self.first[slot] = genotype, root.evaluation.bill, frame.cap
                    break
            return genotype
        finally:
            self.total_seconds += self.clock() - started


def _seed_archive(values: list[Candidate]) -> Archive:
    archive = Archive()
    # The caller supplies a certified archive snapshot. Moving immutable
    # members does not recompute or mix its provenance with this archive.
    archive.members = list(values)
    return archive


def extract_new_members(
    current: Sequence[Candidate], baseline: Sequence[Candidate]
) -> list[Candidate]:
    """Return members in ``current`` that are absent from ``baseline`` in linear time."""
    baseline_ids = {id(candidate) for candidate in baseline}
    novel = [candidate for candidate in current if id(candidate) not in baseline_ids]
    if not novel:
        return []
    by_objectives: dict[tuple[float, float], list[Candidate]] = {}
    for candidate in baseline:
        by_objectives.setdefault(candidate.evaluation.objectives, []).append(candidate)
    return [
        candidate
        for candidate in novel
        if candidate not in by_objectives.get(candidate.evaluation.objectives, ())
    ]


def merge_archive(certified: Sequence[Candidate], additions: Sequence[Candidate]) -> Archive:
    """Extend an already-certified nondominated snapshot with new candidates."""
    archive = _seed_archive(list(certified))
    for candidate in additions:
        archive.consider(candidate)
    return archive


def run_combined(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    budget: float,
    calibration: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[Candidate], list[Candidate], list[Candidate], list[Candidate]]:
    """Execute one budgeted comparison arm and return separate exact witness sets."""
    ledger, raw, p1, lp, tail, _ = _run_combined(problem, arm, seed, budget, calibration)
    return ledger, raw, p1, lp, tail


def run_combined_with_front(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    budget: float,
    calibration: dict[str, Any] | None = None,
    *,
    initialization_arm: str | None = None,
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
    """Execute one budgeted arm and return separate buckets plus the merged final front."""
    return _run_combined(
        problem,
        arm,
        seed,
        budget,
        calibration,
        initialization_arm=initialization_arm,
        max_generations=max_generations,
        progress_sink=progress_sink,
        capture=capture,
    )


def _run_combined(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    budget: float,
    calibration: dict[str, Any] | None = None,
    *,
    initialization_arm: str | None = None,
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
    if arm not in ARMS:
        raise ValueError(f"Unknown bridge arm: {arm}")
    is_npgls = arm == DEFAULT_V3_ARM
    if not is_npgls and (
        not isinstance(calibration, dict) or not {"rho", "h", "w_cutoff"} <= calibration.keys()
    ):
        raise ValueError("Supply an explicit frozen S4 calibration record")
    wall = perf_counter
    start = wall()
    end = start + budget
    shadow_enabled = is_npgls or arm.endswith("_lp")
    i05_enabled = is_npgls or "_I05_" in arm
    raw_budget, p1_budget, lp_budget = tail_budgets(budget, shadow_enabled)
    timing_end = min(end, start + raw_budget + p1_budget)
    p1_cutoff = timing_end - start
    raw_end = start + raw_budget
    raw_guard = PhaseGuard(raw_budget, start, wall)
    p1_guard = PhaseGuard(p1_cutoff, start, wall)
    active = ActiveClock(wall)
    config = arm_config(GS4_BASE_ARM, seed, raw_budget)
    if max_generations is not None:
        config = replace(config, generations=max_generations)
    if is_npgls:
        search = make_npgls_search(config)
    else:
        assert calibration is not None
        search = make_search(GS4_BASE_ARM, config, calibration)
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
        group_coexist=router is not None,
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
            initialization_arm=initialization_arm,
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
    lp = list(pulse.lp_archive.members) if pulse is not None else []
    pre_lp = merge_archive(timing_gateway.archive.members, lp)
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
        raw_ideal=raw_ideal,
        raw_rng_equal=True,
        raw_processed=processed,
        slots=slots,
        pulses=pulse.ledger if pulse is not None else [],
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
        )
        if router is not None
        else None,
    )
    if is_npgls:
        ledger.update(
            npgls=moead_rec.get("npgls", {}),
            moead_counts=moead_rec.get("counts", {}),
            lp_dual_updates=0,
            weights_sha256=None,
        )
    front = merge_archive(pre_lp.members, tail).members
    if capture is not None:
        search_any: Any = search
        q_table = asdict(search_any.table) if isinstance(search, QLearningSearch) else None
        capture.update(
            initialization=init_evidence,
            population=list(raw_result.population)
            if raw_result is not None
            else list(references["population"]),
            trace=raw_result.trace if raw_result is not None else [],
            counts=dict(raw_gateway.counts),
            component_seconds=dict(raw_gateway.seconds),
            q_table=q_table,
            local_search={
                "steps": search.steps,
                "polish": search.polish_steps,
                "moead": moead_rec,
            },
            config=config,
        )
    return ledger, raw, p1, lp, tail, front
