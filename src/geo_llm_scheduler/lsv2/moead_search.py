"""MOEA/D-structured variants of the S4-B2 local search (development screen arms).

All variants start from S4-B2 (no right shift during the search, terminal sweep
of the Archive front). Each option changes one MOEA/D-facing decision:

``ls_enabled=False``
    No LS trajectory at all; only the terminal sweep runs (control "no LS").
``terminal_ops``
    Timing-only operators (A7/A8) are removed from the Q pool by the caller and
    applied here, Archive-only, to every terminal front target after its right
    shift (heritability firewall P1).
``refine``
    ``flow_safe``/``weighted`` installs :class:`DecoderRefiner` on the gateway
    after initialization (P2a/P2b); ``weighted`` uses a weight class that the
    caller sets per MOEA/D subproblem and that LS sets per incumbent ray.
``seed_mode``
    ``duplicate`` (P3): seed from a population cluster of subproblems sharing one
    incumbent, scoring best-of-B by a cluster-end subproblem weight.
    ``region_yield`` (P4): five weight regions; LS goes to regions where its
    decayed Archive-insertion rate exceeds that of evolutionary offspring, with
    wider steps there (best-of-``wide_budget`` instead of the configured B; the
    Q state encodes remaining steps, so depth stays fixed). ``region_random`` is
    the random-region reference (uniform region, configured width). ``regions``
    sets the number of equal-width bins of the Flow weight of a front point's
    Tchebycheff ray (3: Flow end, balanced, Bill end). ``region_ratio`` keeps
    the same rates and widening rule but samples regions by comparative
    advantage, weight (LS_r + d) / (evo_r + d) with d = 5% of the largest rate,
    so LS still has a preferred region when evolution out-yields it everywhere
    (where ``region_yield`` falls back to near-uniform epsilon weights).
    ``region_bandit`` (N6) treats regions as arms of a rate bandit over LS time:
    each LS trajectory is charged to the region it was launched from, its cost is
    the LS seconds it used and its reward the in-frame HV gain of its Archive
    insertions; a region's rate is decayed reward over decayed cost (both decay
    with ``tau_seconds``, so an unvisited region keeps its last estimate).
    Untried present regions are launched first, then regions are sampled with
    weight rate + 5% of the largest rate. No widening; requires HV yields.
``random_point`` (R1) launches LS from a uniformly random Archive-front point.
    ``gp_field`` (G1), ``marginal_segments`` (E2) and ``gp_marginal`` (GE3) learn
    where a second of LS buys most HV (see :mod:`lsv2.seed_field`): each
    trajectory is charged to its launch point; G1 Thompson-samples a
    Gaussian-RBF field over (Flow ray weight, budget fraction); E2 fits equal
    weight segments with a shared diminishing-return slope in their recent LS
    seconds and launches the segment of highest marginal return; GE3
    Thompson-samples a field over (Flow ray weight, local recent LS investment).
``share_signal``
    ``average`` (default): the equimarginal share compares the LS and evolution
    average HV rates (N7). ``frontier`` (E2/GE3): it compares the learned
    marginal return of the best launch point with evolution, so where and how
    much LS follow the same marginal-value principle.
``share_mode``
    ``fixed`` (default): LS may use ``time_share`` of search time throughout.
    ``equimarginal`` (N7): the share follows the measured marginal value of LS
    time. LS and evolution each keep a decayed in-frame HV gain over their
    decayed seconds (``tau_seconds``); the current share is
    ``time_share * (LS rate / evolution rate) ** share_exponent`` clipped to
    ``share_bounds``, and the LS allowance integrates that share over the
    inclusive clock, so LS is front-loaded while it buys more HV per second
    than evolution and recedes when it buys less.
``static_wide``
    Region indices (of the ``regions`` equal Flow-weight bins) whose LS seeds
    always run with best-of-``wide_budget`` steps, whatever the yields (N9/N10:
    the control for the yield-triggered widening of ``region_yield`` and
    ``region_ratio``, which under HV yields widens most Flow-end trajectories).
    Only for seed modes without a widening rule of their own (``gap``,
    ``region_random``, ``region_bandit``).
``continuation``
    Trajectory length rule (LS investment control). ``fixed`` (default): exactly
    the configured ``trajectory_steps``. ``extend`` (X1): run the configured
    steps, then one more step while the previous step gained in-frame Archive HV,
    up to ``max_steps``. ``random_extend`` (X1R, matched reference): after the
    configured steps, extend with probability equal to the run's fraction of
    gaining LS steps so far, whatever the step gained (own stream
    ``lsv2:extend``). ``probe`` (X2): one step, then continue while the previous
    step gained, up to ``max_steps``. ``single`` (X2L): exactly one step.
    Extension steps never start inside the terminal share. The Q state of steps
    beyond the configured length is that of the last configured step.
``yield_measure``
    ``count`` (default): a yield event is one Archive insertion. ``hv``: it is
    the insertion's HV gain over the previous Archive in the current frozen
    frame, so equal-objective timing variants and negligible steps add nothing.
    A degenerate frame (a single-point front, zero range in an objective) has no
    defined HV scale; insertions measured in it gain 0.
``trace``
    Record-only instrumentation (no decision reads it): per ``trace_seconds`` bin
    of the inclusive clock and per ``TRACE_WBINS`` bin of the Flow ray weight,
    Archive insertions and their hypervolume gain in the current frozen frame,
    split by source (evolution, LS, terminal sweep, other), plus LS seed picks
    and widened picks; the yield arms also keep each bin's last decayed rates.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from random import Random
from time import perf_counter
from typing import Any, cast

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.lsv2.decoder_refine import DecoderRefiner, weight_class
from geo_llm_scheduler.lsv2.experience_control import (
    EXPERIENCE_MODES,
    N7V2_MODES,
    ExperienceConfig,
    N7WindowLedger,
    OnlineExperiencePolicy,
)
from geo_llm_scheduler.lsv2.frontier import FrozenFrame, gap_scores, nondominated
from geo_llm_scheduler.lsv2.search import Point, _with_diagnostics
from geo_llm_scheduler.lsv2.terminal_gates import POLICIES, TerminalGate
from geo_llm_scheduler.macrosearch.search import execute
from geo_llm_scheduler.moead.core import NormalizationContext, maximum
from geo_llm_scheduler.utils.numeric import EPS_RATIO
from geo_llm_scheduler.utils.rng import RNGManager

SEED_MODES = (
    "gap",
    "duplicate",
    "region_yield",
    "region_random",
    "region_ratio",
    "region_bandit",
    "random_point",
    "gp_field",
    "marginal_segments",
    "gp_marginal",
)
YIELD_MODES = ("region_yield", "region_ratio")
FIELD_MODES = ("gp_field", "marginal_segments", "gp_marginal")
HV_MODES = (*YIELD_MODES, "region_bandit", *FIELD_MODES)
SHARE_SIGNALS = ("average", "frontier")
FIELD_WARMUP = 10  # trajectories observed before a field drives the choice
FIELD_EPSILON = 0.05  # E2 uniform exploration among present segments
LOCAL_WIDTH = 0.08  # GE3 kernel width of the local investment in ray weight
LOCAL_SCALE = 5.0  # GE3 seconds: z = 1 - exp(-local investment / LOCAL_SCALE)
FIELD_GRID = 21  # record-only posterior snapshots on this many ray weights
REGION_MODES = ("region_yield", "region_random", "region_ratio", "region_bandit")
SHARE_MODES = ("fixed", "equimarginal", *EXPERIENCE_MODES, *N7V2_MODES)
EXPERIENCE_SHARE_MODES = EXPERIENCE_MODES
CONTINUATIONS = ("fixed", "extend", "random_extend", "probe", "single")
# A step "gains" when its in-frame Archive HV increment exceeds this (frame HV is O(1)).
GAIN_TOLERANCE = EPS_RATIO
SHARE_MIN_SECONDS = 5.0
YIELD_MEASURES = ("count", "hv")
TRACE_WBINS = 30
TRACE_FIELDS = (
    "evo",
    "ls",
    "terminal",
    "other",
    "evo_hv",
    "ls_hv",
    "terminal_hv",
    "other_hv",
    "seed",
    "wide",
)


@dataclass(frozen=True)
class MoeadOptions:
    """Declared MOEA/D-facing switches of one arm (defaults equal S4-B2)."""

    ls_enabled: bool = True
    terminal_ops: tuple[str, ...] = ()
    refine: str | None = None
    seed_mode: str = "gap"
    regions: int = 5
    tau_seconds: float = 120.0
    wide_budget: int = 6
    trace: bool = False
    trace_seconds: float = 30.0
    yield_measure: str = "count"
    share_mode: str = "fixed"
    share_bounds: tuple[float, float] = (0.05, 0.5)
    share_exponent: float = 0.5
    static_wide: tuple[int, ...] = ()
    share_signal: str = "average"
    continuation: str = "fixed"
    max_steps: int = 10
    terminal_gate: str | None = None
    decouple_guided: bool = False
    share_refresh_seconds: float = 2.0
    active_interval_accounting: bool = False

    def __post_init__(self) -> None:
        if self.terminal_gate is not None and self.terminal_gate not in POLICIES:
            raise ValueError("Unknown terminal gate")
        if self.continuation not in CONTINUATIONS:
            raise ValueError("Unknown trajectory continuation rule")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("Trajectory step cap must be a positive integer")
        if self.seed_mode not in SEED_MODES:
            raise ValueError("Unknown seed mode")
        if self.refine not in (None, "flow_safe", "weighted"):
            raise ValueError("Unknown refine mode")
        if not set(self.terminal_ops) <= {"A7", "A8"}:
            raise ValueError("Terminal operators must be timing-only A7/A8")
        if self.regions < 2 or self.tau_seconds <= 0 or self.wide_budget < 1:
            raise ValueError("Invalid region or depth settings")
        if self.trace_seconds <= 0:
            raise ValueError("Trace bins must be positive")
        if self.yield_measure not in YIELD_MEASURES:
            raise ValueError("Unknown yield measure")
        if self.yield_measure != "count" and self.seed_mode not in HV_MODES:
            raise ValueError("A yield measure needs a yield-driven seed mode")
        if self.seed_mode == "region_bandit" and self.yield_measure != "hv":
            raise ValueError("The region bandit is rewarded by HV gain")
        if self.share_mode in N7V2_MODES and not self.active_interval_accounting:
            raise ValueError("Window policies require active interval accounting")
        if self.active_interval_accounting and (
            self.share_mode not in ("equimarginal", *N7V2_MODES) or self.decouple_guided
        ):
            raise ValueError("Active N7 compares composite evolution against LS")
        if self.share_mode not in SHARE_MODES:
            raise ValueError("Unknown LS share mode")
        if self.share_refresh_seconds <= 0:
            raise ValueError("share_refresh_seconds must be positive")
        lo, hi = self.share_bounds
        if not 0 < lo < hi < 1 or self.share_exponent <= 0:
            raise ValueError("Invalid LS share bounds or exponent")
        if self.share_signal not in SHARE_SIGNALS:
            raise ValueError("Unknown LS share signal")
        if self.share_signal == "frontier" and (
            self.share_mode != "equimarginal"
            or self.seed_mode not in ("marginal_segments", "gp_marginal")
        ):
            raise ValueError("The frontier share signal needs a marginal launch model")
        if self.static_wide:
            if self.seed_mode not in ("gap", "region_random", "region_bandit"):
                raise ValueError("Static widening needs a seed mode without its own widening")
            if len(set(self.static_wide)) != len(self.static_wide) or not all(
                0 <= r < self.regions for r in self.static_wide
            ):
                raise ValueError("Static widening regions must be distinct region indices")


def degenerate(frame: FrozenFrame) -> bool:
    """True when an objective has (numerically) zero range in the frozen frame."""
    return any(
        frame.nadir[k] - frame.ideal[k] <= 1e-9 * max(1.0, abs(frame.nadir[k])) for k in range(2)
    )


class MoeadMixin:
    """Overrides the LSV2 research seams; mixed in front of the S4 search class."""

    moead: MoeadOptions
    interval_ledger: N7WindowLedger | None

    def moead_init(self, options: MoeadOptions) -> None:
        """Attach options and empty run-local state (no RNG is drawn here)."""
        self.moead = options
        self._ready = False
        self._rng: Random | None = None
        self._target_weight: tuple[float, float] | None = None
        self._base_config: object | None = None
        k = options.regions
        self._rate = dict(evo=[0.0] * k, ls=[0.0] * k)
        self._rate_time = dict(evo=0.0, ls=0.0)
        self._rate_clock: float | None = None
        self._rate_ls_seconds = 0.0
        self._last_insertions = 0
        self.moead_counts: dict[str, int] = {}
        self._last_wide = False
        self._clock_offset: float | None = None
        self._hv_frame: FrozenFrame | None = None
        self._hv_last = 0.0
        self._trace: dict[tuple[int, int, int], float] = {}
        self._trace_rates: dict[int, list[list[float]]] = {}
        self._trace_ls_seconds: dict[int, float] = {}
        self._bandit_gain = [0.0] * k
        self._bandit_time = [0.0] * k
        self._bandit_region: int | None = None
        self._bandit_clock: float | None = None
        self._bandit_mark = 0.0
        self._share: float | None = None
        self._allow = 0.0
        self._allow_clock: float | None = None
        self._mgain = dict(evo=0.0, ls=0.0)
        self._mtime = dict(evo=0.0, ls=0.0)
        self._mclock: float | None = None
        self._mmark = 0.0
        self._share_trace: dict[int, float] = {}
        self._field: Any = None
        self._scale: Any = None
        self._traj: dict[str, Any] | None = None
        self._launches: list[tuple[float, float, float]] = []
        self._launch_version = 0  # bumped when ``_launches`` gains or drops entries
        self._z_cache: tuple[Any, ...] | None = None  # GE3 kernel per (front, launch set)
        self._field_lams: list[float] = []
        self._field_obs: list[list[float]] = []
        self._field_trace: dict[int, Any] = {}
        self._extend_rng: Random | None = None
        self._cont_steps = 0
        self._cont_gains = 0
        # F3 seam: HV gain of the latest candidate (read by the guided-variation
        # recorder) and the optional recorder itself; neither affects any decision.
        self._last_gain = 0.0
        self.guided: Any = None
        self.terminal_gate = TerminalGate(options.terminal_gate) if options.terminal_gate else None
        # Decoupled 3-way accounting (ordinary / guided / ls) and experience share controller.
        self._tw_gain = dict(ordinary=0.0, guided=0.0, ls=0.0)
        self._tw_time = dict(ordinary=0.0, guided=0.0, ls=0.0)
        self._tw_guided_mark = 0.0
        self._tw_pending_gain = dict(ordinary=0.0, guided=0.0, ls=0.0)
        self._tw_pending_entries = dict(ordinary=0, guided=0, ls=0)
        self._share_exp: OnlineExperiencePolicy | None = None
        self._share_exp_rng: Random | None = None
        self._share_t0: float | None = None
        self._gateway_ref: EvaluationGateway | None = None
        self._gap_cache: tuple[int, float] = (-1, 0.5)

    def current_share(self) -> float:
        """Current target LS wall-clock share (for Stage-3 sequential conditioning)."""
        if self._share is not None:
            return self._share
        return float(cast(Any, self).config.time_share)

    def front_gap_metric(self) -> float:
        """Normalized front-gap tension in ``[0, 1]`` cached per Archive insertion count."""
        gateway = self._gateway_ref
        if gateway is None:
            return 0.5
        ins = gateway.archive.insertions
        if self._gap_cache[0] == ins:
            return self._gap_cache[1]
        val = self._member_gap(gateway.archive.members)
        self._gap_cache = (ins, val)
        return val

    @staticmethod
    def _member_gap(members: list[Candidate]) -> float:
        pts = list({m.evaluation.objectives for m in members})
        front = nondominated(pts)
        if len(front) < 2:
            val = 0.5
        else:
            frame = FrozenFrame.of(front)
            scores = gap_scores([frame.normalize(p) for p in front], 0.0)
            mean_g = sum(scores) / len(scores)
            ratio = max(scores) / max(mean_g, 1e-12) if mean_g > 0 else 1.0
            val = 1.0 - math.exp(-ratio / 3.0)
        return val

    def in_terminal(self) -> bool:
        """Whether the terminal (last-5%) sweep has started; its gains are not evolution's."""
        return bool(self.terminal_started is not None)  # type: ignore[attr-defined]

    def last_gain(self) -> float:
        """Frozen-frame HV gain of the most recent evaluated candidate (0 if none)."""
        return self._last_gain

    def _mcount(self, name: str, value: int = 1) -> None:
        self.moead_counts[name] = self.moead_counts.get(name, 0) + value

    # ---------------- per-call setup ----------------
    def _setup(self, population: list[Candidate], gateway: EvaluationGateway, streams: RNGManager):
        self._ready = True
        self._gateway_ref = gateway
        self._rng = streams.stream("lsv2:moead")
        if self.moead.continuation == "random_extend":
            self._extend_rng = streams.stream("lsv2:extend")
        if self.moead.share_mode in EXPERIENCE_SHARE_MODES:
            self._share_exp_rng = streams.stream("lsv2:exp_ctrl")
            lo, hi = self.moead.share_bounds
            base = cast(Any, self)
            self._share_exp = OnlineExperiencePolicy(
                ExperienceConfig(
                    mode=self.moead.share_mode,
                    lo=lo,
                    hi=hi,
                    warmup_value=min(hi, max(lo, base.config.time_share)),
                    warmup_seconds=SHARE_MIN_SECONDS,
                    tau_seconds=self.moead.tau_seconds,
                    refresh_seconds=self.moead.share_refresh_seconds,
                    condition_on_share=False,
                ),
                base.engine_config.seconds,
                front_gap_probe=self.front_gap_metric,
                aggregate_arm0=False,
            )
        self._last_insertions = gateway.archive.insertions
        if self.moead.refine is not None:
            flows = [c.evaluation.flow for c in population]
            bills = [c.evaluation.bill for c in population]
            scales = (
                max(max(flows) - min(flows), 1e-9 * max(1.0, max(flows))),
                max(max(bills) - min(bills), 1e-9 * max(1.0, max(bills))),
            )
            gateway.refine = DecoderRefiner(gateway.problem, self.moead.refine, scales)
            gateway.refine_class = 0
        if self.moead.seed_mode in HV_MODES or self.moead.trace or self.moead.share_mode != "fixed":
            previous = gateway.candidate_sink

            def sink(candidate: Candidate) -> None:
                self._on_candidate(candidate, gateway)
                if previous is not None:
                    previous(candidate)

            gateway.candidate_sink = sink

    def __call__(  # type: ignore[override]
        self,
        population: list[Candidate],
        gateway: EvaluationGateway,
        streams: RNGManager,
        budget_elapsed: Callable[[], float],
    ) -> None:
        """Install run-level seams once, then run S4-B2 LS or only its terminal sweep."""
        if not self._ready:
            self._setup(population, gateway, streams)
            if self.moead.active_interval_accounting:
                base = cast(Any, self)
                # Archive.consider replaces its member list on each insertion.
                # Keep the preceding list until its event has advanced all due windows.
                self._prior_members = gateway.archive.members
                self.interval_ledger = N7WindowLedger(
                    self.moead.share_mode,
                    streams.stream("lsv2:n7v2:matching"),
                    base.engine_config.seconds,
                    base.timer(),
                    budget_elapsed(),
                    lambda: self._member_gap(self._prior_members),
                )
                if self.guided is not None:
                    self.guided.ledger = self.interval_ledger
        if self.moead.trace or self.moead.seed_mode in FIELD_MODES:
            self._clock_offset = budget_elapsed() - self.timer()  # type: ignore[attr-defined]
        if self.moead.ls_enabled:
            super().__call__(population, gateway, streams, budget_elapsed)  # type: ignore[misc]
            return
        now = budget_elapsed()
        base = cast(Any, self)
        if base.search_start is None:
            base.search_start = now
        if base.terminal_share is not None and base._terminal_due(now):
            base._terminal_sweep(population, gateway, streams, budget_elapsed)

    # ---------------- X1/X2: LS investment control ----------------
    def _continue_trajectory(
        self, step: int, gain: float, limit: int, budget_elapsed: Callable[[], float]
    ) -> bool:
        """Apply the declared continuation rule after step ``step`` gained ``gain``."""
        mode = self.moead.continuation
        if mode == "fixed":
            return super()._continue_trajectory(step, gain, limit, budget_elapsed)  # type: ignore[misc]
        gained = gain > GAIN_TOLERANCE
        self._cont_steps += 1
        self._cont_gains += int(gained)
        if mode == "single":
            go, reason = False, "single"
        elif step + 1 < (1 if mode == "probe" else limit):
            go, reason = True, "configured"
        elif step + 1 >= self.moead.max_steps:
            go, reason = False, "cap"
        elif cast(Any, self)._terminal_due(budget_elapsed()):
            go, reason = False, "terminal"
        elif mode == "random_extend":
            assert self._extend_rng is not None
            go = self._extend_rng.random() < self._cont_gains / self._cont_steps
            reason = "random_extend" if go else "random_stop"
        else:
            go, reason = gained, ("gained" if gained else "no_gain")
        if step + 1 >= limit or mode == "probe":
            self._mcount("continue:" + reason)
        if not go:
            self._mcount(f"trajectory_length:{step + 1}")
        base = cast(Any, self)
        if base.retain_steps and base.steps:
            base.steps[-1].update(continued=go, continue_reason=reason, gained=gained)
        return go

    # ---------------- P1: terminal timing operators ----------------
    def _terminal_admit(
        self,
        problem: ProblemInstance,
        target: Candidate,
        name: str,
        peers: list[Candidate] | None = None,
    ) -> bool:
        return self.terminal_gate is None or self.terminal_gate.admit(problem, target, name, peers)

    def _terminal_extra(
        self,
        target: Candidate,
        front: list[Point],
        population: list[Candidate],
        gateway: EvaluationGateway,
        streams: RNGManager,
        budget_elapsed: Callable[[], float],
    ) -> None:
        """Apply A7/A8 Archive-only to one terminal target; entrants are swept later."""
        if not self.moead.terminal_ops:
            return
        problem = gateway.problem
        frame = FrozenFrame.of(front)
        current = _with_diagnostics(problem, target)
        for name in self.moead.terminal_ops:
            if self._deadline(budget_elapsed()):  # type: ignore[attr-defined]
                return
            if not self._terminal_admit(problem, current, name, gateway.archive.members):
                continue
            batch = self._propose(  # type: ignore[attr-defined]
                name, current, frame, streams.stream("lsv2:terminal:" + name), problem
            )
            self._mcount("terminal_calls:" + name)
            if not batch.proposals:
                continue
            context = NormalizationContext(gateway.ideal, maximum(population))
            before = gateway.archive.insertions
            execute(
                batch,
                current,
                self.config.budget,  # type: ignore[attr-defined]
                frame.weight_for(current.evaluation.objectives),
                context,
                gateway,
                "LSV2:TERMINAL_" + name,
            )
            self._mcount("terminal_entrants:" + name, gateway.archive.insertions - before)

    # ---------------- P2b: LS weight class ----------------
    def _before_execute(
        self, current: Candidate, frame: FrozenFrame, gateway: EvaluationGateway
    ) -> None:
        """LS decodes use the class of the incumbent's ray (or of the P3 target)."""
        if self.moead.refine == "weighted" and gateway.refine is not None:
            weight = self._execute_weight(frame, current)
            gateway.refine_class = weight_class(min(1.0, max(0.0, weight[1])))

    def _execute_weight(self, frame: FrozenFrame, current: Candidate) -> tuple[float, float]:
        if self._target_weight is not None:
            return self._target_weight
        return frame.weight_for(current.evaluation.objectives)

    # ---------------- P3/P4: seeds ----------------
    def _region_of(self, frame: FrozenFrame, point: Point) -> int:
        k = self.moead.regions
        return min(k - 1, int(k * frame.weight_for(point)[0]))

    def _gap_pick(self, frame: FrozenFrame, front: list[Point], allowed: list[int]) -> int:
        assert self._rng is not None and self.sampler is not None  # type: ignore[attr-defined]
        scores = gap_scores([frame.normalize(p) for p in front], self.config.end_bonus)  # type: ignore[attr-defined]
        sampler = self.sampler  # type: ignore[attr-defined]
        weights = [
            scores[i] * (sampler.discount ** sampler.failures.get(front[i], 0)) + 1e-12
            for i in allowed
        ]
        return allowed[self._rng.choices(range(len(allowed)), weights=weights)[0]]

    def _pick_index(self, frame: FrozenFrame, front: list[Point], population: list[Candidate]):
        self._target_weight = None
        self._last_wide = False
        mode = self.moead.seed_mode
        if mode == "duplicate":
            index = self._pick_duplicate(frame, front, population)
        elif mode == "random_point":
            assert self._rng is not None
            index = self._rng.randrange(len(front))
            self._mcount("random_point_seeds")
        elif mode in FIELD_MODES:
            index = self._pick_field(frame, front)
        elif mode in REGION_MODES:
            index = self._pick_region(frame, front)
        else:
            index = super()._pick_index(frame, front, population)  # type: ignore[misc]
        if self.moead.static_wide:
            self._apply_static_wide(frame, front[index])
        if self.moead.trace:
            self._trace_seed(frame, front[index])
        return index

    def _apply_static_wide(self, frame: FrozenFrame, seed: Point) -> None:
        """Best-of-``wide_budget`` steps for a seed in a ``static_wide`` region (N9/N10)."""
        base = cast(Any, self)
        if self._base_config is None:
            self._base_config = base.config
        wide = self._region_of(frame, seed) in self.moead.static_wide
        if wide:
            self._mcount("static_wide")
        self._last_wide = wide
        base.config = (
            replace(cast(Any, self._base_config), budget=self.moead.wide_budget)
            if wide
            else self._base_config
        )

    def _pick_duplicate(
        self, frame: FrozenFrame, front: list[Point], population: list[Candidate]
    ) -> int:
        assert self._rng is not None
        on_front = {p: i for i, p in enumerate(front)}
        clusters: dict[Point, list[int]] = {}
        for j, member in enumerate(population):
            point = member.evaluation.objectives
            if point in on_front:
                clusters.setdefault(point, []).append(j)
        shared = sorted((p, js) for p, js in clusters.items() if len(js) >= 2)
        if not shared:
            self._mcount("duplicate_fallback")
            return super()._pick_index(frame, front, population)  # type: ignore[misc]
        point, members = shared[
            self._rng.choices(range(len(shared)), weights=[len(js) for _, js in shared])[0]
        ]
        end = min(members) if self._rng.random() < 0.5 else max(members)
        self._target_weight = self.lambdas[end]  # type: ignore[attr-defined]
        self._mcount("duplicate_seeds")
        self._mcount("duplicate_cluster_size", len(members))
        return on_front[point]

    def _decay_to(self, now: float) -> None:
        if self._rate_clock is None:
            self._rate_clock = now
            self._rate_ls_seconds = self.ls_seconds  # type: ignore[attr-defined]
            return
        dt = max(0.0, now - self._rate_clock)
        ls_dt = max(0.0, self.ls_seconds - self._rate_ls_seconds)  # type: ignore[attr-defined]
        factor = math.exp(-dt / self.moead.tau_seconds)
        for source in ("evo", "ls"):
            self._rate[source] = [v * factor for v in self._rate[source]]
            self._rate_time[source] *= factor
        self._rate_time["ls"] += min(ls_dt, dt)
        self._rate_time["evo"] += max(0.0, dt - ls_dt)
        self._rate_clock, self._rate_ls_seconds = now, self.ls_seconds  # type: ignore[attr-defined]

    def _rates(self) -> tuple[list[float], list[float]]:
        evo_t, ls_t = self._rate_time["evo"], self._rate_time["ls"]
        evo = [c / evo_t if evo_t > 0 else 0.0 for c in self._rate["evo"]]
        ls = [c / ls_t if ls_t > 0 else 0.0 for c in self._rate["ls"]]
        return evo, ls

    def _on_candidate(self, candidate: Candidate, gateway: EvaluationGateway) -> None:
        """Attribute each Archive insertion to evolution or LS and to a weight region.

        The trace (when enabled) only records; the yield rates and every decision
        are the same with or without it.
        """
        self._last_gain = 0.0
        insertions = gateway.archive.insertions
        inserted = insertions > self._last_insertions
        self._last_insertions = insertions
        frame = self.frame  # type: ignore[attr-defined]
        if not inserted:
            return
        observed = cast(Any, self).timer() if self.interval_ledger is not None else 0.0
        if frame is None:
            if self.interval_ledger is not None:
                self.interval_ledger.insertion(observed, 0.0, False, True)
                self._prior_members = gateway.archive.members
            return
        terminal = self.terminal_started is not None  # type: ignore[attr-defined]
        origin = candidate.origin
        source: str | None
        if origin == "structural":
            source = "evo"
        elif origin.startswith("LSV2:") and "RIGHTSHIFT" not in origin:
            source = "ls"
        else:
            source = None
        yield_mode = self.moead.seed_mode in YIELD_MODES
        bandit = self.moead.seed_mode == "region_bandit"
        hv_yield = (yield_mode or bandit) and self.moead.yield_measure == "hv"
        adaptive_share = self.moead.share_mode != "fixed"
        reset = self.interval_ledger is not None and self._hv_frame is not frame
        gain = (
            self._insertion_gain(frame, candidate, gateway)
            if self.moead.trace or hv_yield or adaptive_share
            else 0.0
        )
        self._last_gain = gain
        if self.moead.trace:
            label = "terminal" if terminal else (source or "other")
            self._trace_insertion(frame, candidate, label, gain)
        if self.interval_ledger is not None:
            if not terminal:
                self.interval_ledger.insertion(observed, gain, reset, self._hv_frame is None)
            self._prior_members = gateway.archive.members
        elif adaptive_share and not terminal and source is not None:
            self._share_accrue(self.timer())  # type: ignore[attr-defined]
            self._mgain[source] += gain
            if self.moead.decouple_guided or self._share_exp is not None:
                if source == "ls":
                    bucket = "ls"
                elif self.guided is not None and getattr(self.guided, "in_guided_eval", False):
                    bucket = "guided"
                else:
                    bucket = "ordinary"
                self._tw_gain[bucket] += gain
                self._tw_pending_gain[bucket] += gain
                self._tw_pending_entries[bucket] += 1
        if self.moead.seed_mode in FIELD_MODES:
            if not terminal and source == "ls" and self._traj is not None:
                self._traj["gain"] += gain
            return
        if bandit:
            if not terminal and source == "ls" and self._bandit_region is not None:
                self._bandit_accrue(self.timer())  # type: ignore[attr-defined]
                self._bandit_gain[self._bandit_region] += gain
            return
        if terminal or source is None or not yield_mode:
            return
        self._decay_to(self.timer())  # type: ignore[attr-defined]
        region = self._region_of(frame, candidate.evaluation.objectives)
        self._rate[source][region] += gain if hv_yield else 1.0

    # ---------------- record-only trace ----------------
    def _trace_time(self) -> int:
        now = self.timer() + (self._clock_offset or 0.0)  # type: ignore[attr-defined]
        return max(0, int(now // self.moead.trace_seconds))

    def _trace_add(self, t: int, w: int, field: str, value: float) -> None:
        key = (t, w, TRACE_FIELDS.index(field))
        self._trace[key] = self._trace.get(key, 0.0) + value

    @staticmethod
    def _wbin(frame: FrozenFrame, point: Point) -> int:
        return min(TRACE_WBINS - 1, int(TRACE_WBINS * frame.weight_for(point)[0]))

    def _insertion_gain(
        self, frame: FrozenFrame, candidate: Candidate, gateway: EvaluationGateway
    ) -> float:
        """HV gain of one insertion over the previous Archive in this frozen frame.

        The first insertion seen in a new frame is charged its exclusive
        contribution (the Archive before it is no longer available); an
        insertion whose objectives already exist in the Archive gains nothing.
        """
        points = [m.evaluation.objectives for m in gateway.archive.members]
        if degenerate(frame):
            self._hv_frame, self._hv_last = None, 0.0
            self._mcount("degenerate_frame_insertions")
            return 0.0
        hv = frame.hv(points)
        if self._hv_frame is frame:
            gain = hv - self._hv_last
        else:
            point = candidate.evaluation.objectives
            rest = [p for p in points if p != point]
            gain = hv - frame.hv(rest) if len(rest) == len(points) - 1 else 0.0
            self._mcount("trace_frame_resets")
        self._hv_frame, self._hv_last = frame, hv
        return max(0.0, gain)

    def _trace_insertion(
        self, frame: FrozenFrame, candidate: Candidate, label: str, gain: float
    ) -> None:
        """Record one insertion and its HV gain in its time and ray-weight bin."""
        t = self._trace_time()
        w = self._wbin(frame, candidate.evaluation.objectives)
        self._trace_add(t, w, label, 1.0)
        self._trace_add(t, w, label + "_hv", gain)
        self._trace_ls_seconds[t] = self.ls_seconds  # type: ignore[attr-defined]

    def _trace_seed(self, frame: FrozenFrame, point: Point) -> None:
        t = self._trace_time()
        w = self._wbin(frame, point)
        self._trace_add(t, w, "seed", 1.0)
        if self._last_wide:
            self._trace_add(t, w, "wide", 1.0)
        if self.moead.seed_mode in YIELD_MODES:
            evo, ls = self._rates()
            self._trace_rates[t] = [list(evo), list(ls)]
        elif self.moead.seed_mode == "region_bandit":
            self._trace_rates[t] = [list(self._bandit_time), self._bandit_rates()]
        self._trace_ls_seconds[t] = self.ls_seconds  # type: ignore[attr-defined]

    def trace_record(self) -> dict:
        """JSON-ready sparse trace: ``cells`` rows are [time bin, weight bin, field, value]."""
        return dict(
            seconds=self.moead.trace_seconds,
            wbins=TRACE_WBINS,
            fields=list(TRACE_FIELDS),
            cells=[[t, w, f, v] for (t, w, f), v in sorted(self._trace.items())],
            rates={str(t): r for t, r in sorted(self._trace_rates.items())},
            ls_seconds={str(t): v for t, v in sorted(self._trace_ls_seconds.items())},
        )

    def _pick_region(self, frame: FrozenFrame, front: list[Point]) -> int:
        assert self._rng is not None
        base = cast(Any, self)
        if self._base_config is None:
            self._base_config = base.config
        wide = False
        regions: dict[int, list[int]] = {}
        for i, p in enumerate(front):
            regions.setdefault(self._region_of(frame, p), []).append(i)
        present = sorted(regions)
        if self.moead.seed_mode == "region_random":
            region = present[self._rng.randrange(len(present))]
        elif self.moead.seed_mode == "region_bandit":
            region = self._bandit_pick(present)
        else:
            self._decay_to(self.timer())  # type: ignore[attr-defined]
            evo, ls = self._rates()
            top = max([*evo, *ls, 0.0])
            eps = 0.05 * top if top > 0 else 1.0
            if self.moead.seed_mode == "region_ratio":
                weights = [(ls[r] + eps) / (evo[r] + eps) for r in present]
            else:
                weights = [max(0.0, ls[r] - evo[r]) + eps for r in present]
            region = present[self._rng.choices(range(len(present)), weights=weights)[0]]
            if ls[region] > evo[region]:
                wide = True
                self._mcount("region_wide")
        self._last_wide = wide
        base.config = (
            replace(cast(Any, self._base_config), budget=self.moead.wide_budget)
            if wide
            else self._base_config
        )
        self._mcount(f"region_seed:{region}")
        return self._gap_pick(frame, front, regions[region])

    # ---------------- N7: equimarginal & experience-driven LS share ----------------
    def _share_accrue(self, now: float) -> None:
        """Decay sources' HV gains and seconds to ``now``; add elapsed LS, guided and ordinary time."""
        if self.interval_ledger is not None:
            ledger = self.interval_ledger
            ledger.settle(now)
            if self.moead.share_mode == "equimarginal":
                sec, gain = ledger.formula_rates(now)
                self._mtime.update(evo=sec[0] + sec[1], ls=sec[2])
                self._mgain.update(evo=gain[0] + gain[1], ls=gain[2])
            return
        ls_now = self.ls_seconds  # type: ignore[attr-defined]
        guided_now = (
            float(getattr(self.guided, "guided_seconds_total", 0.0))
            if self.guided is not None
            else 0.0
        )
        if self._mclock is None:
            self._mclock, self._mmark, self._tw_guided_mark = now, ls_now, guided_now
            self._share_t0 = now
            return
        dt = max(0.0, now - self._mclock)
        ls_dt = min(dt, max(0.0, ls_now - self._mmark))
        factor = math.exp(-dt / self.moead.tau_seconds)
        for source in ("evo", "ls"):
            self._mgain[source] *= factor
            self._mtime[source] *= factor
        self._mtime["ls"] += ls_dt
        self._mtime["evo"] += dt - ls_dt
        if self.moead.decouple_guided or self._share_exp is not None:
            rem = max(0.0, dt - ls_dt)
            guided_dt = min(rem, max(0.0, guided_now - self._tw_guided_mark))
            ord_dt = max(0.0, rem - guided_dt)
            for bucket in ("ordinary", "guided", "ls"):
                self._tw_gain[bucket] *= factor
                self._tw_time[bucket] *= factor
            self._tw_time["ls"] += ls_dt
            self._tw_time["guided"] += guided_dt
            self._tw_time["ordinary"] += ord_dt
            if self._share_exp is not None:
                elapsed = max(0.0, now - (self._share_t0 or now))
                if ls_dt > 0.0:
                    self._share_exp.observe(
                        1,
                        ls_dt,
                        self._tw_pending_gain["ls"],
                        self._tw_pending_entries["ls"],
                        elapsed,
                    )
                    self._tw_pending_gain["ls"] = 0.0
                    self._tw_pending_entries["ls"] = 0
                if ord_dt > 0.0:
                    self._share_exp.observe(
                        0,
                        ord_dt,
                        self._tw_pending_gain["ordinary"],
                        self._tw_pending_entries["ordinary"],
                        elapsed,
                    )
                    self._tw_pending_gain["ordinary"] = 0.0
                    self._tw_pending_entries["ordinary"] = 0
                if guided_dt > 0.0:
                    self._tw_pending_gain["guided"] = 0.0
                    self._tw_pending_entries["guided"] = 0
        self._mclock, self._mmark, self._tw_guided_mark = now, ls_now, guided_now

    def _target_share(self) -> float:
        """Equimarginal or experience-driven target LS wall-clock share within ``share_bounds``."""
        base = cast(Any, self).config.time_share
        lo, hi = self.moead.share_bounds
        now = self.timer()  # type: ignore[attr-defined]
        self._share_accrue(now)
        if self.interval_ledger is not None and self.moead.share_mode in N7V2_MODES:
            return self.interval_ledger.action
        if self._share_exp is not None:
            assert self._share_exp_rng is not None
            elapsed = max(0.0, now - (self._share_t0 or now))
            val, _, _ = self._share_exp.value(elapsed, self._share_exp_rng)
            return min(hi, max(lo, val))
        if self.moead.decouple_guided:
            if min(self._tw_time["ordinary"], self._tw_time["ls"]) < SHARE_MIN_SECONDS:
                return min(hi, max(lo, base))
            ls_rate = self._tw_gain["ls"] / self._tw_time["ls"]
            evo_rate = self._tw_gain["ordinary"] / self._tw_time["ordinary"]
        else:
            if min(self._mtime.values()) < SHARE_MIN_SECONDS:
                return min(hi, max(lo, base))
            ls_rate = self._mgain["ls"] / self._mtime["ls"]
            evo_rate = self._mgain["evo"] / self._mtime["evo"]
        if self.moead.share_signal == "frontier":
            frontier = self._frontier_rate()
            if frontier is not None:
                ls_rate = frontier
        if evo_rate <= 0:
            return hi if ls_rate > 0 else min(hi, max(lo, base))
        return min(hi, max(lo, base * (ls_rate / evo_rate) ** self.moead.share_exponent))

    def _ls_allowance(self, now: float) -> float:
        """Fixed share (reference) or the integral of the equimarginal share."""
        if self.moead.share_mode == "fixed":
            return super()._ls_allowance(now)  # type: ignore[misc]
        base = cast(Any, self)
        if self._allow_clock is None:
            self._allow_clock = base.search_start
            self._share = base.config.time_share
        assert self._share is not None and self._allow_clock is not None
        ledger = self.interval_ledger
        if ledger is not None and self.moead.share_mode in N7V2_MODES:
            started = perf_counter()
            previous_cost = ledger.controller_seconds
            tick = base.timer()
            wall = ledger.stopped if ledger.stopped is not None else tick
            ledger.settle(wall)
            self._allow = ledger.allowance + ledger.action * (
                wall - (ledger.boundary - ledger.window_seconds)
            )
            self._allow_clock = now
            self._share = ledger.action
            if self.moead.trace:
                self._share_trace[self._trace_time()] = self._share
            ledger.controller_seconds = previous_cost + (perf_counter() - started)
            return self._allow
        self._allow += self._share * max(0.0, now - self._allow_clock)
        self._allow_clock = now
        self._share = self._target_share()
        if self.moead.trace:
            self._share_trace[self._trace_time()] = self._share
        return self._allow

    # ---------------- G1/E2/GE3: learned launch-point models ----------------
    def _budget_fraction(self) -> float:
        """Inclusive budget clock as a fraction of the run's seconds (0 if unbounded)."""
        seconds = cast(Any, self).engine_config.seconds
        now = self.timer() + (self._clock_offset or 0.0)  # type: ignore[attr-defined]
        return min(1.0, max(0.0, now / seconds)) if seconds else 0.0

    def _field_model(self) -> Any:
        """Create the launch model on first use (numpy is only needed by these arms)."""
        if self._field is None:
            from geo_llm_scheduler.lsv2 import seed_field

            self._scale = seed_field.RateScale()
            if self.moead.seed_mode == "marginal_segments":
                self._field = seed_field.DiminishingSegments(
                    self.moead.regions, self.moead.tau_seconds
                )
            else:
                self._field = seed_field.RBFField(tau=2 * self.moead.tau_seconds)
        return self._field

    def _local_z(self, lam: float, now: float) -> float:
        """GE3 input: recent LS seconds launched near ``lam``, squashed to ``[0, 1)``."""
        from geo_llm_scheduler.lsv2.seed_field import local_investment

        tau = self.moead.tau_seconds
        kept = [(x, c, at) for x, c, at in self._launches if now - at < 8 * tau]
        if len(kept) != len(self._launches):
            self._launches = kept
            self._launch_version += 1
        recent = [(x, c * math.exp(-(now - at) / tau)) for x, c, at in self._launches]
        return 1.0 - math.exp(-local_investment(recent, lam, LOCAL_WIDTH) / LOCAL_SCALE)

    def _local_zs(self, lams: list[float], now: float) -> list[float]:
        """``[_local_z(lam, now) for lam in lams]`` in one pass (reference: ``_local_z``).

        The share controller asks for the frontier rate at every LS allowance
        check, while the front and the launch set change only when a trajectory
        closes. The ``lams x launches`` kernel is therefore cached per (front,
        launch set) and each call only re-weights the launches by their age.
        Values equal the reference up to summation rounding.
        """
        import numpy as np

        from geo_llm_scheduler.lsv2.seed_field import investment_kernel

        tau = self.moead.tau_seconds
        # Launches are appended in time order, so only the oldest can have aged out;
        # the window mask below keeps the reference semantics for any order.
        if self._launches and now - self._launches[0][2] >= 8 * tau:
            self._launches = [(x, c, at) for x, c, at in self._launches if now - at < 8 * tau]
            self._launch_version += 1
        kept = self._launches
        if not kept:
            return [0.0] * len(lams)
        key = (tuple(lams), self._launch_version)
        if self._z_cache is None or self._z_cache[0] != key:
            xs, cs, ats = (np.asarray(v, dtype=float) for v in zip(*kept, strict=True))
            self._z_cache = (key, investment_kernel(lams, xs, LOCAL_WIDTH), cs, ats)
        _, kernel, cs, ats = self._z_cache
        age = now - ats
        invest = kernel @ np.where(age < 8 * tau, cs * np.exp(-age / tau), 0.0)
        return [1.0 - math.exp(-float(v) / LOCAL_SCALE) for v in invest]

    def _close_trajectory(self, now: float) -> None:
        """Charge the finished trajectory's HV gain and LS seconds to its launch point."""
        traj, self._traj = self._traj, None
        if traj is None:
            return
        cost = self.ls_seconds - traj["ls_mark"]  # type: ignore[attr-defined]
        if cost <= 0:
            return
        rate = traj["gain"] / cost
        self._scale.observe(rate)
        model = self._field
        if self.moead.seed_mode == "marginal_segments":
            model.charge(traj["seg"], cost, now)
            floor = 0.05 * self._scale.current()
            model.observe(traj["seg"], traj["invested"], math.log(rate + floor), now)
        else:
            model.update(traj["point"], self._scale.to_y(rate), now)
            if self.moead.seed_mode == "gp_marginal":
                self._launches.append((traj["lam"], cost, now))
                self._launch_version += 1
        self._mcount("field_observations")
        if self.moead.trace and len(self._field_obs) < 6000:
            self._field_obs.append([round(traj["lam"], 4), round(traj["t"], 4), rate])

    def _field_inputs(self, lams: list[float], t: float, now: float) -> list[tuple[float, float]]:
        if self.moead.seed_mode == "gp_field":
            return [(lam, t) for lam in lams]
        return list(zip(lams, self._local_zs(lams, now), strict=True))

    def _pick_field(self, frame: FrozenFrame, front: list[Point]) -> int:
        """Close the previous trajectory's account and choose the next launch point."""
        assert self._rng is not None
        now = self.timer()  # type: ignore[attr-defined]
        model = self._field_model()
        self._close_trajectory(now)
        lams = [frame.weight_for(p)[0] for p in front]
        self._field_lams = lams
        t = self._budget_fraction()
        state: dict[str, Any] = {}
        if self.moead.seed_mode == "marginal_segments":
            model.decay(now)
            segs = [model.segment(lam) for lam in lams]
            present = sorted(set(segs))
            untried = [g for g in present if model.counts[g] == 0]
            if untried or self._rng.random() < FIELD_EPSILON:
                pool = untried or present
                seg = pool[self._rng.randrange(len(pool))]
                self._mcount("field_explore")
            else:
                marg = model.marginals(0.05 * self._scale.current())
                best = max(marg[g] for g in present)
                ties = [g for g in present if marg[g] >= best]
                seg = ties[self._rng.randrange(len(ties))]
            index = self._gap_pick(frame, front, [i for i, g in enumerate(segs) if g == seg])
            state = dict(seg=seg, invested=model.invested[seg])
            second = 0.0
        else:
            inputs = self._field_inputs(lams, t, now)
            if model.observations < FIELD_WARMUP:
                index = self._rng.randrange(len(front))
                self._mcount("field_explore")
            else:
                values = model.sample(inputs, self._rng)
                best = max(values)
                ties = [i for i, v in enumerate(values) if v >= best]
                index = ties[self._rng.randrange(len(ties))]
            second = inputs[index][1]
        lam = lams[index]
        self._traj = dict(
            lam=lam,
            t=t,
            point=(lam, second),
            gain=0.0,
            ls_mark=self.ls_seconds,  # type: ignore[attr-defined]
            **state,
        )
        if self.moead.trace:
            self._field_snapshot(now, t)
        return index

    def _frontier_rate(self) -> float | None:
        """Learned marginal LS return (HV per LS second) at the best launch point now."""
        model = self._field
        if model is None or not self._field_lams:
            return None
        now = self.timer()  # type: ignore[attr-defined]
        if self.moead.seed_mode == "marginal_segments":
            if sum(model.counts) < FIELD_WARMUP:
                return None
            model.decay(now)
            present = sorted({model.segment(lam) for lam in self._field_lams})
            marg = model.marginals(0.05 * self._scale.current())
            return max(marg[g] for g in present)
        if model.observations < FIELD_WARMUP:
            return None
        inputs = self._field_inputs(self._field_lams, self._budget_fraction(), now)
        mean = model.mean(inputs)  # no covariance needed; weights cached between updates
        return float(self._scale.to_rate(float(max(mean))))

    def _field_snapshot(self, now: float, t: float) -> None:
        """Record-only: one posterior (or segment fit) snapshot per trace time bin."""
        tb = self._trace_time()
        model = self._field
        if tb in self._field_trace or model is None:
            return
        grid = [i / (FIELD_GRID - 1) for i in range(FIELD_GRID)]
        if self.moead.seed_mode == "marginal_segments":
            a, b = model.fit()
            self._field_trace[tb] = dict(
                a=[round(v, 5) for v in a],
                b=round(b, 6),
                invested=[round(v, 4) for v in model.invested],
            )
            return
        if model.observations < FIELD_WARMUP:
            return
        inputs = self._field_inputs(grid, t, now)
        mean, sd = model.posterior(inputs)
        self._field_trace[tb] = dict(
            t=round(t, 4),
            second=[round(x[1], 4) for x in inputs],
            mean=[round(float(v), 5) for v in mean],
            sd=[round(float(v), 5) for v in sd],
        )

    def field_record(self) -> dict:
        """JSON-ready launch-model summary (snapshots and observations only with the trace)."""
        model = self._field
        out: dict[str, Any] = dict(
            mode=self.moead.seed_mode,
            observations=self.moead_counts.get("field_observations", 0),
            scale=None if self._scale is None else self._scale.current(),
        )
        if model is None:
            return out
        if self.moead.seed_mode == "marginal_segments":
            a, b = model.fit()
            out.update(
                intercepts=a, slope=b, invested=list(model.invested), counts=list(model.counts)
            )
        elif self.moead.seed_mode == "gp_field" and model.observations >= FIELD_WARMUP:
            grid = [i / (FIELD_GRID - 1) for i in range(FIELD_GRID)]
            times = [i / 10 for i in range(11)]
            mean, sd = model.posterior([(lam, tt) for tt in times for lam in grid])
            out.update(
                grid_lambda=grid,
                grid_t=times,
                mean=[round(float(v), 5) for v in mean],
                sd=[round(float(v), 5) for v in sd],
            )
        if self.moead.trace:
            out.update(
                snapshots={str(k): v for k, v in sorted(self._field_trace.items())},
                trajectories=self._field_obs,
            )
        return out

    # ---------------- N6: region rate bandit ----------------
    def _bandit_accrue(self, now: float) -> None:
        """Decay rewards and costs to ``now``; charge LS seconds since the last
        accrual to the region of the trajectory in progress."""
        ls_now = self.ls_seconds  # type: ignore[attr-defined]
        if self._bandit_clock is None:
            self._bandit_clock, self._bandit_mark = now, ls_now
            return
        factor = math.exp(-max(0.0, now - self._bandit_clock) / self.moead.tau_seconds)
        self._bandit_gain = [v * factor for v in self._bandit_gain]
        self._bandit_time = [v * factor for v in self._bandit_time]
        if self._bandit_region is not None:
            self._bandit_time[self._bandit_region] += max(0.0, ls_now - self._bandit_mark)
        self._bandit_clock, self._bandit_mark = now, ls_now

    def _bandit_rates(self) -> list[float]:
        """Decayed HV gain per decayed LS second of each region (0 before any use)."""
        return [g / t if t > 0 else 0.0 for g, t in zip(self._bandit_gain, self._bandit_time)]

    def _bandit_pick(self, present: list[int]) -> int:
        """Close the previous trajectory's account and choose the next launch region."""
        assert self._rng is not None
        self._bandit_accrue(self.timer())  # type: ignore[attr-defined]
        untried = [r for r in present if self._bandit_time[r] <= 0.0]
        if untried:
            region = untried[self._rng.randrange(len(untried))]
            self._mcount("bandit_explore")
        else:
            rates = self._bandit_rates()
            top = max(rates[r] for r in present)
            eps = 0.05 * top if top > 0 else 1.0
            weights = [rates[r] + eps for r in present]
            region = present[self._rng.choices(range(len(present)), weights=weights)[0]]
        self._bandit_region = region
        return region

    def moead_summary(self) -> dict:
        """JSON-ready options, counters and final decayed rates (plus the trace if on)."""
        evo, ls = self._rates()
        options = dict(
            ls_enabled=self.moead.ls_enabled,
            terminal_ops=list(self.moead.terminal_ops),
            refine=self.moead.refine,
            seed_mode=self.moead.seed_mode,
            regions=self.moead.regions,
            tau_seconds=self.moead.tau_seconds,
            wide_budget=self.moead.wide_budget,
        )
        out = dict(
            options=options, counts=dict(self.moead_counts), final_rates=dict(evo=evo, ls=ls)
        )
        if self.moead.yield_measure != "count":
            options.update(yield_measure=self.moead.yield_measure)
        if self.moead.static_wide:
            options.update(static_wide=list(self.moead.static_wide))
        if self.moead.share_signal != "average":
            options.update(share_signal=self.moead.share_signal)
        if self.moead.seed_mode in FIELD_MODES:
            out["field"] = self.field_record()
        if self.moead.continuation != "fixed":
            options.update(continuation=self.moead.continuation, max_steps=self.moead.max_steps)
            out["continuation"] = dict(steps=self._cont_steps, gaining_steps=self._cont_gains)
        if self.moead.share_mode != "fixed":
            options.update(
                share_mode=self.moead.share_mode,
                share_bounds=list(self.moead.share_bounds),
                share_exponent=self.moead.share_exponent,
            )
            if self.moead.decouple_guided:
                options.update(decouple_guided=True)
            if self.moead.share_mode in EXPERIENCE_SHARE_MODES:
                options.update(share_refresh_seconds=self.moead.share_refresh_seconds)
            share_out: dict[str, Any] = dict(
                final=self._share,
                allowance=self._allow,
                gain=dict(self._mgain),
                seconds=dict(self._mtime),
                trace={str(t): v for t, v in sorted(self._share_trace.items())},
            )
            if self.moead.decouple_guided or self._share_exp is not None:
                share_out["three_way"] = dict(
                    gain=dict(self._tw_gain),
                    seconds=dict(self._tw_time),
                )
            if self._share_exp is not None:
                share_out["experience"] = self._share_exp.summary()
            if self.interval_ledger is not None:
                options.update(active_interval_accounting=True)
                share_out["interval_ledger"] = dict(
                    zip(("ordinary", "guided", "ls"), self.interval_ledger.seconds, strict=True)
                )
                info = self.interval_ledger.summary()
                if self.moead.share_mode in N7V2_MODES:
                    share_out["experience"] = info
                    # These two legacy fields represent the complete active ledger in v2.
                    gain = self.interval_ledger.total_gain
                    share_out["gain"] = dict(evo=gain[0] + gain[1], ls=gain[2])
                    sec = self.interval_ledger.seconds
                    share_out["seconds"] = dict(evo=sec[0] + sec[1], ls=sec[2])
                else:
                    share_out["windows"] = info
            out["share"] = share_out
        if self.moead.seed_mode == "region_bandit":
            out["bandit"] = dict(
                gain=list(self._bandit_gain),
                time=list(self._bandit_time),
                rates=self._bandit_rates(),
            )
        if self.moead.trace:
            options.update(trace=True, trace_seconds=self.moead.trace_seconds)
            out["trace"] = self.trace_record()
        if self.guided is not None:
            out["f3"] = self.guided.summary()
        if self.terminal_gate is not None:
            out["terminal_gate"] = dict(
                policy=self.moead.terminal_gate, counts=dict(self.terminal_gate.counts)
            )
        return out


def with_moead(search: object, options: MoeadOptions) -> MoeadMixin:
    """Re-class an S4 search instance to its MOEA/D-structured variant in place."""
    base = type(search)
    variant = type("Moead" + base.__name__, (MoeadMixin, base), {})
    search.__class__ = variant
    assert isinstance(search, MoeadMixin)
    search.moead_init(options)
    return search


__all__ = [
    "CONTINUATIONS",
    "EXPERIENCE_SHARE_MODES",
    "GAIN_TOLERANCE",
    "HV_MODES",
    "REGION_MODES",
    "FIELD_MODES",
    "SEED_MODES",
    "SHARE_MODES",
    "SHARE_SIGNALS",
    "YIELD_MEASURES",
    "YIELD_MODES",
    "TRACE_FIELDS",
    "TRACE_WBINS",
    "MoeadMixin",
    "degenerate",
    "MoeadOptions",
    "with_moead",
]
