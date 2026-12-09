"""Cost-aware macro proposals for the opt-in Pure-MS research arm."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from geo_llm_scheduler.neural_timing.curve_union import SkeletonCurve
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.spatial_moves import Mutation, Pair, SpatialDomain, apply_moves


@dataclass(frozen=True)
class SpatialProposal:
    """Parent, selected action family and any generated machine assignment."""

    parent: SkeletonCurve
    family: str
    mutation: Mutation | None
    empty: tuple[str, ...] = ()
    receiver: int | None = None
    template: int | None = None
    receivers: tuple[int, ...] = ()
    secondary_parent: MS | None = None
    parent_point_origin: str | None = None
    descent: bool = False


class SpatialProposer(Protocol):
    """A space-level policy chooses from already evaluated parent skeletons."""

    def __call__(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        draws: int,
        rng: random.Random,
        macro_rng: random.Random,
    ) -> SpatialProposal: ...


@dataclass(frozen=True)
class RegionTransfer:
    """Sparse proposal policy with cross-wave regional reconstruction."""

    interval: int = 32

    def __post_init__(self) -> None:
        if self.interval < 2:
            raise ValueError("Macro interval must leave room for micro proposals")

    def __call__(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        draws: int,
        rng: random.Random,
        macro_rng: random.Random,
    ) -> SpatialProposal:
        """Spend one slot per interval on a macro and otherwise use the frozen micro path."""
        if draws % self.interval:
            parent = members[rng.randrange(len(members))]
            move, empty = domain.propose(parent.ms, rng)
            return SpatialProposal(parent, "micro", move, empty)
        phase = (draws // self.interval) % 6
        return self.macro(domain, members, MacroAction(phase), macro_rng)

    def macro(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        action: MacroAction,
        macro_rng: random.Random,
    ) -> SpatialProposal:
        """Materialize a shared macro action with an optional exact receiver choice."""
        phase = action.phase
        order = sorted(members, key=lambda c: (min(b for _, b in c.points), c.ms))
        parent = (
            order[0]
            if phase in (0, 1, 2, 4)
            else macro_rng.choice(order[: max(1, len(order) // 2)])
        )
        op = "regional_evacuation" if phase == 5 else "regional_concentration"
        moves = self._transfer(domain, parent, macro_rng, phase, action.receiver)
        receiver = domain.regions[next(iter(moves.values()))[0]] if moves else None
        return SpatialProposal(
            parent,
            "macro",
            apply_moves(domain.problem, parent.ms, op, moves),
            () if moves else (op,),
            receiver,
            phase,
        )

    @staticmethod
    def _transfer(
        domain: SpatialDomain,
        parent: SkeletonCurve,
        rng: random.Random,
        phase: int,
        receiver: int | None = None,
    ) -> dict[int, Pair]:
        regions = domain.problem.regions
        if len(regions) < 2:
            return {}
        assigned: dict[int, list[int]] = {r: [] for r in domain.routing_regions}
        for j, m in enumerate(parent.ms[::2]):
            assigned[domain.regions[m]].append(j)
        loads = {r: sum(domain.work[j] for j in jobs) for r, jobs in assigned.items()}
        total = max(sum(loads.values()), 1.0)
        prices = domain.region_tariff_proxy
        scale = max(prices.values(), default=1.0) or 1.0
        sinks = sorted(
            assigned,
            key=lambda r: (
                prices[r] / scale - 0.35 * loads[r] / total,
                -loads[r],
                r,
            ),
        )
        if phase == 3 and len(sinks) > 1:
            sinks[0], sinks[1] = sinks[1], sinks[0]
        for sink in sinks if receiver is None else [r for r in sinks if r == receiver]:
            donors = {
                r: [j for j in jobs if sink in domain.groups[j]]
                for r, jobs in assigned.items()
                if r != sink and jobs
            }
            if phase == 5 and donors:
                donor = max(
                    donors,
                    key=lambda r: (
                        len(donors[r]) / len(assigned[r]),
                        regions[r].demand_rate / (1.0 + loads[r] / total),
                        r,
                    ),
                )
                donors = {donor: donors[donor]}
            selected: list[int] = []
            fraction = (1.0, 0.90, 0.75, 0.90, 0.60, 1.0)[phase]
            for pool in donors.values():
                rng.shuffle(pool)
                if phase in (1, 4):
                    pool.sort(key=lambda j: -domain.work[j])
                selected.extend(pool[: round(fraction * len(pool))])
            if len(selected) < 2:
                continue
            # Preserve flexible assignments outside the moved set. Rebuild within
            # the sink using resource load, locality and an explicit tie stream.
            work = [0.0] * len(domain.problem.instances)
            for o, m in enumerate(parent.ms):
                if domain.regions[m] == sink:
                    prof = domain.problem.profile(o)
                    work[m] += prof.compute * prof.duration
            rng.shuffle(selected)
            if phase in (0, 1, 3):
                selected.sort(key=lambda j: -domain.work[j])
            moves = {}
            for j in selected:
                job = domain.problem.jobs[j]
                p, d = min(
                    domain.groups[j][sink],
                    key=lambda pair: (
                        max(
                            work[pair[0]] + domain.work[j]
                            if pair[0] == pair[1]
                            else work[pair[0]] + job.prefill.compute * job.prefill.duration,
                            work[pair[1]] + job.decode.compute * job.decode.duration,
                        )
                        + (job.kv_delay if pair[0] != pair[1] else 0.0),
                        rng.random(),
                    ),
                )
                moves[j] = (p, d)
                work[p] += job.prefill.compute * job.prefill.duration
                work[d] += job.decode.compute * job.decode.duration
            return moves
        return {}


@dataclass(frozen=True)
class MacroAction:
    """Select a regional-transfer template and optionally its legal receiving region."""

    phase: int
    receiver: int | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.phase < 6:
            raise ValueError("Unknown regional-transfer template")


@dataclass(frozen=True)
class RegionSignal:
    """Cheap physical features available before choosing a proposal."""

    region: int
    mean_tou: float
    offpeak_discount: float
    demand_rate: float
    active_demand_cny: float


def regional_signals(domain: SpatialDomain) -> tuple[RegionSignal, ...]:
    """Summarize tariffs and the active-over-idle demand exposure of each legal region."""
    exposure = dict.fromkeys(domain.routing_regions, 0.0)
    for machine in domain.problem.instances:
        if machine.region in exposure:
            exposure[machine.region] += machine.active_kw - machine.idle_kw
    result = []
    for r in domain.routing_regions:
        region = domain.problem.regions[r]
        upper = max(t.price for t in region.tariffs)
        lower = min(t.price for t in region.tariffs)
        result.append(
            RegionSignal(
                r,
                domain.region_tariff_proxy[r],
                (upper - lower) / upper if upper > 0.0 else 0.0,
                region.demand_rate,
                exposure[r] * region.demand_rate,
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class SpaceState:
    """Observable decision state before a macro or ordinary proposal is drawn."""

    draws: int
    exact: int
    stagnant_exact: int
    draws_since_macro: int
    macro_draws: int
    recent_macro_front_changes: int
    recent_macro_draws: int
    consecutive_macro_misses: int
    exact_work_ratio: float
    micro_evaluation_s: float
    macro_evaluation_s: float
    regions: tuple[RegionSignal, ...]


class MacroSelector(Protocol):
    """Return a macro action from observable search state or delegate to the micro path."""

    def choose(self, state: SpaceState) -> MacroAction | None: ...


@dataclass(frozen=True)
class StateTrigger:
    """Probe high tariff contrast early and back off after unproductive or expensive draws."""

    def choose(self, state: SpaceState) -> MacroAction | None:
        """Use exact progress and work counts so measured CPU jitter cannot change the path."""
        if len(state.regions) < 2 or not any(r.active_demand_cny > 0.0 for r in state.regions):
            return None
        if state.draws == 0 and max(r.offpeak_discount for r in state.regions) >= 0.75:
            return MacroAction(0)
        productive = (
            state.recent_macro_front_changes > 0
            and 4 * state.recent_macro_front_changes >= state.recent_macro_draws
        )
        work = max(1, min(4, round(state.exact_work_ratio)))
        backoff = 32 if productive else 128 * 2 ** min(4, state.consecutive_macro_misses)
        if state.draws_since_macro < backoff * work:
            return None
        if state.stagnant_exact < (32 if productive else 128):
            return None
        return MacroAction(state.macro_draws % 6)


class SpatialFeedback:
    """Maintain the search-context measurements used by a stateful macro selector."""

    def __init__(self) -> None:
        self.last_progress = 0
        self.last_macro = 0
        self.macro_draws = 0
        self.misses = 0
        self.recent: deque[bool] = deque(maxlen=8)
        self.micro_cost: deque[tuple[int, float]] = deque(maxlen=32)
        self.macro_cost: deque[tuple[int, float]] = deque(maxlen=8)
        self.regions: tuple[RegionSignal, ...] = ()

    def fork(self) -> SpatialFeedback:
        """Copy only the fixed-size feedback windows and share immutable region signals."""
        result = SpatialFeedback()
        result.last_progress = self.last_progress
        result.last_macro = self.last_macro
        result.macro_draws = self.macro_draws
        result.misses = self.misses
        result.recent = self.recent.copy()
        result.micro_cost = self.micro_cost.copy()
        result.macro_cost = self.macro_cost.copy()
        result.regions = self.regions
        return result

    def update(
        self, draw: int, exact: int, family: str, changed: bool, windows: int, seconds: float
    ) -> None:
        """Observe a completed action, including an empty or duplicate macro attempt."""
        if changed:
            self.last_progress = exact
        if family == "macro":
            self.last_macro = draw
            self.macro_draws += 1
            self.misses = 0 if changed else self.misses + 1
            self.recent.append(changed)
        if windows:
            estimates = self.macro_cost if family == "macro" else self.micro_cost
            estimates.append((windows, seconds))

    def state(self, draws: int, exact: int) -> SpaceState:
        """Build the snapshot before the next proposal without consuming RNG."""
        micro = self.micro_cost
        macro = self.macro_cost
        micro_work = sum(w for w, _ in micro) / len(micro) if micro else 1.0
        macro_work = sum(w for w, _ in macro) / len(macro) if macro else micro_work
        return SpaceState(
            draws,
            exact,
            exact - self.last_progress,
            draws - self.last_macro,
            self.macro_draws,
            sum(self.recent),
            len(self.recent),
            self.misses,
            macro_work / micro_work,
            sum(t for _, t in micro) / len(micro) if micro else 0.0,
            sum(t for _, t in macro) / len(macro) if macro else 0.0,
            self.regions,
        )
