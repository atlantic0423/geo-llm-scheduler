"""Non-learning macro modes for the Order A diagnostic."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Literal

import numpy as np

from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, SkeletonCurve
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.ms_policy import (
    FEATURES,
    KINDS,
    MACRO,
    WIDTH,
    CPUScorer,
    MSProposer,
    Routes,
    _geometry_points,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal
from geo_llm_scheduler.neural_timing.spatial_lns import LateOperators
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain, apply_moves
from geo_llm_scheduler.utils.numeric import TOL, close, less

OrderAMode = Literal["M0_base", "M0_lib", "M1_tight", "M2_cheap", "M3_k0", "M3_k10"]
MODES: tuple[OrderAMode, ...] = ("M0_base", "M0_lib", "M1_tight", "M2_cheap", "M3_k0", "M3_k10")
_CHEAP_WEIGHTS = (0.30, 0.10, 0.15, 0.25, 0.20)
_RECOMBINE = "elite_gap_recombine"


def _dominates(x: Point, y: Point) -> bool:
    pairs = tuple(zip(x, y, (TOL.time, TOL.cost), strict=True))
    return all(a <= b or close(a, b, t) for a, b, t in pairs) and any(
        less(a, b, t) for a, b, t in pairs
    )


def select_endpoint_parent(
    members: Sequence[SkeletonCurve], *, cheap: bool, rng: random.Random
) -> tuple[SkeletonCurve, Point | None]:
    """Sample an endpoint, a largest-gap endpoint or a uniform member of the selected half."""
    axis = int(cheap)
    ranked = sorted(
        members,
        key=lambda c: (
            min(p[axis] for p in c.points),
            min(p[1 - axis] for p in c.points),
            c.ms,
        ),
    )
    half = ranked[: max(1, len(ranked) // 2)]
    pick = rng.random()
    if pick < 0.50:
        return half[0], min(half[0].points, key=lambda p: (p[axis], p[1 - axis]))
    if pick >= 0.75:
        return rng.choice(half), None
    owners, legal, _, points = _geometry_points(half)
    if 2 not in legal:
        return half[min(1, len(half) - 1)], None
    side = 2 + rng.randrange(2)
    return half[owners[side]], points[side]


@dataclass
class Descent:
    """Committed local-search state independent of parent-library membership."""

    ms: MS
    objective: Point
    scale: Point
    remaining: int = 10

    @classmethod
    def start(cls, ms: MS, point: Point, frame: Frame) -> Descent | None:
        """Admit only positive-box EST points against the pre-transaction frame."""
        if not all(a < b for a, b in zip(frame.project(point), frame.reference, strict=True)):
            return None
        x, y = (
            max(span, 0.01 * max(1.0, abs(lo)))
            for span, lo in zip(frame.span, frame.low, strict=True)
        )
        return cls(ms, point, (x, y))

    def step(self, ms: MS | None, point: Point | None) -> None:
        """Account for one completed draw and move only to a better exact anchor."""
        self.remaining -= 1
        if ms is None or point is None:
            return
        better = _dominates(point, self.objective)
        if not better and not _dominates(self.objective, point):
            delta = sum(
                (after - before) / scale
                for after, before, scale in zip(point, self.objective, self.scale, strict=True)
            )
            better = delta < -1e-9
        if better:
            self.ms, self.objective = ms, point


class OrderAActor(MSProposer):
    """A zero-scorer actor with opt-in static modes and bounded local descent."""

    def __init__(self, seed: int, mode: OrderAMode) -> None:
        """Initialize separate deterministic mode-selection and recombination streams."""
        zero = CPUScorer(((np.zeros((WIDTH, FEATURES)), np.zeros(WIDTH)),))
        super().__init__(zero, "actor", horizon=768, collect=False)
        self.search_mode = mode
        self.mode_rng = random.Random(derive(seed, "order-a-mode"))
        self.recombine = LateOperators(
            (_RECOMBINE,), {}, random.Random(derive(seed, "order-a-recombine"))
        )
        self.descent: Descent | None = None
        self.pre_frame: Frame | None = None
        self.did_descent = False
        self.partners: list[MS] = []
        self.partner_ns = 0
        self.no_legacy_transfer = False
        self.telemetry: Counter[str] = Counter()
        self.constructor_ms: dict[str, list[float]] = {}
        self.last_exit: int | None = None
        self.macro_intervals: list[int] = []
        self.draw = 0

    def switch(self, mode: OrderAMode) -> None:
        """Clear a descent when a block ends, including a switch to the same mode."""
        self.search_mode = mode
        self.descent = None
        self.did_descent = False

    def rekey(self, seed: int) -> None:
        """Set future-only independent streams without changing committed policy state."""
        self.mode_rng.seed(derive(seed, "order-a-mode"))
        self.recombine.rng.seed(derive(seed, "order-a-recombine"))

    def _select_parent(
        self, parent: SkeletonCurve, point: Point | None, members: Sequence[SkeletonCurve]
    ) -> tuple[SkeletonCurve, Point | None]:
        if self.search_mode in ("M1_tight", "M2_cheap"):
            return select_endpoint_parent(
                members, cheap=self.search_mode == "M2_cheap", rng=self.mode_rng
            )
        return parent, point

    def _order_macro_menu(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        parent: SkeletonCurve,
        peers: tuple[int, ...],
        context: Routes,
        draws: int,
        legacy: tuple[int, ...],
    ) -> tuple[int, ...]:
        if self.search_mode == "M1_tight":
            if sum(self.recent) >= 10 or self.total_macro >= (draws + 1) // 10:
                return ()
            return tuple(k for k in legacy if k != MACRO)
        if self.search_mode not in ("M3_k0", "M3_k10"):
            return legacy
        self.partners = []
        if sum(self.recent) >= 20 or self.total_macro >= (draws + 1) // 5:
            return legacy
        start = perf_counter_ns()
        self.partners = self.recombine._partners(members, parent, peers)
        self.partner_ns = perf_counter_ns() - start
        self.telemetry["recombine_eligibility_checks"] += 1
        self.telemetry["recombine_eligibility_ns"] += self.partner_ns
        self.no_legacy_transfer = MACRO not in legacy
        return (*((MACRO,) if self.partners else ()), *(k for k in legacy if k != MACRO))

    def _order_operator(self, kind: int, context: Routes) -> int:
        if self.search_mode != "M2_cheap" or kind >= MACRO:
            return kind
        return self.mode_rng.choices(context.micro, [_CHEAP_WEIGHTS[k] for k in context.micro])[0]

    def _order_macro(
        self,
        kind: int,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        parent: SkeletonCurve,
        peers: tuple[int, ...],
    ) -> SpatialProposal | None:
        if self.search_mode not in ("M3_k0", "M3_k10") or kind != MACRO:
            return None
        if not self.partners:
            raise AssertionError("Recombination selected without a partner")
        self.telemetry["recombine_without_legacy_transfer"] += int(self.no_legacy_transfer)
        temperature = "warm" if self.recombine._domain is domain else "cold"
        start = perf_counter_ns()
        result = self.recombine.propose(
            _RECOMBINE, domain, members, parent, peers, partners=self.partners
        )
        ms = (perf_counter_ns() - start + self.partner_ns) / 1e6
        key = f"{temperature}/{self.recombine.last_recombine_branch}"
        self.constructor_ms.setdefault(key, []).append(ms)
        self.telemetry["recombine_draws"] += 1
        return result

    def __call__(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        draws: int,
        rng: random.Random,
        macro_rng: random.Random,
    ) -> SpatialProposal:
        """Dispatch one baseline, mode-specific or local-descent proposal."""
        self.draw = draws
        self.did_descent = self.descent is not None
        if self.descent is None:
            proposal = super().__call__(domain, members, draws, rng, macro_rng)
            if proposal.family == "macro" and self.last_exit is not None:
                self.macro_intervals.append(draws - self.last_exit)
                self.last_exit = None
            return proposal
        ms = self.descent.ms
        parent = SkeletonCurve(ms, (self.descent.objective,))
        legal = tuple(k for k in self._context(domain, ms).micro if k < 3)
        self.recent.append(False)
        if not legal:
            return SpatialProposal(parent, "micro", None, descent=True)
        kind = KINDS[self.mode_rng.choice(legal)]
        mutation = apply_moves(domain.problem, ms, kind, domain._single(kind, ms, self.mode_rng))
        return SpatialProposal(
            parent, "micro", mutation, (kind,) if mutation is None else (), descent=True
        )

    def observe(self, row: dict[str, Any], front: list[Point]) -> None:
        """Advance the local search from completed standard evaluation transactions."""
        super().observe(row, front)
        ms = row.get("order_a_child_ms")
        objective = row.get("est_objectives")
        if self.did_descent:
            assert self.descent is not None
            self.telemetry["descent_draws"] += 1
            self.telemetry["descent_front_changes"] += int(row.get("front_changed", False))
            self.descent.step(ms, objective)
            if self.descent.remaining == 0:
                self.descent = None
                self.last_exit = self.draw + 1
        elif row.get("operator") == _RECOMBINE:
            self.telemetry["recombine_front_changes"] += int(row.get("front_changed", False))
            if self.search_mode == "M3_k10" and ms is not None and objective is not None:
                assert self.pre_frame is not None
                self.descent = Descent.start(ms, objective, self.pre_frame)
                self.telemetry["descent_starts"] += int(self.descent is not None)
