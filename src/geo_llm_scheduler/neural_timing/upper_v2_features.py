"""Deterministic geometry, live metadata and fixed-frame utility for upper-v2."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geo_llm_scheduler.neural_timing.curve_union import (
    Frame,
    Point,
    SkeletonCurve,
    local_front,
    union_contributions,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import regional_signals
from geo_llm_scheduler.neural_timing.upper_v2_candidates import BLOCK, CandidateMenu, Option, Parent

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class UtilityFrame:
    """Fixed initial physical scales shared by features and counterfactual rewards."""

    low: Point
    scale: Point

    @classmethod
    def fit(cls, points: Sequence[Point]) -> UtilityFrame:
        """Fit the initial minimum and span with the absolute physical floor."""
        xs, ys = zip(*points, strict=True)
        x, y = min(xs), min(ys)
        return cls(
            (x, y),
            (max(max(xs) - x, 0.01 * max(1.0, abs(x))), max(max(ys) - y, 0.01 * max(1.0, abs(y)))),
        )

    def project(self, point: Point) -> Point:
        """Project a physical point without clipping gains past the initial ideal."""
        return ((point[0] - self.low[0]) / self.scale[0], (point[1] - self.low[1]) / self.scale[1])

    def scores(self, front: Sequence[Point]) -> tuple[float, float, float]:
        """Return normalized rectangle HV, negative tight bills and their utility."""
        reference = 1.1
        floor = reference
        hv = 0.0
        for flow, bill in local_front(front):
            x, y = self.project((flow, bill))
            if x < reference and y < floor:
                hv += (reference - x) * (floor - y)
                floor = y
        hv /= reference**2
        tight = []
        for multiplier in (1.02, 1.05, 1.10):
            bill = min(
                (b for f, b in front if f <= multiplier * self.low[0] + 1e-9), default=math.inf
            )
            tight.append(min(reference, (bill - self.low[1]) / self.scale[1]))
        q = -sum(tight) / 3
        return hv, q, hv + 0.25 * q


@dataclass(frozen=True)
class Observation:
    """One completed proposal's outcome, including empty and duplicate draws."""

    inserted: bool
    changed: bool
    family: str
    operator: str | None
    outcome: str
    windows: int


class Observations:
    """Bounded draw history and age of the members currently in the library."""

    def __init__(self, members: Sequence[SkeletonCurve], initial_exact: int) -> None:
        self.initial_exact = initial_exact
        self.rows: deque[Observation] = deque(maxlen=128)
        self.entry_draw = {member.ms: 0 for member in members}
        self.last_front_change_draw = 0
        self.work_windows = 0
        self._members = members

    def commit(self, draw: int, members: Sequence[SkeletonCurve], row: Mapping[str, Any]) -> None:
        """Commit one completed draw after the authoritative library transition."""
        outcome = row["outcome"]
        evaluated = outcome in ("retained", "rejected")
        event = Observation(
            evaluated and row.get("archive_insertions", 0) > 0,
            evaluated and row.get("front_changed", False),
            row["family"],
            row["operator"],
            outcome,
            int(row.get("exact_work_windows", 0)) if evaluated else 0,
        )
        self.rows.append(event)
        self.work_windows += event.windows
        if event.changed:
            self.last_front_change_draw = draw
        if members is not self._members:
            ages = self.entry_draw
            self.entry_draw = {member.ms: ages.get(member.ms, draw) for member in members}
            self._members = members


@dataclass(frozen=True)
class MenuFeatures:
    """One block's ordered tensors, with region contrasts encoded as linear weights."""

    global_vector: FloatArray
    regions: FloatArray
    parents: FloatArray
    options: FloatArray
    contrast_weights: FloatArray
    option_parents: tuple[int, ...]

    def contrasts(self, embeddings: FloatArray) -> FloatArray:
        """Return the sixteen-dimensional weighted source-minus-destination embeddings."""
        rows = embeddings[list(self.option_parents)]
        return _finite(np.einsum("kr,krc->kc", self.contrast_weights, rows))


@dataclass(frozen=True)
class _Assignment:
    shares: tuple[float, ...]
    regions: tuple[tuple[float, ...], ...]
    colocated: float
    kv_split: float


def _finite(array: FloatArray) -> FloatArray:
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite upper-v2 input feature")
    array.flags.writeable = False
    return array


class FeatureEncoder:
    """Build §3 tensors using only certified curve geometry and assignment proxies."""

    def __init__(self, candidates: CandidateMenu, draw_scale: int, exact_scale: int) -> None:
        if min(draw_scale, exact_scale) <= 0:
            raise ValueError("Feature normalizers must be positive")
        self.candidates = candidates
        self.draw_scale, self.exact_scale = draw_scale, exact_scale
        domain = candidates.domain
        problem = domain.problem
        regions = domain.routing_regions
        signals = regional_signals(domain)
        tariff_scale = max(1e-9, sum(v.mean_tou for v in signals) / len(regions))
        demand_scale = max(1.0, sum(v.demand_rate for v in signals) / len(regions))
        exposure_scale = max(1.0, sum(v.active_demand_cny for v in signals) / len(regions))
        self.machine_regions = tuple(
            tuple(i for i, home in enumerate(domain.regions) if home == region)
            for region in regions
        )
        self.region_index = {r: i for i, r in enumerate(regions)}
        self.home = tuple(self.region_index.get(home, -1) for home in domain.regions)
        self.jobs = len(problem.jobs)
        self.kv = max(1.0, sum(job.kv_delay for job in problem.jobs))
        self.work = max(1.0, sum(candidates.op_work))
        self.static = tuple(
            (
                sig.mean_tou / tariff_scale,
                sig.offpeak_discount,
                sig.demand_rate / demand_scale,
                sig.active_demand_cny / exposure_scale,
                sum(sig.region in groups for groups in domain.groups) / self.jobs,
                sum(len(problem.instances[i].phases) == 1 for i in machines) / len(machines),
            )
            for sig, machines in zip(signals, self.machine_regions, strict=True)
        )
        prices = [t.price for r in regions for t in problem.regions[r].tariffs]
        self.structure = (
            len(regions) / 16.0,
            sum(len(m.phases) == 1 for m in problem.instances) / len(problem.instances),
            self.jobs / 200.0,
            (max(prices) - min(prices)) / max(1e-9, max(prices)),
        )
        self._cache: dict[MS, _Assignment] = {}

    @property
    def cached_parents(self) -> int:
        """Return the current number of cached immutable assignment descriptors."""
        return len(self._cache)

    def build(
        self,
        members: Sequence[SkeletonCurve],
        front: Sequence[Point],
        frame: Frame,
        initial: UtilityFrame,
        d: int,
        exact: int,
        observed: Observations,
        parents: Sequence[Parent],
        gap: float,
        diversity: float,
        menu: Sequence[Option],
    ) -> MenuFeatures:
        """Compute the global, parent, region and concrete option features at a block head."""
        if any(option.child is None for option in menu):
            raise ValueError("Synthetic empty actions bypass feature construction")
        _, contributions = union_contributions(
            [tuple(frame.project(p) for p in c.points) for c in members], frame.reference
        )
        positive = tuple(max(0.0, each) for each in contributions)
        total = sum(positive)
        shares = {
            c.ms: share / total if total > 1e-12 else 0.0
            for c, share in zip(members, positive, strict=True)
        }
        assigned = [self._assignment(p.curve.ms) for p in parents]
        parent_rows = [
            (
                p.fastest,
                p.lowest_bill,
                p.gap_left or p.gap_right,
                p.diverse,
                *initial.project(p.curve.points[0]),
                a.colocated,
                a.kv_split,
                shares[p.curve.ms],
                min(1.0, (d - observed.entry_draw[p.curve.ms]) / 128),
            )
            for p, a in zip(parents, assigned, strict=True)
        ]
        g = self._global(front, len(members), len(parents), gap, diversity, d, exact, observed)
        attempts = Counter(event.operator for event in observed.rows)
        successes = Counter(event.operator for event in observed.rows if event.inserted)
        option_rows, contrasts = zip(
            *[
                self._option(option, assigned[option.parent], attempts, successes)
                for option in menu
            ],
            strict=True,
        )
        return MenuFeatures(
            _finite(np.asarray(g, dtype=np.float64)),
            _finite(np.asarray([a.regions for a in assigned], dtype=np.float64)),
            _finite(np.asarray(parent_rows, dtype=np.float64)),
            _finite(np.asarray(option_rows, dtype=np.float64)),
            _finite(np.asarray(contrasts, dtype=np.float64)),
            tuple(option.parent for option in menu),
        )

    def _assignment(self, ms: MS) -> _Assignment:
        cached = self._cache.get(ms)
        if cached is not None:
            return cached
        load = self.candidates.loads(ms)
        counts = [0] * len(self.static)
        same = counts.copy()
        split_kv = 0.0
        for j, p in enumerate(ms[::2]):
            i = self.home[p]
            counts[i] += 1
            if p == ms[2 * j + 1]:
                same[i] += 1
            else:
                split_kv += self.candidates.domain.problem.jobs[j].kv_delay
        features = []
        shares = []
        for i, machines in enumerate(self.machine_regions):
            total = sum(load[m] for m in machines)
            shares.append(total / self.work)
            features.append(
                (
                    *self.static[i],
                    shares[-1],
                    max(load[m] for m in machines) * len(machines) / total if total else 0.0,
                    same[i] / counts[i] if counts[i] else 0.0,
                )
            )
        cached = _Assignment(
            tuple(shares), tuple(features), sum(same) / self.jobs, split_kv / self.kv
        )
        if len(self._cache) >= 32:
            del self._cache[next(iter(self._cache))]
        self._cache[ms] = cached
        return cached

    def _global(
        self,
        front: Sequence[Point],
        count: int,
        selected: int,
        gap: float,
        diversity: float,
        d: int,
        exact: int,
        observed: Observations,
    ) -> tuple[float, ...]:
        frontier = local_front(front)
        fastest, cheapest = frontier[0], frontier[-1]
        recent = list(observed.rows)[-BLOCK:]
        macros = [event for event in observed.rows if event.family == "macro"]
        return (
            min(1.0, d / self.draw_scale),
            min(1.0, (exact - observed.initial_exact) / self.exact_scale),
            min(1.0, (d - observed.last_front_change_draw) / 128),
            len(frontier) / 16.0,
            count / 16.0,
            diversity,
            gap,
            selected / 4.0,
            fastest[0] / max(1.0, cheapest[0]),
            cheapest[1] / max(1e-9, fastest[1]),
            *self.structure,
            sum(event.inserted for event in recent) / max(1, len(recent)),
            sum(event.changed for event in recent) / max(1, len(recent)),
            len(macros) / max(1, len(observed.rows)),
            sum(event.inserted for event in macros) / max(1, len(macros)),
        )

    def _option(
        self,
        option: Option,
        a: _Assignment,
        attempts: Counter[str | None],
        successes: Counter[str | None],
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        move = option.proposal.mutation
        assert move is not None
        parent = option.proposal.parent.ms
        delta = sum(
            int(move.ms[2 * j] == move.ms[2 * j + 1]) - int(parent[2 * j] == parent[2 * j + 1])
            for j in move.touched
        )
        weights = [0.0] * len(self.static)
        work = tariff = demand = headroom = 0.0
        for i in option.changed:
            src, dst = self.home[parent[i]], self.home[move.ms[i]]
            weight = self.candidates.op_work[i]
            work += weight
            if src != dst:
                tariff += (weight / self.work) * (self.static[dst][0] - self.static[src][0])
                demand += (weight / self.work) * (self.static[dst][2] - self.static[src][2])
                weights[src] += weight
                weights[dst] -= weight
            headroom += weight * (1.0 - a.shares[dst])
        return (
            (
                *[float(option.kind == k) for k in range(6)],
                len(move.touched) / self.jobs,
                move.kv_delta_seconds / self.kv,
                delta / self.jobs,
                work / self.work,
                tariff,
                demand,
                headroom / work if work else 0.0,
                (successes[move.operator] + 1) / (attempts[move.operator] + 2),
            ),
            tuple(v / work if work else 0.0 for v in weights),
        )
