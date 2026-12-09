"""Cached, masked policy and same-pool teacher for exact MS search."""

from __future__ import annotations

import math
import random
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from geo_llm_scheduler.neural_timing.curve_union import Point, SkeletonCurve, local_front
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal, regional_signals
from geo_llm_scheduler.neural_timing.spatial_lns import LateOperators
from geo_llm_scheduler.neural_timing.spatial_moves import (
    OPERATORS,
    Pair,
    SpatialDomain,
    apply_moves,
)

BLOCK = 32
REGIONS = 16
HEADS = (5, 8, REGIONS, REGIONS, 3)
WIDTH = sum(HEADS)
GLOBAL_FEATURES = 23
REGION_FEATURES = 6
FEATURES = GLOBAL_FEATURES + REGION_FEATURES * REGIONS
EPSILON = 0.15
SPLITS = tuple(np.cumsum(HEADS)[:-1])
KINDS = (
    *[name for name, _ in OPERATORS],
    "regional_transfer",
    "compound_colocation",
    "load_reconstruction",
)
NAMES = ("fastest", "lowest_bill", "gap_left", "gap_right", "random")
MACRO = 5
RATIOS = (0.25, 0.5, 1.0)
Mode = Literal["actor", "teacher", "rule"]
WORK_NAMES = (
    "draw",
    "exact",
    "windows",
    "library",
    "archive",
    "diagnostics",
    "machine_checks",
    "region_checks",
    "tariff_checks",
)


class MSPolicy(nn.Module):
    """Two shared 32-unit layers, proposal logits, and a block value head."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.actor = nn.Linear(32, WIDTH)
        self.critic = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return flat conditional logits and the block value."""
        hidden = self.body(x)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    def scorer(self) -> CPUScorer:
        """Freeze a tiny NumPy scorer for single-thread CPU proposal workers."""
        layers = (self.body[0], self.body[2], self.actor)
        return CPUScorer(
            tuple(
                (
                    layer.weight.detach().cpu().double().numpy().copy(),
                    layer.bias.detach().cpu().double().numpy().copy(),
                )
                for layer in layers
            )
        )


@dataclass(frozen=True)
class CPUScorer:
    """Portable immutable MLP actor in double precision."""

    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    def __call__(self, features: np.ndarray) -> np.ndarray:
        """Compute all proposal scores at a block boundary."""
        hidden = features
        for weight, bias in self.layers[:-1]:
            hidden = np.tanh(weight @ hidden + bias)
        weight, bias = self.layers[-1]
        return weight @ hidden + bias


@dataclass(frozen=True)
class Choice:
    """Exact active head mask, behavior component probabilities and selected index."""

    legal: tuple[int, ...]
    exploration: tuple[float, ...]
    value: int
    actor_logp: float
    rule_logp: float


@dataclass(frozen=True)
class Draw:
    """Reproducible proposal action with the block context used to sample it."""

    block: int
    heads: tuple[Choice, ...]
    mixed_logp: float
    macro: bool


@dataclass
class Routes:
    """Legal current-parent alternatives grouped by source and destination."""

    regions: tuple[int, ...]
    transfer: dict[tuple[int, int], list[int]]
    colocate: dict[int, dict[int, Pair]]
    balance: dict[int, list[int]]
    load: list[float]
    micro: tuple[int, ...]

    def sources(self, kind: int) -> tuple[int, ...]:
        """Return legal macro sources in the feature region order."""
        return tuple(i for i, r in enumerate(self.regions) if self.receivers(kind, r))

    def receivers(self, kind: int, source: int) -> tuple[int, ...]:
        """Return legal destinations for the active macro action."""
        if kind == MACRO:
            return tuple(i for i, r in enumerate(self.regions) if (source, r) in self.transfer)
        inv = self.colocate if kind == MACRO + 1 else self.balance
        return (self.regions.index(source),) if source in inv else ()


def _routes(domain: SpatialDomain, parent: MS, regions: tuple[int, ...]) -> Routes:
    transfer: dict[tuple[int, int], list[int]] = {}
    colocate: dict[int, dict[int, Pair]] = {}
    balance: dict[int, list[int]] = {}
    load = [0.0] * len(domain.regions)
    within = toggle = False
    regional: dict[int, list[int]] = {}
    for j, p in enumerate(parent[::2]):
        d = parent[2 * j + 1]
        src = domain.regions[p]
        regional.setdefault(src, []).append(j)
        job = domain.problem.jobs[j]
        load[p] += job.prefill.duration * job.prefill.compute
        load[d] += job.decode.duration * job.decode.compute
        groups = domain.groups[j]
        for dst in groups:
            if dst != src:
                transfer.setdefault((src, dst), []).append(j)
        same = groups[src]
        if len(same) > 1:
            within = True
            balance.setdefault(src, []).append(j)
        for a, b in same:
            if (a == b) != (p == d):
                toggle = True
            if p != d and a == b:
                colocate.setdefault(src, {})[j] = (a, b)
                break

    def near(jobs: list[int]) -> bool:
        waves = sorted(domain.wave[j] for j in jobs)
        return any(b - a <= 1 for a, b in zip(waves, waves[1:]))

    group = any(
        near([j for src in regional for j in transfer.get((src, dst), [])]) for dst in regions
    )
    swap = any(near(jobs) and near(transfer.get((b, a), [])) for (a, b), jobs in transfer.items())
    micro = tuple(i for i, yes in enumerate((bool(transfer), within, toggle, group, swap)) if yes)
    return Routes(
        regions,
        transfer,
        {r: rows for r, rows in colocate.items() if len(rows) >= 2},
        {r: rows for r, rows in balance.items() if len(rows) >= 2},
        load,
        micro,
    )


def mix_logp(actor: float, exploration: float) -> float:
    """Return the log probability of one full action under the proposal-level mixture."""
    return float(np.logaddexp(math.log1p(-EPSILON) + actor, math.log(EPSILON) + exploration))


def _sample(
    scores: np.ndarray,
    legal: tuple[int, ...],
    prior: list[float],
    explore: bool,
    rng: random.Random,
) -> Choice:
    if len(legal) == 1:
        return Choice(legal, (1.0,), legal[0], 0.0, 0.0)
    weights = [float(scores[i]) for i in legal]
    shift = max(weights)
    model = [math.exp(v - shift) for v in weights]
    q_sum = sum(prior)
    index = rng.choices(range(len(legal)), prior if explore else model)[0]
    return Choice(
        legal,
        tuple(p / q_sum for p in prior),
        legal[index],
        weights[index] - shift - math.log(sum(model)),
        math.log(prior[index] / q_sum),
    )


def _geometry_points(
    members: Sequence[SkeletonCurve],
) -> tuple[tuple[int, ...], tuple[int, ...], float, tuple[Point | None, ...]]:
    owners: dict[Point, int] = {}
    for i, curve in enumerate(members):
        for point in curve.points:
            owners.setdefault(point, i)
    by_flow = sorted(owners)
    best_bill = min(by_flow, key=lambda p: (p[1], p[0]))
    frontier = local_front(by_flow)
    if len(frontier) < 2:
        return (
            (owners[by_flow[0]], owners[best_bill], 0, 0),
            (0, 1, 4),
            0.0,
            (by_flow[0], best_bill, None, None),
        )
    flow_span = max(1.0, frontier[-1][0] - frontier[0][0])
    bill_span = max(1e-9, frontier[0][1] - frontier[-1][1])

    def gap(pair: tuple[Point, Point]) -> float:
        p, q = pair
        return (q[0] - p[0]) / flow_span + (p[1] - q[1]) / bill_span

    left, right = max(zip(frontier, frontier[1:]), key=gap)
    return (
        (owners[by_flow[0]], owners[best_bill], owners[left], owners[right]),
        (0, 1, 2, 3, 4),
        gap((left, right)),
        (by_flow[0], best_bill, left, right),
    )


def _geometry(members: Sequence[SkeletonCurve]) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    parents, legal, gap, _ = _geometry_points(members)
    return parents, legal, gap


class MSProposer:
    """One shared action/mask implementation for actor, teacher, and rule."""

    def __init__(
        self,
        scorer: CPUScorer,
        mode: Mode,
        *,
        horizon: int,
        collect: bool,
        late_ops: LateOperators | None = None,
    ) -> None:
        """Configure an actor, with optional inference-only late macros."""
        if late_ops is not None and (mode != "actor" or collect):
            raise ValueError("Late macros require a non-collecting actor")
        self.late_ops = late_ops
        self.scorer, self.mode, self.horizon, self.collect = scorer, mode, horizon, collect
        self.draws: list[Draw] = []
        self.features: list[np.ndarray] = []
        self.latest: Draw | None = None
        self.total_macro = 0
        self.recent: deque[bool] = deque(maxlen=100)
        self.observations: deque[tuple[bool, bool, int, bool, bool]] = deque(maxlen=128)
        self.front: Sequence[Point] = ()
        self.previous: Sequence[SkeletonCurve] | None = None
        self.context: dict[MS, Routes] = {}
        self.regions: tuple[int, ...] = ()
        self.static: list[float] = []
        self.coverage: Counter[str] = Counter()
        self.outputs: list[np.ndarray] = []

    def _cache(self, domain: SpatialDomain, members: Sequence[SkeletonCurve], step: int) -> None:
        if not self.regions:
            signals = {r.region: r for r in regional_signals(domain)}
            self.regions = tuple(
                sorted(
                    domain.routing_regions,
                    key=lambda r: (
                        domain.region_tariff_proxy[r],
                        domain.problem.regions[r].demand_rate,
                        -domain.machine_count[r],
                        r,
                    ),
                )
            )
            if len(self.regions) > REGIONS:
                raise ValueError("Region count exceeds trained action support")
            for r in self.regions:
                tariffs = [t.price for t in domain.problem.regions[r].tariffs]
                self.static.extend(
                    (
                        min(tariffs),
                        signals[r].offpeak_discount,
                        signals[r].active_demand_cny,
                        signals[r].demand_rate,
                        sum(r in g for g in domain.groups) / len(domain.groups),
                        0.0,
                    )
                )
            self.static.extend([0.0] * (REGION_FEATURES * REGIONS - len(self.static)))
        if members is not self.previous:
            indices, legal, gap, self.geometry_points = _geometry_points(members)
            self.geometry = (indices, legal, gap)
            self.previous = members
        if step % BLOCK:
            return
        parents, legal, gap = self.geometry
        parent = members[parents[0]].ms
        context = self._context(domain, parent)
        work = context.load
        total = max(1.0, sum(work))
        front = self.front or local_front([p for c in members for p in c.points])
        front_fast, front_cheap = front[0], front[-1]
        recent = list(self.observations)[-BLOCK:]
        history = list(self.observations)
        stats = [
            min(1.0, step / max(1, self.horizon)),
            len(front) / 16,
            len(members) / 16,
            gap,
            len(legal) / 5,
            len(domain.routes) / 200,
            sum(self.recent) / max(1, len(self.recent)),
            front_fast[0] / max(1.0, front_cheap[0]),
            front_cheap[1] / max(1e-9, front_fast[1]),
            sum(p == d for p, d in zip(parent[::2], parent[1::2])) / len(domain.routes),
            max(work) / total,
            sum(w * w for w in work) / (total * total),
            sum(
                job.kv_delay
                for j, job in enumerate(domain.problem.jobs)
                if parent[2 * j] != parent[2 * j + 1]
            )
            / max(1.0, sum(job.kv_delay for job in domain.problem.jobs)),
        ]
        for sample in (recent, history):
            n = max(1, len(sample))
            stats.extend(
                (
                    sum(x[0] for x in sample) / n,
                    sum(x[1] for x in sample) / n,
                    sum(x[2] for x in sample) / (100 * n),
                    sum(x[3] for x in sample) / n,
                    sum(x[4] for x in sample) / n,
                )
            )
        regional_load: dict[int, float] = dict.fromkeys(self.regions, 0.0)
        for m, w in enumerate(work):
            region = domain.regions[m]
            if region in regional_load:
                regional_load[region] += w / total
        regional = list(self.static)
        for i, r in enumerate(self.regions):
            regional[REGION_FEATURES * i + REGION_FEATURES - 1] = regional_load[r]
        features = np.asarray([*stats, *regional], dtype=np.float64)
        self.scores = list(np.split(self.scorer(features), SPLITS))
        if self.collect:
            self.features.append(features)
            self.outputs.append(np.concatenate(self.scores))

    def _context(self, domain: SpatialDomain, parent: MS) -> Routes:
        if parent not in self.context:
            if len(self.context) >= 32:
                self.context.pop(next(iter(self.context)))
            self.context[parent] = _routes(domain, parent, self.regions)
        return self.context[parent]

    def _select_parent(
        self, parent: SkeletonCurve, point: Point | None, members: Sequence[SkeletonCurve]
    ) -> tuple[SkeletonCurve, Point | None]:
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
        return legacy

    def _order_operator(self, kind: int, context: Routes) -> int:
        return kind

    def _order_macro(
        self,
        kind: int,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        parent: SkeletonCurve,
        peers: tuple[int, ...],
    ) -> SpatialProposal | None:
        return None

    def __call__(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        draws: int,
        rng: random.Random,
        macro_rng: random.Random,
    ) -> SpatialProposal:
        """Sample a masked action and turn it into exactly one proposal."""
        self._cache(domain, members, draws)
        indices, legal, _ = self.geometry
        exploring = self.mode != "actor" or rng.random() < EPSILON
        first = _sample(
            self.scores[0], legal, [1.0 if i != 4 else 2.0 for i in legal], exploring, rng
        )
        parent = members[rng.randrange(len(members)) if first.value == 4 else indices[first.value]]
        point = self.geometry_points[first.value] if first.value < 4 else None
        parent, point = self._select_parent(parent, point, members)
        origin = parent.source_for(point)
        context = self._context(domain, parent.ms)
        macro_open = sum(self.recent) < 20 and self.total_macro < (draws + 1) // 5
        macro_eligible = tuple(
            k for k in range(MACRO, len(KINDS)) if macro_open and context.sources(k)
        )
        peers = (indices[2], indices[3]) if 2 in legal else ()
        macro_eligible = self._order_macro_menu(
            domain, members, parent, peers, context, draws, macro_eligible
        )
        late = self.late_ops
        virtual = False
        eligible_late: tuple[str, ...] = ()
        if late is not None and macro_open and not macro_eligible:
            eligible_late = late.legal(domain, members, parent, peers)
            if eligible_late:
                macro_eligible = (MACRO,)
                virtual = True
        operators = (*context.micro, *macro_eligible)
        if not operators:
            self.latest = None
            self.recent.append(False)
            return SpatialProposal(parent, "micro", None, parent_point_origin=origin)
        if self.collect:
            for i in legal:
                self.coverage[f"parent_opportunity/{NAMES[i]}"] += 1
            for k in operators:
                self.coverage[f"operator_opportunity/{KINDS[k]}"] += 1
        micro_weight = sum(OPERATORS[i][1] for i in context.micro)
        macro_mass = 0.12 if self.mode != "actor" else 0.006
        if not context.micro:
            macro_mass = 1.0
        prior = [
            (
                (1.0 - macro_mass) * OPERATORS[i][1] / micro_weight
                if i < MACRO
                else macro_mass / len(macro_eligible)
            )
            for i in operators
        ]
        second = _sample(self.scores[1], operators, prior, exploring, rng)
        kind = self._order_operator(second.value, context)
        choices: tuple[Choice, ...] = (first, second)
        macro = kind >= MACRO
        self.recent.append(macro)
        self.total_macro += int(macro)
        if macro:
            custom = self._order_macro(kind, domain, members, parent, peers)
            if custom is not None:
                return replace(custom, parent_point_origin=origin)
        if late is not None and macro and (virtual or late.rng.random() < 0.5):
            if virtual:
                late.counts["virtual_late_slot_draws"] += 1
            else:
                eligible_late = late.legal(domain, members, parent, peers)
            if eligible_late:
                proposed = late.propose(
                    late.rng.choice(eligible_late), domain, members, parent, peers
                )
                return replace(proposed, parent_point_origin=origin)
            late.counts["late_fallback_to_legacy"] += 1
        name = KINDS[kind]
        receiver = None
        if not macro:
            if kind == 3:
                moves = domain._group_move(parent.ms, rng)
            elif kind == 4:
                moves = domain._block_swap(parent.ms, rng)
            else:
                moves = domain._single(name, parent.ms, rng)
        else:
            sources = context.sources(kind)
            a = _sample(self.scores[2], sources, [1.0] * len(sources), exploring, rng)
            src = self.regions[a.value]
            destinations = context.receivers(kind, src)
            b = _sample(
                self.scores[3],
                destinations,
                [
                    1.0 / max(1e-6, domain.region_tariff_proxy[self.regions[i]])
                    for i in destinations
                ],
                exploring,
                rng,
            )
            receiver = self.regions[b.value]
            f = _sample(self.scores[4], (0, 1, 2), [1.0, 1.0, 1.0], exploring, rng)
            choices = (*choices, a, b, f)
            moves = self._macro(
                domain, parent.ms, context, kind, src, receiver, RATIOS[f.value], macro_rng
            )
        mutation = apply_moves(domain.problem, parent.ms, name, moves)
        if self.collect:
            self.latest = Draw(
                draws // BLOCK,
                choices,
                mix_logp(sum(c.actor_logp for c in choices), sum(c.rule_logp for c in choices)),
                macro,
            )
            if mutation is not None:
                self.coverage[f"parent_label/{NAMES[first.value]}"] += 1
                self.coverage[f"operator_label/{name}"] += 1
        return SpatialProposal(
            parent,
            "macro" if macro else "micro",
            mutation,
            (name,) if mutation is None else (),
            receiver,
            parent_point_origin=origin,
        )

    def _macro(
        self,
        domain: SpatialDomain,
        parent: MS,
        context: Routes,
        kind: int,
        src: int,
        dst: int,
        fraction: float,
        rng: random.Random,
    ) -> dict[int, Pair]:
        if kind != MACRO + 2:
            rows = context.transfer[src, dst] if kind == MACRO else list(context.colocate[src])
            ranked = sorted(rows, key=lambda j: (-domain.work[j], rng.random()))
            chosen = ranked[: max(2, math.ceil(fraction * len(ranked)))]
            if kind == MACRO + 1:
                return {j: context.colocate[src][j] for j in chosen}
            return {j: rng.choice(domain.groups[j][dst]) for j in chosen}
        rows = context.balance[src]
        ranked = sorted(rows, key=lambda j: (-domain.work[j], rng.random()))
        load = context.load.copy()
        moved = {}
        for j in ranked:
            p, d = parent[2 * j : 2 * j + 2]
            job = domain.problem.jobs[j]
            weights = (
                job.prefill.duration * job.prefill.compute,
                job.decode.duration * job.decode.compute,
            )
            load[p] -= weights[0]
            load[d] -= weights[1]

            def score(route: Pair) -> float:
                a, b = route
                x, y = weights
                return 2 * (load[a] * x + load[b] * y) + (2 * x * y if a == b else 0.0)

            a, b = min(
                domain.groups[j][src], key=lambda route: (score(route), route != (p, d), route)
            )
            load[a] += weights[0]
            load[b] += weights[1]
            if (a, b) != (p, d):
                moved[j] = (a, b)
            if len(moved) >= max(2, math.ceil(fraction * len(rows))):
                break
        return moved if len(moved) >= 2 else {}

    def observe(self, row: dict[str, Any], front: list[Point]) -> None:
        """Consume only completed search transactions; no wall clock enters state."""
        self.front = front
        self.observations.append(
            (
                row.get("front_changed", False),
                row["outcome"] == "duplicate",
                row.get("exact_work_windows", 0),
                row["outcome"] == "empty",
                row["outcome"] == "retained",
            )
        )
        if self.collect and self.latest is not None:
            self.draws.append(self.latest)
