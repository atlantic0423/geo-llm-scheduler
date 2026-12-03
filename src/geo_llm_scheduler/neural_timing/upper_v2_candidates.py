"""Bounded, scorer-independent concrete proposals for upper-v2."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from random import Random

import numpy as np

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.neural_timing.curve_union import SkeletonCurve, local_front
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal
from geo_llm_scheduler.neural_timing.spatial_moves import Pair, SpatialDomain, apply_moves

BLOCK = 32
KINDS = (
    "micro_delegate",
    "targeted_cross_micro",
    "macro_transfer_balanced",
    "macro_evacuate_heavy",
    "macro_colocate_intra",
    "macro_balance_intra",
)


@dataclass(frozen=True)
class Parent:
    """A real library member with independent geometry roles."""

    curve: SkeletonCurve
    fastest: bool
    lowest_bill: bool
    gap_left: bool
    gap_right: bool
    diverse: bool


@dataclass(frozen=True)
class Option:
    """One legal menu entry, including first-owner dispatch provenance."""

    parent: int
    kind: int
    proposal: SpatialProposal
    changed: tuple[int, ...]

    @property
    def child(self) -> MS | None:
        """Physical child identity, absent only for the empty sentinel."""
        move = self.proposal.mutation
        return move.ms if move is not None else None


def select_parents(members: Sequence[SkeletonCurve]) -> tuple[tuple[Parent, ...], float, float]:
    """Return the ordered parents, largest gap and mean job-route distance."""
    if not members or any(len(c.points) != 1 for c in members):
        raise ValueError("The upper-v2 library must contain singleton EST curves")
    assignments = np.asarray([c.ms for c in members])
    differ = assignments[:, None, :] != assignments[None, :, :]
    distances = np.count_nonzero(differ[..., ::2] | differ[..., 1::2], axis=2)
    count = len(members)
    mean_distance = float(distances.sum()) / max(
        1, count * (count - 1) * (assignments.shape[1] // 2)
    )
    points = [c.points[0] for c in members]
    fast = min(range(count), key=lambda i: (*points[i], members[i].ms))
    cheap = min(range(count), key=lambda i: (*points[i][::-1], members[i].ms))
    front = local_front(points)
    left = right = None
    gap = 0.0
    if len(front) > 1:
        sx = max(1.0, front[-1][0] - front[0][0])
        sy = max(1e-9, front[0][1] - front[-1][1])
        gaps = [(b[0] - a[0]) / sx + (a[1] - b[1]) / sy for a, b in zip(front, front[1:])]
        i = gaps.index(max(gaps))
        gap = gaps[i]
        left, right = (
            min((j for j in range(count) if points[j] == pt), key=lambda j: members[j].ms)
            for pt in (front[i], front[i + 1])
        )
    unique: dict[MS, int] = {}
    for index in (fast, cheap, left, right):
        if index is not None:
            unique.setdefault(members[index].ms, index)
    fills = set()
    while len(unique) < min(4, len({c.ms for c in members})):
        chosen = tuple(unique.values())
        index = min(
            (i for i in range(count) if members[i].ms not in unique),
            key=lambda j: (-min(distances[j, i] for i in chosen), members[j].ms),
        )
        unique[members[index].ms] = index
        fills.add(index)
    return (
        tuple(
            Parent(members[i], i == fast, i == cheap, i == left, i == right, i in fills)
            for i in unique.values()
        ),
        gap,
        mean_distance,
    )


class CandidateMenu:
    """Canonical static route views and the shared upper-v2 candidate generator."""

    def __init__(self, problem: ProblemInstance) -> None:
        machine_keys: list[list[int]] = [[] for _ in problem.regions]
        for i, machine in enumerate(problem.instances):
            machine_keys[machine.region].append(i)
        # Empty regions have no routes; their relative order cannot affect an action.
        order = tuple(sorted(range(len(problem.regions)), key=lambda i: tuple(machine_keys[i])))
        ranks = {region: i for i, region in enumerate(order)}
        self.region_labels = order
        canonical = replace(
            problem,
            regions=tuple(problem.regions[i] for i in order),
            instances=tuple(replace(m, region=ranks[m.region]) for m in problem.instances),
        )
        self.domain = SpatialDomain(canonical)
        domain = self.domain
        domain.routes = tuple(tuple(sorted(routes)) for routes in domain.routes)
        domain.groups = tuple(
            dict(sorted(domain._group(routes).items())) for routes in domain.routes
        )
        self.colocated = tuple(
            {r: tuple(pair for pair in pairs if pair[0] == pair[1]) for r, pairs in g.items()}
            for g in domain.groups
        )
        self.op_work = tuple(
            canonical.profile(o).compute * canonical.profile(o).duration
            for o in range(canonical.operation_count)
        )

    def loads(self, ms: MS) -> list[float]:
        """Accumulate compute-duration weights in original operation order."""
        result = [0.0] * len(self.domain.regions)
        for i, m in enumerate(ms):
            result[m] += self.op_work[i]
        return result

    def continuation(self, members: Sequence[SkeletonCurve], rng: Random) -> SpatialProposal:
        """Run a scored-head-independent micro draw on the current uniform library."""
        parent = members[rng.randrange(len(members))]
        mutation, empty = self.domain.propose(parent.ms, rng)
        return SpatialProposal(parent, "micro", mutation, empty)

    def build(self, parents: Sequence[Parent], block: int, root_seed: int) -> tuple[Option, ...]:
        """Materialize at most four delegates, two crosses and two macros."""
        p = len(parents)
        options: list[Option] = []

        def rng(slot: int, i: int) -> Random:
            return Random(derive(root_seed, block, slot, parents[i].curve.ms))

        for i, parent in enumerate(parents):
            move, empty = self.domain.propose(parent.curve.ms, rng(i, i))
            if move is not None:
                self._add(
                    options,
                    parents,
                    i,
                    0,
                    move.operator,
                    {j: (move.ms[2 * j], move.ms[2 * j + 1]) for j in move.touched},
                    empty=empty,
                )
        for offset in range(min(2, p)):
            i = (block + offset) % p
            moves = self._cross(parents[i].curve.ms, rng(4 + offset, i))
            self._add(options, parents, i, 1, KINDS[1], moves)
        for offset in range(2):
            i = (block + offset) % p
            kind = 2 + (block + offset) % 4
            moves, receiver = self._macro(parents[i].curve.ms, kind, block, rng(6 + offset, i))
            self._add(options, parents, i, kind, KINDS[kind], moves, receiver=receiver)
        if options:
            return tuple(options)
        return (Option(0, 0, SpatialProposal(parents[0].curve, "micro", None), ()),)

    def _add(
        self,
        options: list[Option],
        parents: Sequence[Parent],
        i: int,
        kind: int,
        operator: str,
        moves: dict[int, Pair],
        *,
        empty: tuple[str, ...] = (),
        receiver: int | None = None,
    ) -> None:
        parent = parents[i].curve
        effective = {
            j: pair for j, pair in sorted(moves.items()) if parent.ms[2 * j : 2 * j + 2] != pair
        }
        if len(effective) < (2 if kind >= 2 else 1):
            return
        mutation = apply_moves(self.domain.problem, parent.ms, operator, effective)
        assert mutation is not None
        if not self.domain.valid(mutation.ms) or any(o.child == mutation.ms for o in options):
            return
        changed = tuple(
            index
            for j in mutation.touched
            for index in (2 * j, 2 * j + 1)
            if parent.ms[index] != mutation.ms[index]
        )
        label = self.region_labels[receiver] if receiver is not None else None
        proposal = SpatialProposal(
            parent,
            "macro" if kind >= 2 else "micro",
            mutation,
            empty,
            label,
            kind - 2 if kind >= 2 else None,
        )
        options.append(Option(i, kind, proposal, changed))

    def _cross(self, ms: MS, rng: Random) -> dict[int, Pair]:
        domain = self.domain
        eligible = [
            (j, targets)
            for j, row in enumerate(domain.groups)
            if (targets := tuple(region for region in row if region != domain.regions[ms[2 * j]]))
        ]
        if not eligible:
            return {}
        job, targets = rng.choice(eligible)
        return {job: rng.choice(domain.groups[job][rng.choice(targets)])}

    def _macro(
        self, ms: MS, kind: int, block: int, rng: Random
    ) -> tuple[dict[int, Pair], int | None]:
        rows, receiver = self._macro_jobs(ms, kind, rng)
        if receiver is None:
            return {}, None
        fraction = (0.25, 0.60, 0.90)[(block // 4) % 3]
        target = min(len(rows), max(2, math.ceil(fraction * len(rows))))
        if kind == 3:
            target = len(rows)
        order = sorted(rows, key=lambda j: (-self.domain.work[j], j))
        load = self.loads(ms)
        moves = {}
        for j in order if kind == 5 else order[:target]:
            incumbent = (ms[2 * j], ms[2 * j + 1])
            wp, wd = self.op_work[2 * j : 2 * j + 2]
            routes = (self.colocated if kind == 4 else self.domain.groups)[j][receiver]
            if kind >= 4:
                load[incumbent[0]] -= wp
                load[incumbent[1]] -= wd
            routes = _shortlist(routes, block + j, incumbent if kind == 5 else None)
            pair = _receiver_route(
                routes,
                load,
                wp,
                wd,
                self.domain.problem.jobs[j].kv_delay,
                incumbent,
                balance=kind == 5,
            )
            load[pair[0]] += wp
            load[pair[1]] += wd
            if pair != incumbent:
                moves[j] = pair
            if len(moves) == target:
                break
        return moves, receiver

    def _macro_jobs(self, ms: MS, kind: int, rng: Random) -> tuple[list[int], int | None]:
        d = self.domain
        by_region: dict[int, list[int]] = {r: [] for r in d.routing_regions}
        for j, p in enumerate(ms[::2]):
            by_region[d.regions[p]].append(j)
        if kind >= 4:
            eligible = []
            for r, jobs in by_region.items():
                if kind == 4:
                    rows = [j for j in jobs if ms[2 * j] != ms[2 * j + 1] and self.colocated[j][r]]
                else:
                    rows = [j for j in jobs if len(d.groups[j][r]) > 1]
                if len(rows) >= 2:
                    eligible.append((rows, r))
            return rng.choice(eligible) if eligible else ([], None)
        pairs = []
        for source, jobs in by_region.items():
            for sink in d.routing_regions:
                if sink == source:
                    continue
                rows = [j for j in jobs if sink in d.groups[j]]
                if len(rows) >= 2:
                    pairs.append((rows, sink, len(rows) / len(jobs)))
        if not pairs:
            return [], None
        if kind == 3:
            coverage = max(pair[2] for pair in pairs)
            pairs = [pair for pair in pairs if pair[2] == coverage]
        rows, sink, _ = rng.choice(pairs)
        return rows, sink


def _shortlist(routes: tuple[Pair, ...], first: int, incumbent: Pair | None) -> tuple[Pair, ...]:
    if len(routes) <= 8:
        return routes
    index = first % len(routes)
    selected = (routes[index:] + routes[:index])[:8]
    if incumbent is not None and incumbent not in selected:
        selected = (*selected[:7], incumbent)
    return tuple(sorted(selected))


def _receiver_route(
    routes: tuple[Pair, ...],
    load: list[float],
    wp: float,
    wd: float,
    kv: float,
    incumbent: Pair,
    *,
    balance: bool,
) -> Pair:
    def key(pair: Pair) -> tuple[float, bool, Pair]:
        p, d = pair
        if balance:
            # The common sum of squared added operation weights cancels across routes.
            score = 2 * (load[p] * wp + load[d] * wd + (wp * wd if p == d else 0.0))
        else:
            score = load[p] + wp + wd if p == d else max(load[p] + wp, load[d] + wd) + kv
        return score, balance and pair != incumbent, pair

    return min(routes, key=key)
