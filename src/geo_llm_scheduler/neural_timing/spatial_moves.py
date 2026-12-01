"""Legal MS-only initialization and the five Step 3 spatial proposals."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.pools import MS, PoolEntry, _bill4_ms, legal_paths, random_ms

Pair = tuple[int, int]
OPERATORS = (
    ("cross_region", 25),
    ("within_region", 20),
    ("toggle_colocation", 20),
    ("group_move", 25),
    ("block_swap", 10),
)


@dataclass(frozen=True)
class Mutation:
    """One structural proposal and effective move diagnostics."""

    ms: MS
    operator: str
    touched: tuple[int, ...]
    kv_delta_seconds: float


def apply_moves(
    problem: ProblemInstance, parent: MS, operator: str, moves: Mapping[int, Pair]
) -> Mutation | None:
    """Apply non-overlapping job routes and record the change in KV delay."""
    if not moves:
        return None
    proposal = list(parent)
    delta = 0.0
    for j, (p, d) in moves.items():
        delta += ((p != d) - (parent[2 * j] != parent[2 * j + 1])) * problem.jobs[j].kv_delay
        proposal[2 * j : 2 * j + 2] = (p, d)
    return Mutation(tuple(proposal), operator, tuple(sorted(moves)), delta)


class SpatialDomain:
    """Instance-local legal route tables and deterministic proposal support."""

    def __init__(self, problem: ProblemInstance) -> None:
        self.problem = problem
        self.routes = legal_paths(problem)
        if not all(self.routes):
            raise ValueError("An instance has a job without an eligible regional pair")
        regions = tuple(machine.region for machine in problem.instances)
        self.regions = regions
        self.groups = tuple(self._group(pairs) for pairs in self.routes)
        self.routing_regions = tuple(sorted({r for row in self.groups for r in row}))
        self.region_tariff_proxy = {
            r: sum((t.end - t.start) * t.price for t in data.tariffs)
            / sum(t.end - t.start for t in data.tariffs)
            for r, data in enumerate(problem.regions)
        }
        self.active = tuple(i for i, routes in enumerate(self.routes) if len(routes) > 1)
        self.machine_count = Counter(regions)
        self.vram_scale = max(1.0, *(machine.vram for machine in problem.instances))
        self.capacity = tuple(
            (
                max(j.prefill.compute, j.decode.compute),
                max(j.prefill.vram, j.decode.vram) / self.vram_scale,
            )
            for j in problem.jobs
        )
        self.wave = tuple(int(job.release // 900) for job in problem.jobs)
        self.work = tuple(
            job.prefill.duration * job.prefill.compute + job.decode.duration * job.decode.compute
            for job in problem.jobs
        )

    def _group(self, routes: tuple[Pair, ...]) -> dict[int, tuple[Pair, ...]]:
        by_region: dict[int, list[Pair]] = {}
        for pair in routes:
            by_region.setdefault(self.regions[pair[0]], []).append(pair)
        return {k: tuple(v) for k, v in by_region.items()}

    def valid(self, ms: MS) -> bool:
        """Check the exact allowed assignment domain without constructing timing."""
        return len(ms) == 2 * len(self.routes) and all(
            (ms[2 * j], ms[2 * j + 1]) in routes for j, routes in enumerate(self.routes)
        )

    def orthogonal(self, previous: set[MS], rng: random.Random) -> MS:
        """Favor colocation and underrepresented regional workloads among existing seeds."""
        historical: Counter[int] = Counter()
        for ms in previous:
            historical.update(self.regions[m] for m in ms[::2])
        assigned: Counter[int] = Counter()
        jobs = list(range(len(self.routes)))
        rng.shuffle(jobs)
        result = [0] * (2 * len(jobs))
        for j in jobs:
            available = self.routes[j]
            colocated = tuple((p, d) for p, d in available if p == d)
            options = colocated or available
            by_region = self._group(options)
            region = min(
                sorted(by_region),
                key=lambda r: (
                    historical[r] / self.machine_count[r] + assigned[r] / self.machine_count[r],
                    rng.random(),
                ),
            )
            assigned[region] += 1
            result[2 * j : 2 * j + 2] = rng.choice(by_region[region])
        return tuple(result)

    def _single(self, name: str, parent: MS, rng: random.Random) -> dict[int, Pair]:
        jobs = list(self.active)
        rng.shuffle(jobs)
        for j in jobs:
            p, d = parent[2 * j : 2 * j + 2]
            here = self.regions[p]
            if name == "cross_region":
                alternatives = [r for r in self.groups[j] if r != here]
                if alternatives:
                    return {j: rng.choice(self.groups[j][rng.choice(alternatives)])}
                continue
            options = self.groups[j][here]
            if name == "toggle_colocation":
                other = [(a, b) for a, b in options if (a == b) != (p == d)]
            else:
                other = [(a, b) for a, b in options if (a, b) != (p, d)]
                one = [(a, b) for a, b in other if (a == p) != (b == d)]
                if one and rng.random() < 0.5:
                    other = one
            if other:
                return {j: rng.choice(other)}
        return {}

    def _neighbors(self, seed: int, allowed: list[int], rng: random.Random) -> list[int]:
        a, b = self.capacity[seed]
        nearby = [i for i in allowed if abs(self.wave[i] - self.wave[seed]) <= 1 and i != seed]

        def score(j: int) -> tuple[float, float, float]:
            c, d = self.capacity[j]
            # Large pressure in orthogonal resources is useful when the target
            # resource calendar decides whether the final jobs can overlap.
            return (abs(self.wave[j] - self.wave[seed]), a * c + b * d, rng.random())

        return [seed, *sorted(nearby, key=score)]

    def _group_move(self, parent: MS, rng: random.Random) -> dict[int, Pair]:
        candidates = list(self.active)
        rng.shuffle(candidates)
        for seed in candidates[:12]:
            original = self.regions[parent[2 * seed]]
            destinations = [r for r in self.groups[seed] if r != original]
            rng.shuffle(destinations)
            for target in destinations:
                allowed = [
                    j
                    for j in self.active
                    if target in self.groups[j] and self.regions[parent[2 * j]] != target
                ]
                nearby = self._neighbors(seed, allowed, rng)
                if len(nearby) < 2:
                    continue
                n = len(self.routes)
                limit = rng.choice(
                    (2, 3, 4)
                    if rng.random() < 0.5
                    else (8, 12, max(2, round(0.2 * n)), max(2, round(0.4 * n)))
                )
                return {j: rng.choice(self.groups[j][target]) for j in nearby[:limit]}
        return {}

    def _block_swap(self, parent: MS, rng: random.Random) -> dict[int, Pair]:
        members: dict[int, list[int]] = {}
        for j, machine in enumerate(parent[::2]):
            members.setdefault(self.regions[machine], []).append(j)
        if len(members) < 2:
            return {}
        pressure = {
            r: sum(self.work[j] for j in js) / self.machine_count[r] for r, js in members.items()
        }
        pairs = [
            (a, b)
            for a in sorted(members)
            for b in sorted(members)
            if a != b and pressure[a] >= pressure[b]
        ]
        rng.shuffle(pairs)
        pairs.sort(key=lambda pair: pressure[pair[0]] - pressure[pair[1]], reverse=True)
        for a, b in pairs[:8]:
            movers_a = [j for j in members[a] if b in self.groups[j]]
            movers_b = [j for j in members[b] if a in self.groups[j]]
            for _ in range(4):
                if min(len(movers_a), len(movers_b)) < 2:
                    break
                source = self._neighbors(rng.choice(movers_a), movers_a, rng)
                sink = self._neighbors(rng.choice(movers_b), movers_b, rng)
                count = min(len(source), len(sink), rng.choice((2, 4)))
                if count >= 2:
                    return {
                        **{j: rng.choice(self.groups[j][b]) for j in source[:count]},
                        **{j: rng.choice(self.groups[j][a]) for j in sink[:count]},
                    }
        return {}

    def propose(self, parent: MS, rng: random.Random) -> tuple[Mutation | None, tuple[str, ...]]:
        """Draw a weighted operator, renormalizing after bounded empty proposals."""
        if not self.valid(parent):
            raise ValueError("Illegal parent skeleton")
        remaining = list(OPERATORS)
        empty = []
        while remaining:
            kind = rng.choices([k for k, _ in remaining], [w for _, w in remaining])[0]
            if kind == "group_move":
                moves = self._group_move(parent, rng)
            elif kind == "block_swap":
                moves = self._block_swap(parent, rng)
            else:
                moves = self._single(kind, parent, rng)
            if not moves:
                empty.append(kind)
                remaining = [(k, w) for k, w in remaining if k != kind]
                continue
            return apply_moves(self.problem, parent, kind, moves), tuple(empty)
        return None, tuple(empty)


def initial_skeletons(
    domain: SpatialDomain,
    engine: BatchEngine,
    rng: random.Random,
    check: Callable[[], None],
    on_bill_exact: Callable[[], None],
) -> Iterator[PoolEntry]:
    """Gather four distinct seeds per source when available, then refill by region."""
    seen: set[MS] = set()
    for source in ("flow", "bill4", "orthogonal", "stratified_random"):
        gathered = 0
        for trial in range(8):
            if gathered == 4:
                break
            check()
            if source == "flow":
                ms = engine.guide_bill(rng, 1.0).ms
            elif source == "bill4":
                try:
                    ms = _bill4_ms(
                        domain.problem,
                        engine,
                        rng,
                        trial,
                        before_trial=check,
                        on_exact=on_bill_exact,
                    )
                except RuntimeError:
                    break
            elif source == "orthogonal":
                ms = domain.orthogonal(seen, rng)
            else:
                ms = random_ms(domain.problem, domain.routes, rng, by_region=True)
            if ms in seen:
                continue
            seen.add(ms)
            gathered += 1
            yield PoolEntry(ms, source)
    for _ in range(64):
        if len(seen) >= 16:
            break
        check()
        ms = random_ms(domain.problem, domain.routes, rng, by_region=True)
        if ms not in seen:
            seen.add(ms)
            yield PoolEntry(ms, "refill")
