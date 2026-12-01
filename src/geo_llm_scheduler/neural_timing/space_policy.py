"""Cost-aware macro proposals for the opt-in Pure-MS research arm."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from geo_llm_scheduler.neural_timing.curve_union import SkeletonCurve
from geo_llm_scheduler.neural_timing.spatial_moves import Mutation, Pair, SpatialDomain, apply_moves


@dataclass(frozen=True)
class SpatialProposal:
    """Parent, selected action family and any generated machine assignment."""

    parent: SkeletonCurve
    family: str
    mutation: Mutation | None
    empty: tuple[str, ...] = ()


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
        order = sorted(members, key=lambda c: (min(b for _, b in c.points), c.ms))
        parent = (
            order[0]
            if phase in (0, 1, 2, 4)
            else macro_rng.choice(order[: max(1, len(order) // 2)])
        )
        op = "regional_evacuation" if phase == 5 else "regional_concentration"
        moves = self._transfer(domain, parent, macro_rng, phase)
        return SpatialProposal(
            parent,
            "macro",
            apply_moves(domain.problem, parent.ms, op, moves),
            () if moves else (op,),
        )

    @staticmethod
    def _transfer(
        domain: SpatialDomain, parent: SkeletonCurve, rng: random.Random, phase: int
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
        for sink in sinks:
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
