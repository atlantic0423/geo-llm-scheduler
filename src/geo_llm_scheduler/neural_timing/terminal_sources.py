"""Pure source selection for opt-in terminal frontier handoff."""

from __future__ import annotations

import math
from collections.abc import Sequence

from geo_llm_scheduler.domain.models import Candidate
from geo_llm_scheduler.lsv2.polish_selection import physical_key
from geo_llm_scheduler.neural_timing.curve_union import Frame, local_front


def frontier_owners(candidates: Sequence[Candidate]) -> tuple[int, ...]:
    """Return one deterministic physical owner per nondominated objective, by Flow."""
    owners: dict[tuple[float, float], tuple[int, tuple]] = {}
    for i, point in enumerate(candidates):
        if not point.evaluation.feasible:
            continue
        objective = point.evaluation.objectives
        key = (*physical_key(point), point.genotype.os)
        current = owners.get(objective)
        if current is None or key < current[1]:
            owners[objective] = i, key
    return tuple(owners[p][0] for p in local_front(tuple(owners)))


def prioritized_frontier(
    candidates: Sequence[Candidate], *, tight: bool = False
) -> tuple[int, ...]:
    """Visit endpoints, largest gaps and a middle target before other front owners."""
    owners = frontier_owners(candidates)
    if not owners:
        return ()
    front = [candidates[i].evaluation.objectives for i in owners]
    frame = Frame.fit(front)
    normalized = [frame.project(p) for p in front]
    gaps = sorted(
        range(len(front) - 1), key=lambda i: (-math.dist(normalized[i], normalized[i + 1]), i)
    )
    order = [0, len(front) - 1]
    if gaps:
        order.extend((gaps[0], gaps[0] + 1))
    if tight:
        anchor = front[0][0]
        near = [i for i in range(1, len(front)) if front[i][0] <= 1.05 * anchor]
        if near:
            order.append(min(near, key=lambda i: (front[i][1], front[i][0])))
    order.append(len(front) // 2)
    for i in gaps[1:]:
        order.extend((i, i + 1))
    return tuple(owners[i] for i in dict.fromkeys((*order, *range(len(front)))))
