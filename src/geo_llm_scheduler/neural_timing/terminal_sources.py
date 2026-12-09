"""Pure source selection for opt-in terminal frontier handoff."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from geo_llm_scheduler.domain.models import Candidate
from geo_llm_scheduler.lsv2.polish_selection import physical_key
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point
from geo_llm_scheduler.utils.numeric import TOL, close, less


def same_target(a: Point, b: Point) -> bool:
    """Compare two objective vectors in their physical units."""
    return close(a[0], b[0], TOL.time) and close(a[1], b[1], TOL.cost)


def _physical_order(c: Candidate) -> tuple:
    return *physical_key(c), c.genotype.os


def _frontier_buckets(candidates: Sequence[Candidate]) -> list[tuple[Point, list[int]]]:
    """Group against fixed anchors and filter two-objective tolerance dominance."""
    equal: dict[Point, list[int]] = {}
    for i, c in enumerate(candidates):
        if c.evaluation.feasible:
            equal.setdefault(c.evaluation.objectives, []).append(i)

    buckets: list[tuple[Point, list[int]]] = []
    active = 0
    for point in sorted(equal):
        while active < len(buckets) and not close(point[0], buckets[active][0][0], TOL.time):
            active += 1
        for j in range(active, len(buckets)):
            if same_target(point, buckets[j][0]):
                buckets[j][1].extend(equal[point])
                break
        else:
            buckets.append((point, equal[point]))

    # An earlier distinct Flow can dominate with a tolerance-equal bill.
    # A tolerance-equal Flow on either side can dominate with a strictly lower bill.
    front = []
    first_close = 0
    distinct_min = math.inf
    prefix_min = math.inf
    for j, (point, members) in enumerate(buckets):
        flow, bill = point
        while first_close < j and less(buckets[first_close][0][0], flow, TOL.time):
            distinct_min = min(distinct_min, buckets[first_close][0][1])
            first_close += 1
        dominated = less(prefix_min, bill, TOL.cost) or close(distinct_min, bill, TOL.cost)
        if not dominated:
            for k in range(j + 1, len(buckets)):
                other = buckets[k][0]
                if not close(other[0], flow, TOL.time):
                    break
                if less(other[1], bill, TOL.cost):
                    dominated = True
                    break
        if not dominated:
            front.append((point, members))
        prefix_min = min(prefix_min, bill)
    return front


def frontier_owners(candidates: Sequence[Candidate]) -> tuple[int, ...]:
    """Return the canonical physical owner of each tolerance-front bucket, by Flow."""
    return tuple(
        min(members, key=lambda i: _physical_order(candidates[i]))
        for _, members in _frontier_buckets(candidates)
    )


def _priority(front: Sequence[Point], tight: bool) -> tuple[int, ...]:
    if not front:
        return ()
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
    return tuple(dict.fromkeys((*order, *range(len(front)))))


def prioritized_frontier(
    candidates: Sequence[Candidate], *, tight: bool = False
) -> tuple[int, ...]:
    """Visit one owner per tolerance bucket, with endpoints, gaps and center first."""
    buckets = _frontier_buckets(candidates)
    return tuple(
        min(buckets[i][1], key=lambda j: _physical_order(candidates[j]))
        for i in _priority([point for point, _ in buckets], tight)
    )


def pass1_sources(
    candidates: Sequence[Candidate], alternatives: int, *, tight: bool = False
) -> tuple[tuple[Point, int, int], ...]:
    """Return target, index and alternate rank, scheduling all primaries first."""
    buckets = _frontier_buckets(candidates)
    rows = []
    for b in _priority([point for point, _ in buckets], tight):
        point, members = buckets[b]
        owners: dict[tuple[int, ...], int] = {}
        for i in sorted(members, key=lambda j: _physical_order(candidates[j])):
            owners.setdefault(candidates[i].genotype.ms, i)
        indices = list(owners.values())
        if alternatives and len(indices) > 1:
            values = np.asarray(tuple(owners))
            chosen = [0]
            distances = np.count_nonzero(values != values[0], axis=1)
            for _ in range(min(alternatives, len(indices) - 1)):
                farthest = int(np.argmax(distances))
                if not distances[farthest]:
                    break
                chosen.append(farthest)
                np.minimum(
                    distances, np.count_nonzero(values != values[farthest], axis=1), out=distances
                )
        else:
            chosen = [0]
        rows.append(tuple((point, indices[j], rank) for rank, j in enumerate(chosen)))
    return tuple(row[rank] for rank in range(alternatives + 1) for row in rows if rank < len(row))
