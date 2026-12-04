"""Exact owner-aware two-objective geometry for the spatial skeleton library."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from geo_llm_scheduler.neural_timing.pools import MS

Point = tuple[float, float]


def local_front(points: Sequence[Point]) -> tuple[Point, ...]:
    """Discard dominated points only within the supplied owner's curve."""
    front = []
    best = math.inf
    for x, y in sorted(set(points)):
        if y < best:
            front.append((x, y))
            best = y
    return tuple(front)


class _Minima:
    """Indexed decrease-key heap. The second minimum is one of the root's children."""

    def __init__(self, n: int, reference_bill: float) -> None:
        self.heap = list(range(n))
        self.position = list(range(n))
        self.value = [reference_bill] * n
        self.reference_bill = reference_bill

    def lower(self, owner: int, bill: float) -> None:
        if bill >= self.value[owner]:
            return
        self.value[owner] = bill
        i = self.position[owner]
        while i:
            parent = (i - 1) // 2
            other = self.heap[parent]
            if (self.value[other], other) <= (bill, owner):
                break
            self.heap[i] = other
            self.position[other] = i
            i = parent
        self.heap[i] = owner
        self.position[owner] = i

    def first_two(self) -> tuple[int, float, float]:
        owner = self.heap[0]
        second = min((self.value[j] for j in self.heap[1:3]), default=self.reference_bill)
        return owner, self.value[owner], second


def union_contributions(
    curves: Sequence[Sequence[Point]],
    reference: Point,
) -> tuple[float, tuple[float, ...]]:
    """Return union HV and each curve's exact removal loss in one sweep.

    Repeated coordinates held by different owners are independent events. The
    second minimum includes owners whose points are currently globally covered.
    """
    if not all(math.isfinite(value) for value in reference):
        raise ValueError("Finite HV reference required")
    if not curves:
        return 0.0, ()
    events = sorted((x, owner, y) for owner, points in enumerate(curves) for x, y in points)
    if any(
        not (math.isfinite(x) and math.isfinite(y) and x <= reference[0] and y <= reference[1])
        for x, _, y in events
    ):
        raise ValueError("The shared reference must dominate every curve point")
    losses = [0.0] * len(curves)
    minima = _Minima(len(curves), reference[1])
    volume = 0.0
    i = 0
    while i < len(events):
        x = events[i][0]
        while i < len(events) and events[i][0] == x:
            _, owner, y = events[i]
            minima.lower(owner, y)
            i += 1
        width = (events[i][0] if i < len(events) else reference[0]) - x
        owner, bottom, second = minima.first_two()
        volume += width * (reference[1] - bottom)
        losses[owner] += width * (second - bottom)
    return volume, tuple(losses)


@dataclass(frozen=True)
class Frame:
    """One immutable instance-wide affine scale with an expandable upper reference."""

    low: Point
    span: Point
    reference: Point = (1.1, 1.1)

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (*self.low, *self.span, *self.reference)):
            raise ValueError("Nonfinite common frame")
        if min(*self.span, *self.reference) <= 0:
            raise ValueError("Positive frame scales and reference required")

    @classmethod
    def fit(cls, points: Sequence[Point]) -> Frame:
        """Calibrate both axes on common starting curves."""
        if not points or not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
            raise ValueError("Frame requires nonempty finite calibration points")
        a, b = zip(*points, strict=True)
        low = (min(a), min(b))
        span = ((max(a) - low[0]) or 1.0, (max(b) - low[1]) or 1.0)
        return cls(low, span)

    def project(self, point: Point) -> Point:
        """Map one physical point into this common scale without clipping."""
        return ((point[0] - self.low[0]) / self.span[0], (point[1] - self.low[1]) / self.span[1])

    def cover(self, points: Sequence[Point]) -> Frame:
        """Double each upper axis as needed before either library is scored."""
        if not points:
            return self
        x, y = zip(*(self.project(p) for p in points), strict=True)
        ref = list(self.reference)
        for a, high in enumerate((max(x), max(y))):
            if not math.isfinite(high):
                raise ValueError("Nonfinite normalized point")
            while ref[a] < high:
                ref[a] *= 2
            if not math.isfinite(ref[a]):
                raise ValueError("HV range is too large")
        return Frame(self.low, self.span, (ref[0], ref[1]))


@dataclass(frozen=True)
class SkeletonCurve:
    """Pool identity and its own nondominated objectives. Timing stays in the archive."""

    ms: MS
    points: tuple[Point, ...]

    def source_for(self, point: Point | None) -> str | None:
        """Return provenance if the curve was built with per-point sources."""
        return None


@dataclass(frozen=True)
class CertifiedSkeletonCurve(SkeletonCurve):
    """Exact multiview objectives with immutable origin records for surviving points."""

    point_origin: tuple[tuple[Point, str], ...]

    def source_for(self, point: Point | None) -> str | None:
        """Return EST, OS or shared provenance for the requested objective."""
        return next((source for candidate, source in self.point_origin if candidate == point), None)


@dataclass(frozen=True)
class LibraryChoice:
    """The next library, exact room-level scores, and the endpoint ownership audit."""

    members: tuple[SkeletonCurve, ...]
    frame: Frame
    removed: MS | None
    contributions: tuple[float, ...]
    protected: tuple[int, ...]


def _nearest_distance(ms: MS, other: Sequence[SkeletonCurve]) -> float:
    jobs = len(ms) // 2
    return min(
        sum(ms[i : i + 2] != item.ms[i : i + 2] for i in range(0, len(ms), 2)) / jobs
        for item in other
        if item.ms != ms
    )


def update_library(
    current: Sequence[SkeletonCurve],
    child: SkeletonCurve,
    frame: Frame,
    capacity: int,
    *,
    vectorized_distance: bool = False,
) -> LibraryChoice:
    """Score the union and keep the original nearest-neighbor tie-break on job pairs."""
    if capacity < 2 or len(current) > capacity or not child.points:
        raise ValueError("Invalid library size or empty child")
    temporary = (*current, child)
    if len({c.ms for c in temporary}) != len(temporary) or len({len(c.ms) for c in temporary}) != 1:
        raise ValueError("Library requires distinct skeletons on the same problem")
    frame = frame.cover([point for item in temporary for point in item.points])
    curves = [tuple(frame.project(p) for p in item.points) for item in temporary]
    _, contributions = union_contributions(curves, frame.reference)
    protected = tuple(
        sorted(
            {
                min(
                    range(len(temporary)), key=lambda j: (min(p[a] for p in temporary[j].points), j)
                )
                for a in (0, 1)
            }
        )
    )
    if len(temporary) <= capacity:
        return LibraryChoice(temporary, frame, None, contributions, protected)
    removable = [j for j in range(len(temporary)) if j not in protected]
    minimum = min(contributions[j] for j in removable)
    tied = [
        j for j in removable if math.isclose(contributions[j], minimum, rel_tol=1e-9, abs_tol=1e-12)
    ]
    if vectorized_distance and len(child.ms) % 2 == 0 and child.ms:
        if len(tied) == 1:
            evict = tied[0]
        else:
            assignments = np.asarray([curve.ms for curve in temporary])
            differences = assignments[tied, None, :] != assignments[None, :, :]
            # Job distance is the count of pairs where either P or D differs.
            # Every row has the same divisor, so integer comparison preserves ties.
            distances = np.count_nonzero(differences[..., ::2] | differences[..., 1::2], axis=2)
            distances[np.arange(len(tied)), tied] = len(child.ms)
            nearest = dict(zip(tied, distances.min(axis=1), strict=True))
            evict = min(tied, key=lambda j: (nearest[j], temporary[j].ms))
    else:
        evict = min(
            tied, key=lambda j: (_nearest_distance(temporary[j].ms, temporary), temporary[j].ms)
        )
    members = tuple(c for j, c in enumerate(temporary) if j != evict)
    return LibraryChoice(members, frame, temporary[evict].ms, contributions, protected)
