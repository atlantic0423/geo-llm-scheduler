"""Full-variable 1B kernel extended to the phase-dependent PowerModel.

Provenance SHA256 of the original module:
82816dff42dbb300a716d0f12773ca30dc7fccc17be422149f9b33be58d1443d.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

from geo_llm_scheduler.domain.models import (
    EvaluationResult,
    Genotype,
    ProblemInstance,
    Region,
    Schedule,
)

WIN = 900.0
RADIUS = 900.0
EPS = 1e-6
ORDER_TOL = 2e-6
TIGHT = 1e-7
MU = 1e-9

Endpoint = tuple[int, int]
WindowEntry = tuple[int, Endpoint, float, float]
ModelTuple = tuple[
    NDArray[np.float64],
    Any,
    NDArray[np.float64],
    list[tuple[float | None, float | None]],
    list[tuple[Hashable, ...]],
    float,
]


def stamp(
    ep: Endpoint,
    starts: Sequence[float] | NDArray[np.float64],
    duration: Sequence[float] | NDArray[np.float64],
) -> float:
    """Return event timestamp (start when kind=1, end when kind=0)."""
    op, kind = ep
    return float(starts[op] if kind else starts[op] + duration[op])


@dataclass(frozen=True)
class Cell:
    """Frozen event-order and TOU/demand window cell for 1B linear programming."""

    orders: tuple[tuple[Endpoint, ...], ...]
    tail: int
    windows: tuple[WindowEntry, ...]
    strict: tuple[Any, ...] = ()


def orders_for(
    p: ProblemInstance, g: Genotype, s: Schedule, duration: Sequence[float]
) -> tuple[tuple[Endpoint, ...], ...]:
    """Compute per-machine sorted start/end event orders."""
    orders: list[list[Endpoint]] = [[] for _ in p.instances]
    for o, m in enumerate(g.ms):
        orders[m].extend(((o, 1), (o, 0)))
    return tuple(
        tuple(sorted(row, key=lambda ep: (stamp(ep, s.starts, duration), ep[1], ep[0])))
        for row in orders
    )


def active_coefficients(
    p: ProblemInstance, orders: Sequence[Sequence[Endpoint]]
) -> list[tuple[int, Endpoint, float]] | None:
    """Compute signed jumps and screen every positive-length resource prefix."""
    coeffs: list[tuple[int, Endpoint, float]] = []
    for m, row in enumerate(orders):
        server = p.instances[m]
        running: set[int] = set()
        for o, kind in row:
            before = bool(running)
            if kind:
                running.add(o)
                if (
                    math.fsum(p.profile(i).compute for i in running) > 1 + 1e-9
                    or math.fsum(p.profile(i).vram for i in running) > server.vram + 1e-9
                ):
                    return None
            elif o in running:
                running.remove(o)
            else:
                return None
            coeffs.append(
                (
                    server.region,
                    (o, kind),
                    p.floor_kw(m) * (int(before) - int(bool(running)))
                    + (-p.load_kw(o, m) if kind else p.load_kw(o, m)),
                )
            )
        assert not running
    return coeffs


def region_edges(region: Region, limit: float) -> list[float]:
    """Build sorted tariff and 900-second demand window breakpoints up to ``limit``."""
    end = region.tariffs[-1].end
    edges = {0.0, end, *(x.start for x in region.tariffs), *(x.end for x in region.tariffs)}
    edges.update(WIN * k for k in range(1, math.ceil(min(limit, end) / WIN) + 1) if WIN * k < end)
    return sorted(edges)


def initial_cell(
    p: ProblemInstance, g: Genotype, s: Schedule, release_internal: bool = True
) -> Cell | None:
    """Extract the initial event cell for one certified feasible schedule."""
    duration = tuple(p.profile(i).duration for i in range(p.operation_count))
    orders = orders_for(p, g, s, duration)
    tail = max(range(1, p.operation_count, 2), key=lambda o: s.starts[o] + duration[o])
    horizon = s.horizon(p)
    edges = [region_edges(r, horizon + RADIUS + WIN) for r in p.regions]
    coeffs = active_coefficients(p, orders)
    if coeffs is None:
        return None
    windows: list[WindowEntry] = []
    for r, ep, coef in coeffs:
        if coef or not release_internal:
            t = stamp(ep, s.starts, duration)
            i = min(len(edges[r]) - 2, bisect_right(edges[r], t) - 1)
            windows.append((r, ep, edges[r][i], edges[r][i + 1]))
    for r, boundary in enumerate(edges):
        i = min(len(boundary) - 2, bisect_right(boundary, horizon) - 1)
        windows.append((r, (tail, 2), boundary[i], boundary[i + 1]))
    return Cell(orders, tail, tuple(sorted(windows)))


def build_model(
    p: ProblemInstance,
    g: Genotype,
    s: Schedule,
    e: EvaluationResult,
    cap: float,
    cell: Cell,
    safe_gap: float = 0.0,
) -> ModelTuple | None:
    """Build the affine extension of the target cell even if the anchor is outside."""
    n = p.operation_count
    nr = len(p.regions)
    d = np.array([p.profile(i).duration for i in range(n)], dtype=np.float64)
    t = np.array(s.starts, dtype=np.float64)
    ends = t + d
    coeffs = active_coefficients(p, cell.orders)
    if coeffs is None:
        return None
    horizon = s.horizon(p)
    windows = {(r, ep): (lo, hi) for r, ep, lo, hi in cell.windows}
    # The strict crossing can belong to a tail endpoint or the machine endpoint.
    strict = cell.strict
    lower = np.maximum(-RADIUS, -t)
    upper: NDArray[Any] = np.full(n, RADIUS, dtype=np.float64)
    for region in p.regions:
        upper = np.minimum(upper, region.tariffs[-1].end - ends)
    obj = np.zeros(n + nr, dtype=np.float64)
    offsets = [
        np.zeros(math.ceil(min(horizon + RADIUS, r.tariffs[-1].end) / WIN), dtype=np.float64)
        for r in p.regions
    ]
    slopes: list[list[dict[int, float]]] = [[defaultdict(float) for _ in ws] for ws in offsets]
    row_i: list[int] = []
    col_j: list[int] = []
    vals: list[float] = []
    rhs_list: list[float] = []
    labels: list[tuple[Hashable, ...]] = []
    intercept = 0.0

    def row(terms: dict[int, float], rhs: float, label: tuple[Hashable, ...]) -> None:
        row_idx = len(rhs_list)
        for j, v in terms.items():
            if v:
                row_i.append(row_idx)
                col_j.append(j)
                vals.append(v)
        rhs_list.append(float(rhs))
        labels.append(label)

    for m, order in enumerate(cell.orders):
        for a, q in zip(order, order[1:]):
            if a[0] == q[0]:
                continue
            guard = safe_gap if a[1] == 0 and q[1] == 1 else 0.0
            if strict == ("I", a, q):
                guard = max(guard, EPS)
            row({a[0]: 1, q[0]: -1}, stamp(q, t, d) - stamp(a, t, d) - guard, ("I", m, a, q))

    if strict and strict[0] == "I":
        _, a, q = strict
        if not any(label[0] == "I" and label[2:] == (a, q) for label in labels):
            row({a[0]: 1, q[0]: -1}, stamp(q, t, d) - stamp(a, t, d) - EPS, ("cross_only", a, q))

    def time_of(ep: Endpoint) -> float:
        return float(ends[ep[0]] if ep[1] != 1 else t[ep[0]])

    for (r, ep), (lo, hi) in windows.items():
        ref = time_of(ep)
        lo_gap = EPS if strict == ("II", r, ep, lo, 1) else 0.0
        hi_gap = EPS if strict == ("II", r, ep, hi, -1) else 0.0
        row({ep[0]: -1}, ref - lo - lo_gap, ("II", r, ep, lo, -1))
        row({ep[0]: 1}, hi - ref - hi_gap, ("II", r, ep, hi, 1))

    for r, region in enumerate(p.regions):
        idle = math.fsum(x.idle_kw for x in p.instances if x.region == r)
        coeffs.append((r, (cell.tail, 2), idle))
        obj[n + r] = region.demand_rate
    tariff_starts = [[x.start for x in r.tariffs] for r in p.regions]
    for r, ep, coef in coeffs:
        if not coef:
            continue
        lo, hi = windows[r, ep]
        probe = (lo + hi) / 2
        ref = time_of(ep)
        segment = p.regions[r].tariffs[bisect_right(tariff_starts[r], probe) - 1]
        price = segment.price / 3600
        prior = math.fsum(
            max(0.0, min(lo, f.end) - f.start) * f.price / 3600 for f in p.regions[r].tariffs
        )
        intercept += coef * (prior + (ref - lo) * price)
        obj[ep[0]] += coef * price

        w = int(probe // WIN)
        offsets[r][:w] += coef
        if w < len(offsets[r]):
            offsets[r][w] += coef * (ref - WIN * w) / WIN
            slopes[r][w][ep[0]] += coef / WIN

    for r, ws in enumerate(offsets):
        for w, constant in enumerate(ws):
            row({**slopes[r][w], n + r: -1}, float(-constant), ("IV_peak", r, w))
    for j, job in enumerate(p.jobs):
        o = 2 * j
        lower[o] = max(lower[o], job.release - float(t[o]))
        kv = job.kv_delay * (g.ms[o] != g.ms[o + 1])
        row({o: 1, o + 1: -1}, float(t[o + 1] - ends[o] - kv), ("IV_kv", j))
        if o + 1 != cell.tail:
            margin = EPS if strict == ("III", o + 1) else 0.0
            row(
                {o + 1: 1, cell.tail: -1},
                float(ends[cell.tail] - ends[o + 1] - margin),
                ("III", o + 1),
            )
    row(dict.fromkeys(range(1, n, 2), 1.0), cap - e.flow, ("flow",))
    bounds: list[tuple[float | None, float | None]] = [
        (float(lo_v), float(hi_v)) for lo_v, hi_v in zip(lower, upper, strict=True)
    ] + [(0.0, None)] * nr
    return (
        obj,
        coo_matrix((vals, (row_i, col_j)), shape=(len(rhs_list), n + nr)).tocsr(),
        np.array(rhs_list, dtype=np.float64),
        bounds,
        labels,
        intercept,
    )


def crossed(cell: Cell, p: ProblemInstance, s: Schedule, d: Sequence[float]) -> bool:
    """Check whether a cell's strict crossing boundary is violated."""
    key = cell.strict
    if not key:
        return True
    if key[0] == "I":
        return stamp(key[2], s.starts, d) - stamp(key[1], s.starts, d) > EPS / 2
    if key[0] == "II":
        _, _, (o, kind), wall, sign = key
        t = s.starts[o] if kind == 1 else s.starts[o] + d[o]
        return float(sign * (t - wall)) > EPS / 2
    return (s.starts[cell.tail] + d[cell.tail] - s.starts[key[1]] - d[key[1]]) > EPS / 2
