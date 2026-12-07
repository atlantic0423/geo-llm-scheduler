"""Full-variable 1B kernel extended to the phase-dependent PowerModel.

Provenance SHA256 of the original module: 82816dff42dbb300a716d0f12773ca30dc7fccc17be422149f9b33be58d1443d.
This module has no access to historical or validation instance paths.
"""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix

WIN = 900.0
RADIUS = 900.0
EPS = 1e-6
ORDER_TOL = 2e-6
TIGHT = 1e-7
MU = 1e-9

def stamp(ep, starts, duration):
    op, kind = ep
    return starts[op] if kind else starts[op] + duration[op]


@dataclass(frozen=True)
class Cell:
    orders: tuple
    tail: int
    windows: tuple
    strict: tuple = ()


def orders_for(p, g, s, duration):
    orders = [[] for _ in p.instances]
    for o, m in enumerate(g.ms):
        orders[m].extend(((o, 1), (o, 0)))
    return tuple(tuple(sorted(row, key=lambda ep: (stamp(ep, s.starts, duration), ep[1], ep[0])))
                 for row in orders)


def active_coefficients(p, orders):
    """Compute signed jumps and screen every positive-length resource prefix."""
    coeffs = []
    for m, row in enumerate(orders):
        server = p.instances[m]
        running = set()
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
            coeffs.append((server.region, (o, kind),
                           p.floor_kw(m) * (int(before) - int(bool(running)))
                           + (-p.load_kw(o, m) if kind else p.load_kw(o, m))))
        assert not running
    return coeffs


def region_edges(region, limit):
    end = region.tariffs[-1].end
    edges = {0.0, end, *(x.start for x in region.tariffs), *(x.end for x in region.tariffs)}
    edges.update(WIN * k for k in range(1, math.ceil(min(limit, end) / WIN) + 1)
                 if WIN * k < end)
    return sorted(edges)


def initial_cell(p, g, s, release_internal=True):
    duration = tuple(p.profile(i).duration for i in range(p.operation_count))
    orders = orders_for(p, g, s, duration)
    tail = max(range(1, p.operation_count, 2), key=lambda o: s.starts[o] + duration[o])
    H = s.horizon(p)
    edges = [region_edges(r, H + RADIUS + WIN) for r in p.regions]
    coeffs = active_coefficients(p, orders)
    if coeffs is None:
        return None
    windows = []
    for r, ep, coef in coeffs:
        if coef or not release_internal:
            t = stamp(ep, s.starts, duration)
            i = min(len(edges[r]) - 2, bisect_right(edges[r], t) - 1)
            windows.append((r, ep, edges[r][i], edges[r][i + 1]))
    for r, boundary in enumerate(edges):
        i = min(len(boundary) - 2, bisect_right(boundary, H) - 1)
        windows.append((r, (tail, 2), boundary[i], boundary[i + 1]))
    return Cell(orders, tail, tuple(sorted(windows)))


def build_model(p, g, s, e, cap, cell, safe_gap=0.0):
    """Build the affine extension of the target cell even if the anchor is outside."""
    n = p.operation_count
    nr = len(p.regions)
    d = np.array([p.profile(i).duration for i in range(n)])
    t = np.array(s.starts)
    ends = t + d
    coeffs = active_coefficients(p, cell.orders)
    if coeffs is None:
        return None
    H = s.horizon(p)
    windows = {(r, ep): (lo, hi) for r, ep, lo, hi in cell.windows}
    # The strict crossing can belong to a tail endpoint or the machine endpoint.
    strict = cell.strict
    lower = np.maximum(-RADIUS, -t)
    upper = np.full(n, RADIUS)
    for r in p.regions:
        upper = np.minimum(upper, r.tariffs[-1].end - ends)
    obj = np.zeros(n + nr)
    offsets = [np.zeros(math.ceil(min(H + RADIUS, r.tariffs[-1].end) / WIN)) for r in p.regions]
    slopes = [[defaultdict(float) for _ in ws] for ws in offsets]
    I, J, V, b, labels = [], [], [], [], []
    intercept = 0.0

    def row(terms, rhs, label):
        for j, v in terms.items():
            if v:
                I.append(len(b))
                J.append(j)
                V.append(v)
        b.append(float(rhs))
        labels.append(label)

    for m, order in enumerate(cell.orders):
        for a, q in zip(order, order[1:]):
            if a[0] == q[0]:
                continue
            guard = safe_gap if a[1] == 0 and q[1] == 1 else 0.0
            if strict == ("I", a, q):
                guard = max(guard, EPS)
            row({a[0]: 1, q[0]: -1}, stamp(q, t, d) - stamp(a, t, d) - guard,
                ("I", m, a, q))

    if strict and strict[0] == "I":
        _, a, q = strict
        if not any(label[0] == "I" and label[2:] == (a, q) for label in labels):
            row({a[0]: 1, q[0]: -1}, stamp(q, t, d) - stamp(a, t, d) - EPS,
                ("cross_only", a, q))

    def time_of(ep):
        return ends[ep[0]] if ep[1] != 1 else t[ep[0]]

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
        prior = math.fsum(max(0.0, min(lo, f.end) - f.start) * f.price / 3600
                          for f in p.regions[r].tariffs)
        intercept += coef * (prior + (ref - lo) * price)
        obj[ep[0]] += coef * price

        w = int(probe // WIN)
        offsets[r][:w] += coef
        if w < len(offsets[r]):
            offsets[r][w] += coef * (ref - WIN * w) / WIN
            slopes[r][w][ep[0]] += coef / WIN

    for r, ws in enumerate(offsets):
        for w, constant in enumerate(ws):
            row({**slopes[r][w], n + r: -1}, -constant, ("IV_peak", r, w))
    for j, job in enumerate(p.jobs):
        o = 2 * j
        lower[o] = max(lower[o], job.release - t[o])
        kv = job.kv_delay * (g.ms[o] != g.ms[o + 1])
        row({o: 1, o + 1: -1}, t[o + 1] - ends[o] - kv, ("IV_kv", j))
        if o + 1 != cell.tail:
            margin = EPS if strict == ("III", o + 1) else 0.0
            row({o + 1: 1, cell.tail: -1}, ends[cell.tail] - ends[o + 1] - margin,
                ("III", o + 1))
    row(dict.fromkeys(range(1, n, 2), 1.), cap - e.flow, ("flow",))
    return (obj, coo_matrix((V, (I, J)), shape=(len(b), n + nr)).tocsr(), np.array(b),
            list(zip(lower, upper)) + [(0.0, None)] * nr, labels, intercept)


def crossed(cell, p, s, d):
    key = cell.strict
    if not key:
        return True
    if key[0] == "I":
        return stamp(key[2], s.starts, d) - stamp(key[1], s.starts, d) > EPS / 2
    if key[0] == "II":
        _, _, (o, kind), wall, sign = key
        t = s.starts[o] if kind == 1 else s.starts[o] + d[o]
        return sign * (t - wall) > EPS / 2
    return (s.starts[cell.tail] + d[cell.tail] - s.starts[key[1]] - d[key[1]]) > EPS / 2
