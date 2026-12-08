"""Static residual circuits for opt-in Stage 1 experiments.

Times in proposals are witnesses for ranking. Only the genotype crosses the
structural gateway. Reference evaluation owns feasibility and acceptance.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from math import ceil, exp, fsum, inf
from time import perf_counter
from typing import Callable, Literal

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.utils.numeric import EPS_NORM, TOL, less
from geo_llm_scheduler.utils.rng import RNGManager

WINDOW = 900
BILL_MARGIN = 1e-6
Mode = Literal["A", "B"]
Span = tuple[int, float, float]  # operation, start, end


@dataclass(frozen=True, slots=True)
class Move:
    """A complete same-region P/D path with a tentative start for each phase."""

    job: int
    p: int
    d: int
    sp: float
    sd: float
    target: int
    hint: float = 0.0


@dataclass(frozen=True, slots=True)
class Delta:
    """Exact fixed-plan power integrals, or an infeasible static resource check."""

    feasible: bool
    flow: float = 0.0
    tou: float = 0.0
    demand: float = 0.0
    peaks: tuple[float, ...] = ()

    @property
    def bill(self) -> float:
        """Return the total electricity-bill difference in CNY."""
        return self.tou + self.demand


@dataclass(frozen=True, slots=True)
class Bound:
    """Whole-timing-domain lower bounds for a fixed eligible MS."""

    flow: float
    bill: float


@dataclass(frozen=True, slots=True)
class Frame:
    """One immutable subproblem normalization and optional hard comparison cap."""

    weight: tuple[float, float]
    ideal: tuple[float, float]
    top: tuple[float, float]
    cap: float | None = None
    tight: bool = False
    reference: float | None = None


@dataclass(frozen=True, slots=True)
class Group:
    """A completed static group and its score, before OS materialization."""

    mode: Mode
    moves: tuple[Move, ...]
    delta: Delta
    score: float
    bracket: int = 0
    k_star: int = 0


@dataclass(slots=True)
class Batch:
    """Generation evidence, including templates rejected by the static proxy."""

    groups: list[Group] = field(default_factory=list)
    audit: list[Group] = field(default_factory=list)
    times: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    certificates: list[dict] = field(default_factory=list)


def assignment_bound(problem: ProblemInstance, ms: tuple[int, ...]) -> Bound:
    """Bound Flow and bill over every eligible timing of the fixed assignment."""
    chains = [
        job.prefill.duration + job.decode.duration + job.kv_delay * (ms[2 * j] != ms[2 * j + 1])
        for j, job in enumerate(problem.jobs)
    ]
    horizon_lb = max((job.release + c for job, c in zip(problem.jobs, chains)), default=0.0)
    horizon_ub = min(region.tariffs[-1].end for region in problem.regions)
    windows = max(1, ceil(horizon_ub / WINDOW))
    idle = [0.0] * len(problem.regions)
    load = [0.0] * len(problem.regions)
    for server in problem.instances:
        idle[server.region] += server.idle_kw
    for op, machine in enumerate(ms):
        load[problem.instances[machine].region] += (
            problem.load_kw(op, machine) * problem.profile(op).duration
        )
    bill = 0.0
    for r, region in enumerate(problem.regions):
        time_price = sum(
            t.price * max(0.0, min(t.end, horizon_lb) - t.start) for t in region.tariffs
        )
        bill += (idle[r] * time_price + min(t.price for t in region.tariffs) * load[r]) / 3600
        bill += region.demand_rate * (idle[r] * horizon_lb + load[r]) / (WINDOW * windows)
    return Bound(fsum(chains), bill)


class RootIndex:
    """Immutable base spans and compact difference indexes for one exact raw root."""

    def __init__(self, problem: ProblemInstance, root: Candidate) -> None:
        if not root.evaluation.feasible:
            raise ValueError("I05 requires a feasible root")
        self.problem = problem
        self.root = root
        self.ms = root.genotype.ms
        self.starts = root.schedule.starts
        self.duration = tuple(problem.profile(o).duration for o in range(len(self.ms)))
        self.compute = tuple(problem.profile(o).compute for o in range(len(self.ms)))
        self.vram = tuple(problem.profile(o).vram for o in range(len(self.ms)))
        self.ends = tuple(s + d for s, d in zip(self.starts, self.duration))
        self.horizon = max(self.ends[1::2], default=0.0)
        self.limit = min(r.tariffs[-1].end for r in problem.regions)
        self.region = tuple(m.region for m in problem.instances)
        self.floor = tuple(problem.floor_kw(m) for m in range(len(self.region)))
        power = problem.power_model
        self.load_scale = tuple(
            (
                (1 - power.beta) * (m.active_kw - m.idle_kw) * power.kappa_prefill,
                (1 - power.beta) * (m.active_kw - m.idle_kw) * power.kappa_decode,
            )
            for m in problem.instances
        )
        rows: list[list[Span]] = [[] for _ in self.region]
        idle = [0.0] * len(problem.regions)
        for m, server in enumerate(problem.instances):
            idle[self.region[m]] += server.idle_kw
        self.idle = tuple(idle)
        for o, m in enumerate(self.ms):
            rows[m].append((o, self.starts[o], self.ends[o]))
        self.rows = tuple(tuple(sorted(row, key=lambda x: (x[1], x[0]))) for row in rows)
        self.windows = root.evaluation.windows
        self.peak_order = tuple(
            tuple(sorted(range(len(values)), key=lambda b: (-values[b], b)))
            for values in self.windows
        )
        self.peaks = tuple(max(values, default=0.0) for values in self.windows)
        self.tariff_starts = tuple(tuple(t.start for t in r.tariffs) for r in problem.regions)
        self.tariff_price = tuple(tuple(t.price for t in r.tariffs) for r in problem.regions)
        prefixes = []
        for region in problem.regions:
            prefix = [0.0]
            for tariff in region.tariffs:
                prefix.append(prefix[-1] + (tariff.end - tariff.start) * tariff.price)
            prefixes.append(tuple(prefix))
        self.tariff_prefix = tuple(prefixes)

    def _load(self, machine: int, op: int) -> float:
        return self.load_scale[machine][op % 2] * self.compute[op]

    def integral(self, region: int, a: float, b: float) -> float:
        """Return the integral of the defined tariff in CNY·seconds/kWh."""
        if a >= b:
            return 0.0
        starts = self.tariff_starts[region]
        prices = self.tariff_price[region]
        base = self.tariff_prefix[region]
        i = bisect_right(starts, a) - 1
        j = bisect_right(starts, b) - 1
        return base[j] + (b - starts[j]) * prices[j] - base[i] - (a - starts[i]) * prices[i]

    def delta(self, moves: tuple[Move, ...]) -> Delta:
        """Check joint dual-resource spans and calculate the signed full bill delta."""
        changed: dict[int, list[Span]] = defaultdict(list)
        removed: set[int] = set()
        decode_ends: dict[int, float] = {}
        touched: set[int] = set()
        flow = 0.0
        for move in moves:
            o = 2 * move.job
            if o in removed or not _legal(self, move):
                return Delta(False)
            removed.update((o, o + 1))
            touched.update((self.ms[o], self.ms[o + 1], move.p, move.d))
            changed[move.p].append((o, move.sp, move.sp + self.duration[o]))
            end = move.sd + self.duration[o + 1]
            changed[move.d].append((o + 1, move.sd, end))
            decode_ends[o + 1] = end
            flow += end - self.ends[o + 1]
        horizon = max(
            (decode_ends.get(o, self.ends[o]) for o in range(1, len(self.ms), 2)), default=0.0
        )
        if horizon > self.limit:
            return Delta(False)
        window_delta: dict[int, dict[int, float]] = defaultdict(dict)
        tou = 0.0

        def add(region: int, a: float, b: float, kw: float) -> float:
            if not kw or b <= a:
                return 0.0
            edits = window_delta[region]
            for i in range(int(a // WINDOW), ceil(b / WINDOW)):
                width = min(b, (i + 1) * WINDOW) - max(a, i * WINDOW)
                if width > 0:
                    edits[i] = edits.get(i, 0.0) + kw * width / WINDOW
            return kw * self.integral(region, a, b) / 3600

        for m in touched:
            # Event state for just the edited machine, with separate old/new
            # counts so the nonadditive busy floor is charged once per interval.
            events = []
            for o, a, b in self.rows[m]:
                events.append((a, 1, o, 1, int(o not in removed)))
                events.append((b, -1, o, 1, int(o not in removed)))
            for o, a, b in changed.get(m, ()):
                events.append((a, 1, o, 0, 1))
                events.append((b, -1, o, 0, 1))
            events.sort()
            old = new = 0
            compute = vram = load_delta = 0.0
            last = events[0][0]
            for at, sign, o, was, now in events:
                if at > last:
                    if less(1.0, compute, TOL.compute) or less(
                        self.problem.instances[m].vram, vram, TOL.vram
                    ):
                        return Delta(False)
                    kw = self.floor[m] * ((new > 0) - (old > 0)) + load_delta
                    tou += add(self.region[m], last, at, kw)
                    last = at
                old += sign * was
                new += sign * now
                compute += sign * now * self.compute[o]
                vram += sign * now * self.vram[o]
                load_delta += sign * (now - was) * self._load(m, o)
                if new == old == 0:
                    load_delta = compute = vram = 0.0
        if horizon != self.horizon:
            short, long = sorted((horizon, self.horizon))
            direction = 1 if horizon > self.horizon else -1
            for region, idle in enumerate(self.idle):
                tou += add(region, short, long, direction * idle)

        peaks = []
        for r, values in enumerate(self.windows):
            edits = window_delta.get(r, {})
            unaffected = next((values[b] for b in self.peak_order[r] if b not in edits), 0.0)
            updated = max(
                ((values[b] if b < len(values) else 0.0) + d for b, d in edits.items()),
                default=0.0,
            )
            peaks.append(max(0.0, unaffected, updated))
        demand = sum(
            region.demand_rate * (new - old)
            for region, new, old in zip(self.problem.regions, peaks, self.peaks)
        )
        return Delta(True, flow, tou, demand, tuple(peaks))


def _legal(index: RootIndex, move: Move) -> bool:
    p = index.problem
    j = move.job
    o = 2 * j
    job = p.jobs[j]
    mp, md = p.instances[move.p], p.instances[move.d]
    return (
        mp.region == md.region
        and 0 in mp.phases
        and 1 in md.phases
        and not less(mp.vram, index.vram[o], TOL.vram)
        and not less(md.vram, index.vram[o + 1], TOL.vram)
        and move.sp >= job.release
        and not less(
            move.sd, move.sp + job.prefill.duration + job.kv_delay * (move.p != move.d), TOL.time
        )
        and move.sd + job.decode.duration <= index.limit
    )


def _fit(
    idx: RootIndex,
    o: int,
    m: int,
    start: float,
    excluded: set[int],
    extras: list[Span],
    latest: float,
) -> float | None:
    """First fit among exact occupancy event ends, with an explicit query horizon."""
    duration = idx.duration[o]
    rows = [r for r in idx.rows[m] if r[0] not in excluded and r[2] > start]
    rows.extend(extras)
    for _ in range(len(rows) + 1):
        if start > latest:
            return None
        end = start + duration
        overlaps = [(x, a, b) for x, a, b in rows if a < end and b > start]
        if not overlaps:
            return start
        points = sorted({start, *(a for _, a, _ in overlaps if a > start)})
        stop = None
        for t in points:
            active = [(x, b) for x, a, b in overlaps if a <= t < b]
            if less(
                1.0, idx.compute[o] + sum(idx.compute[x] for x, _ in active), TOL.compute
            ) or less(
                idx.problem.instances[m].vram,
                idx.vram[o] + sum(idx.vram[x] for x, _ in active),
                TOL.vram,
            ):
                stop = min(b for _, b in active)
                break
        if stop is None:
            return start
        start = stop
    return None


def _place(
    idx: RootIndex,
    job: int,
    p: int,
    d: int,
    target: int,
    earliest: float,
    preferred_d: float,
    excluded: set[int],
    extras: dict[int, list[Span]],
    limit: float,
) -> Move | None:
    o = 2 * job
    j = idx.problem.jobs[job]
    start = _fit(
        idx, o, p, max(j.release, earliest), excluded, extras.get(p, []), limit - idx.duration[o]
    )
    if start is None:
        return None
    est = start + idx.duration[o] + j.kv_delay * (p != d)
    sd = _fit(
        idx,
        o + 1,
        d,
        max(est, preferred_d),
        excluded,
        extras.get(d, []),
        limit - idx.duration[o + 1],
    )
    if sd is None:
        return None
    return Move(job, p, d, start, sd, target)


@dataclass(slots=True)
class _Graph:
    arcs: dict[int, list[Move]]
    sinks: dict[int, list[Move]]
    templates: int


def _hint(idx: RootIndex, move: Move) -> float:
    # Additive load signal plus common idle-floor estimate. Group scoring
    # replaces this ranking hint with exact busy-union and window integrals.
    total = 0.0
    for o, m, s in ((2 * move.job, move.p, move.sp), (2 * move.job + 1, move.d, move.sd)):
        old = idx.ms[o]
        total += (
            (idx._load(old, o) + idx.floor[old])
            * idx.integral(idx.region[old], idx.starts[o], idx.ends[o])
            / 3600
        )
        total -= (
            (idx._load(m, o) + idx.floor[m])
            * idx.integral(idx.region[m], s, s + idx.duration[o])
            / 3600
        )
    return total


def _build(
    idx: RootIndex, streams: RNGManager, deadline: float, clock: Callable[[], float]
) -> _Graph:
    p = idx.problem
    n = len(p.jobs)
    size = 32 if n <= 50 else 48 if n <= 100 else 64
    rng = streams.stream("I05:seed")
    jobs = list(range(n))
    rng.shuffle(jobs)
    cost = [
        sum(
            (idx._load(idx.ms[o], o) + idx.floor[idx.ms[o]])
            * idx.integral(idx.region[idx.ms[o]], idx.starts[o], idx.ends[o])
            for o in (2 * j, 2 * j + 1)
        )
        for j in range(n)
    ]
    wait_order = sorted(jobs, key=lambda j: -(idx.ends[2 * j + 1] - p.jobs[j].release))
    bill_order = sorted(jobs, key=lambda j: -cost[j])
    selected = list(
        dict.fromkeys(job for triple in zip(wait_order, bill_order, jobs) for job in triple)
    )[:size]
    arcs: dict[int, list[Move]] = defaultdict(list)
    sinks: dict[int, list[Move]] = defaultdict(list)
    templates = 0
    # Rank regions from the real tariff curves. Keep the best eligible pairs
    # instead of materializing a machine-pair Cartesian product in the loop.
    regions = sorted(
        range(len(p.regions)), key=lambda r: (min(idx.tariff_price[r]), p.regions[r].demand_rate, r)
    )[:4]
    machine_order = [
        sorted(
            (m for m in range(len(idx.region)) if idx.region[m] == r),
            key=lambda m: (idx._load(m, 0) + idx.floor[m], len(idx.rows[m]), m),
        )
        for r in range(len(p.regions))
    ]
    for position, j in enumerate(selected):
        if clock() >= deadline:
            break
        o = 2 * j
        old = (idx.ms[o], idx.ms[o + 1])
        # Borrow from adjacent priorities and a few scarce alternate paths.
        offsets = (1, -1, 2, -2)
        for offset in offsets:
            i = selected[(position + offset) % len(selected)]
            ip, id_ = idx.ms[2 * i : 2 * i + 2]
            if (
                i == j
                or (ip, id_) == old
                or (
                    0 not in p.instances[ip].phases
                    or 1 not in p.instances[id_].phases
                    or idx.vram[o] > p.instances[ip].vram
                    or idx.vram[o + 1] > p.instances[id_].vram
                )
            ):
                continue
            templates += 1
            # Borrow the target's two-phase slot. A local static check is
            # deferred to closure, so entire chains may discharge a conflict.
            sp = max(idx.starts[2 * i], p.jobs[j].release)
            sd = max(idx.starts[2 * i + 1], sp + idx.duration[o] + p.jobs[j].kv_delay * (ip != id_))
            move = Move(j, ip, id_, sp, sd, i)
            if _legal(idx, move):
                arcs[j].append(Move(j, ip, id_, sp, sd, i, _hint(idx, move)))
        for r in regions:
            machines = machine_order[r]
            pm = next(
                (
                    m
                    for m in machines
                    if 0 in p.instances[m].phases and idx.vram[o] <= p.instances[m].vram
                ),
                None,
            )
            dm = next(
                (
                    m
                    for m in machines
                    if 1 in p.instances[m].phases and idx.vram[o + 1] <= p.instances[m].vram
                ),
                None,
            )
            if pm is None or dm is None:
                continue
            if (pm, dm) == old:
                dm = next(
                    (
                        m
                        for m in machines
                        if m != dm
                        and 1 in p.instances[m].phases
                        and idx.vram[o + 1] <= p.instances[m].vram
                    ),
                    None,
                )
                if dm is None:
                    continue
            templates += 1
            earliest = p.jobs[j].release
            best = min(p.regions[r].tariffs, key=lambda t: (t.price, t.start))
            # Build cheap initial slots. Only finalists/coalition prefixes
            # consult occupancy and pay for full union/maximum integration.
            starts = (earliest, max(earliest, best.start), max(earliest, idx.starts[o]))
            alternatives = []
            for sp in starts:
                sd = sp + idx.duration[o] + p.jobs[j].kv_delay * (pm != dm)
                if sd + idx.duration[o + 1] <= idx.limit:
                    m = Move(j, pm, dm, sp, sd, r)
                    alternatives.append(Move(j, pm, dm, sp, sd, r, _hint(idx, m)))
            if alternatives:
                sinks[r].append(max(alternatives, key=lambda m: (m.hint, -m.sp)))
        # Retain at most six across the two forms per job.
        if len(arcs[j]) > 2:
            arcs[j] = sorted(arcs[j], key=lambda m: (-m.hint, m.target))[:2]
    return _Graph(dict(arcs), dict(sinks), templates)


def _score(idx: RootIndex, delta: Delta, frame: Frame) -> float:
    f, b = idx.root.evaluation.objectives
    sf = max(frame.top[0] - frame.ideal[0], EPS_NORM)
    sb = max(frame.top[1] - frame.ideal[1], EPS_NORM)
    wf, wb = frame.weight
    result = max(
        wf * abs(f + delta.flow - frame.ideal[0]) / sf,
        wb * abs(b + delta.bill - frame.ideal[1]) / sb,
    )
    result -= max(wf * abs(f - frame.ideal[0]) / sf, wb * abs(b - frame.ideal[1]) / sb)
    if frame.cap is not None:
        result += max(0.0, f + delta.flow - frame.cap) / sf
    return result


def _qualifies(idx: RootIndex, delta: Delta, frame: Frame, mode: Mode) -> bool:
    if not delta.feasible:
        return False
    if frame.cap is not None and idx.root.evaluation.flow + delta.flow > frame.cap:
        return False
    return delta.bill < -BILL_MARGIN or (mode == "A" and delta.flow < -TOL.time)


def _closed(
    idx: RootIndex,
    graph: _Graph,
    frame: Frame,
    batch: Batch,
    deadline: float,
    clock: Callable[[], float],
) -> list[Group]:
    completed: list[Group] = []
    visited: set[tuple[int, ...]] = set()
    frontier: list[tuple[Move, ...]] = [(e,) for j in list(graph.arcs)[:16] for e in graph.arcs[j]]
    n = len(idx.problem.jobs)
    limit = 96 if n <= 50 else 128 if n <= 100 else 176
    expanded = 0
    for depth in (2, 3, 4, 5, 6):
        if depth > 4 and (frame.tight or frame.weight[0] >= 0.8) and completed:
            break
        following = []
        for path in frontier:
            if clock() >= deadline or expanded >= limit:
                break
            for e in graph.arcs.get(path[-1].target, ()):
                expanded += 1
                chain = (*path, e)
                jobs = tuple(x.job for x in chain)
                if len(set(jobs)) < len(jobs):
                    continue
                if e.target == jobs[0]:
                    key = tuple(sorted(jobs))
                    if key in visited:
                        continue
                    visited.add(key)
                    delta = idx.delta(chain)
                    if delta.feasible:
                        group = Group("A", chain, delta, _score(idx, delta, frame))
                        if _qualifies(idx, delta, frame, "A"):
                            completed.append(group)
                        else:
                            batch.audit.append(group)
                elif e.target not in jobs:
                    following.append(chain)
        if len(completed) >= 4 or not following or expanded >= limit or clock() >= deadline:
            break
        following.sort(key=lambda path: (-sum(m.hint for m in path), tuple(m.job for m in path)))
        frontier = following[:32]
    batch.counts["closed_states"] = expanded
    return completed[:4]


def _opening_bound(idx: RootIndex, ordered: list[Move], remaining: int) -> float:
    # Deliberately generous: remove the load and a whole busy floor for each
    # reachable source op, the entire base idle bill, and all demand charges.
    # This covers overlap interactions and shorter output horizons on the
    # static template domain. Only a generous upper bound may certify rejection.
    savings = [
        sum(
            (idx._load(idx.ms[o], o) + idx.floor[idx.ms[o]])
            * idx.integral(idx.region[idx.ms[o]], idx.starts[o], idx.ends[o])
            / 3600
            for o in (2 * e.job, 2 * e.job + 1)
        )
        for e in ordered
    ]
    baseline = sum(
        idle * idx.integral(r, 0.0, idx.horizon) / 3600 for r, idle in enumerate(idx.idle)
    )
    return (
        fsum(sorted(savings, reverse=True)[:remaining]) + baseline + sum(idx.root.evaluation.demand)
    )


def _open(
    idx: RootIndex,
    graph: _Graph,
    frame: Frame,
    batch: Batch,
    deadline: float,
    clock: Callable[[], float],
) -> list[Group]:
    p = idx.problem
    wf, wb = frame.weight
    u = wf / (wf + wb) if wf + wb else 0.5
    maximum = min(16, len(p.jobs), 2 + int(14 * (1 - u) ** 2 + 0.5))
    limit = 48 if len(p.jobs) <= 50 else 64 if len(p.jobs) <= 100 else 96
    best: list[Group] = []
    tried = 0
    targets = sorted(graph.sinks, key=lambda r: (-max(e.hint for e in graph.sinks[r]), r))
    for region in targets:
        edges = graph.sinks[region]
        upper = _opening_bound(idx, edges, maximum)
        if upper < BILL_MARGIN - TOL.cost:
            batch.certificates.append(
                dict(
                    domain="static-sink:bill-only",
                    region=region,
                    upper=upper,
                    threshold=BILL_MARGIN,
                    margin=BILL_MARGIN - upper,
                    capacity=maximum,
                )
            )
            continue
        initial = sorted(edges, key=lambda e: (-e.hint, e.sp, e.job))
        priorities = (
            initial,
            sorted(
                edges, key=lambda e: (-e.hint / (1 + e.sd - idx.problem.jobs[e.job].release), e.job)
            ),
        )
        # Tier caps are search envelopes, not asserted fixed charges.
        rated = [idx.delta((e,)) for e in initial[: min(4, len(initial))]]
        increments = sorted(
            x.peaks[region] - idx.peaks[region]
            for x in rated
            if x.feasible and x.peaks[region] > idx.peaks[region] + TOL.power
        )
        pair = idx.delta(tuple(initial[:2])) if len(initial) > 1 else Delta(False)
        tier_values = {0.0, *increments[1 :: max(1, len(increments) - 1)]}
        if increments:
            tier_values.add(increments[-1])
        if pair.feasible:
            tier_values.add(max(0.0, pair.peaks[region] - idx.peaks[region]))
        tiers = sorted(tier_values)[:4]
        # Highest finite envelope follows the actual prefix peak. It allows
        # a second higher physical tier to emerge instead of losing a branch
        # solely because initial singleton slots were busy.
        for rank, ordered in enumerate(priorities):
            if clock() >= deadline or tried >= limit:
                break
            group: list[Move] = []
            excluded: set[int] = set()
            extras: dict[int, list[Span]] = defaultdict(list)
            first = 0
            running_tier = 0.0
            tier_limit = tiers[min(rank, len(tiers) - 1)]
            best_so_far = None
            for e in ordered:
                if clock() >= deadline or tried >= limit or len(group) >= maximum:
                    break
                tried += 1
                if (
                    idx.region[idx.ms[2 * e.job]] == region
                    and first == 0
                    and len(group) == 0
                    and region not in targets[:2]
                ):
                    continue
                o = 2 * e.job
                new_excluded = excluded | {o, o + 1}
                move = _place(
                    idx, e.job, e.p, e.d, region, e.sp, e.sd, new_excluded, extras, idx.limit
                )
                if move is None or move.sd > e.sd + WINDOW:
                    alternative = _place(
                        idx,
                        e.job,
                        e.p,
                        e.d,
                        region,
                        p.jobs[e.job].release,
                        0.0,
                        new_excluded,
                        extras,
                        idx.limit,
                    )
                    if alternative is not None and (move is None or alternative.sd < move.sd):
                        move = alternative
                if move is None:
                    continue
                cohort = (*group, move)
                delta = idx.delta(cohort)
                if not delta.feasible:
                    continue
                excess = max(0.0, delta.peaks[region] - idx.peaks[region])
                # Reserve the lower tier on the first branch as long as
                # alternative jobs can still fit. The second branch can
                # acquire successive observed tiers, but only pays the
                # joint maximum realized by the prefix.
                if rank == 0 and tiers[-1] > 0.0 and excess > tier_limit + TOL.power:
                    higher = next((tier for tier in tiers if tier + TOL.power >= excess), None)
                    if higher is None:
                        batch.counts["tier_rejections"] = batch.counts.get("tier_rejections", 0) + 1
                        continue
                    tier_limit = higher
                running_tier = max(excess, 0.0)

                group.append(move)
                excluded = new_excluded
                extras[move.p].append((o, move.sp, move.sp + idx.duration[o]))
                extras[move.d].append((o + 1, move.sd, move.sd + idx.duration[o + 1]))
                k = len(group)
                proposal = Group("B", cohort, delta, _score(idx, delta, frame), 0, first)
                if first and k == min(first + 2, maximum):
                    best.append(Group("B", cohort, delta, proposal.score, 1, first))
                    break
                if (
                    not first
                    and _qualifies(idx, delta, frame, "B")
                    and (k >= 2 or running_tier <= TOL.power)
                ):
                    first = k
                    best.append(Group("B", cohort, delta, proposal.score, 0, first))
                    if k == maximum:
                        break
                if (
                    not first
                    and k >= 2
                    and (best_so_far is None or proposal.delta.bill < best_so_far.delta.bill)
                ):
                    best_so_far = proposal
            if best_so_far is not None:
                batch.audit.append(best_so_far)
            if len(group) >= maximum:
                batch.counts["capacity_exhausted"] = batch.counts.get("capacity_exhausted", 0) + 1
            if first == 0 and group:
                batch.counts["proxy_no_crossing"] = batch.counts.get("proxy_no_crossing", 0) + 1
            if rank == 0 and len(best) >= 8:
                break
        batch.counts["tiers"] = batch.counts.get("tiers", 0) + len(tiers)
    batch.counts["open_states"] = tried
    return best


def generate(
    index: RootIndex,
    frame: Frame,
    streams: RNGManager,
    *,
    mode: Literal["A", "AB"] = "AB",
    deadline: float = inf,
    clock: Callable[[], float] = perf_counter,
) -> Batch:
    """Generate bounded, unique static groups and separate proxy-audit candidates."""
    batch = Batch()
    start = clock()
    graph = _build(index, streams, deadline, clock)
    batch.times["build"] = clock() - start
    batch.counts["templates"] = graph.templates
    batch.counts["edges"] = sum(map(len, graph.arcs.values())) + sum(map(len, graph.sinks.values()))
    start = clock()
    wf, wb = frame.weight
    u = wf / (wf + wb) if wf + wb else 0.5
    bill_route = mode == "AB" and not frame.tight and u < 0.8
    a_hint = max((e.hint for row in graph.arcs.values() for e in row), default=0.0)
    b_hint = max((e.hint for row in graph.sinks.values() for e in row), default=0.0)
    signal = max(-12.0, min(12.0, 4 * (0.5 - u) + (b_hint - a_hint) / 0.02))
    probability = 1.0 if not graph.arcs else max(0.1, min(0.9, 1 / (1 + exp(-signal))))
    order = (
        ("B", "A")
        if bill_route and streams.stream("I05:route").random() < probability
        else ("A", "B")
    )
    for shape in order:
        if shape == "B" and not bill_route:
            continue
        started = clock()
        groups = (_closed if shape == "A" else _open)(index, graph, frame, batch, deadline, clock)
        batch.times["closed" if shape == "A" else "open"] = clock() - started
        batch.groups.extend(groups)
    seen = set()
    unique = []
    for g in sorted(batch.groups, key=lambda g: (g.bracket, g.score, len(g.moves))):
        key = tuple(sorted((e.job, e.p, e.d) for e in g.moves))
        if key in seen:
            continue
        seen.add(key)
        # Flow lower bounds may certify this declared cap domain. This checks
        # the eventual fixed assignment, not the proxy schedule alone.
        if frame.cap is not None:
            bound = assignment_bound(index.problem, _assignment(index, g.moves))
            if less(frame.cap, bound.flow, TOL.time):
                batch.certificates.append(
                    dict(
                        domain="fixed-ms:any-timing:cap",
                        lower=bound.flow,
                        threshold=frame.cap,
                        margin=bound.flow - frame.cap,
                        ms=_assignment(index, g.moves),
                    )
                )
                continue
        unique.append(g)
    batch.groups = unique[:16]
    audit_rng = streams.stream("I05:audit")
    batch.audit = [g for g in batch.audit if audit_rng.random() < 0.1]
    batch.times["score_and_filter"] = max(
        0.0, clock() - start - sum(value for key, value in batch.times.items() if key != "build")
    )
    batch.times["generation"] = sum(batch.times.values())
    return batch


def _assignment(index: RootIndex, moves: tuple[Move, ...]) -> tuple[int, ...]:
    ms = list(index.ms)
    for e in moves:
        ms[2 * e.job : 2 * e.job + 2] = e.p, e.d
    return tuple(ms)


def materialize(index: RootIndex, group: Group) -> Genotype:
    """Insert moved operations along slot priorities while preserving the external OS chain."""
    count = [0] * len(index.problem.jobs)
    old = []
    for j in index.root.genotype.os:
        old.append(2 * j + count[j])
        count[j] += 1
    starts = {2 * m.job: m.sp for m in group.moves}
    starts.update({2 * m.job + 1: m.sd for m in group.moves})
    moved = set(starts)
    chain = [o for o in old if o not in moved]
    positions = {o: i for i, o in enumerate(old)}
    ms = _assignment(index, group.moves)
    for o in sorted(moved, key=lambda x: (starts[x], x % 2, positions[x])):
        left = 0 if o % 2 == 0 else chain.index(o - 1) + 1
        touched = [(i, x) for i, x in enumerate(chain[left:], left) if ms[x] == ms[o]]
        slot = next((i for i, x in touched if starts.get(x, index.starts[x]) > starts[o]), None)
        if slot is None:
            slot = touched[-1][0] + 1 if touched else min(len(chain), max(left, positions[o]))
        chain.insert(slot, o)
    return Genotype(ms, tuple(o // 2 for o in chain))
