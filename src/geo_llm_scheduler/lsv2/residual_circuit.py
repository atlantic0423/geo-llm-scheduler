"""Static residual circuits for opt-in Stage 1 experiments.

Times in proposals are witnesses for ranking. Only the genotype crosses the
structural gateway. Reference evaluation owns feasibility and acceptance.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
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
Route = Literal["A", "AB", "AB_tightB"]
Track = Literal["direct", "recovery"]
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
    track: Track = "direct"
    tight_b: bool = False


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


@dataclass(frozen=True, slots=True)
class _MachineDelta:
    tou: float
    windows: dict[int, float]


@dataclass(frozen=True, slots=True)
class _PrefixTrial:
    move: Move
    delta: Delta
    machines: dict[int, _MachineDelta]
    adds: dict[int, list[Span]]
    window_patch: dict[int, dict[int, float]]
    machine_tou: float
    newest_end: float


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
        self.decode_order = tuple(
            sorted(range(1, len(self.ms), 2), key=self.ends.__getitem__, reverse=True)
        )
        self.horizon = self.ends[self.decode_order[0]] if self.decode_order else 0.0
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
        self.events = tuple(
            tuple(sorted((t, sign, o) for o, a, b in row for t, sign in ((a, 1), (b, -1))))
            for row in self.rows
        )
        self.machine_ids = tuple(
            tuple(m for m, r in enumerate(self.region) if r == region)
            for region in range(len(problem.regions))
        )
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
        self.old_cost = tuple(
            (self._load(m, o) + self.floor[m])
            * self.integral(self.region[m], self.starts[o], self.ends[o])
            / 3600
            for o, m in enumerate(self.ms)
        )
        self.old_job_cost = tuple(
            self.old_cost[o] + self.old_cost[o + 1] for o in range(0, len(self.ms), 2)
        )
        self.tariff_floor = tuple(min(values) for values in self.tariff_price)
        self.cheapest_start = tuple(
            starts[prices.index(low)]
            for starts, prices, low in zip(self.tariff_starts, self.tariff_price, self.tariff_floor)
        )
        self.baseline_idle_tou = sum(
            idle * self.integral(r, 0.0, self.horizon) / 3600 for r, idle in enumerate(self.idle)
        )
        self.machine_vram = tuple(m.vram for m in problem.instances)
        self._regions_sorted: tuple[int, ...] | None = None
        self._machine_order: tuple[tuple[int, ...], ...] | None = None
        self._offer_cache: dict[int, tuple[tuple[tuple[int, _Offer], ...], int]] = {}
        self._by_machine: tuple[list[tuple[float, int]], ...] | None = None
        self._peak_support: dict[int, float] = {}

    def _load(self, machine: int, op: int) -> float:
        return self.load_scale[machine][op % 2] * self.compute[op]

    def integral(self, region: int, a: float, b: float) -> float:
        """Return the integral of the defined tariff in CNY路seconds/kWh."""
        if a >= b:
            return 0.0
        starts = self.tariff_starts[region]
        prices = self.tariff_price[region]
        base = self.tariff_prefix[region]
        i = bisect_right(starts, a) - 1
        j = bisect_right(starts, b) - 1
        return base[j] + (b - starts[j]) * prices[j] - base[i] - (a - starts[i]) * prices[i]

    def _horizon(self, jobs: set[int], newest: float, pending: int = -1) -> float:
        unchanged = next(
            (self.ends[o] for o in self.decode_order if o // 2 != pending and o // 2 not in jobs),
            0.0,
        )
        return max(unchanged, newest)

    def _add_window(self, windows: dict[int, float], a: float, b: float, kw: float) -> None:
        if kw == 0.0 or b <= a:
            return
        first = int(a // WINDOW)
        stop = ceil(b / WINDOW)
        if stop == first + 1:
            windows[first] = windows.get(first, 0.0) + kw * (b - a) / WINDOW
            return
        for i in range(first, stop):
            width = min(b, (i + 1) * WINDOW) - max(a, i * WINDOW)
            if width > 0:
                windows[i] = windows.get(i, 0.0) + kw * width / WINDOW

    def _machine_delta(
        self,
        m: int,
        jobs: set[int],
        adds: list[Span],
        pending: int = -1,
    ) -> _MachineDelta | None:
        # Unchanged machines never enter this method in the prefix path.
        # Source machines with empty `adds` stream directly over presorted events.
        base_events = self.events[m]
        if not base_events and not adds:
            return _MachineDelta(0.0, {})
        windows: dict[int, float] = {}
        region = self.region[m]
        floor = self.floor[m]
        memory = self.machine_vram[m]
        comp_arr = self.compute
        vram_arr = self.vram
        ls0, ls1 = self.load_scale[m]
        old = new = 0
        compute = vram = load_delta = tou = 0.0
        if not adds:
            last = base_events[0][0]
            for at, sign, o in base_events:
                if at > last:
                    if (compute > 1.0 and compute - 1.0 > 1e-9 * compute) or (
                        vram > memory and vram - memory > (1e-9 * vram if vram > 1.0 else 1e-9)
                    ):
                        return None
                    kw = floor * ((new > 0) - (old > 0)) + load_delta
                    if kw:
                        self._add_window(windows, last, at, kw)
                        tou += kw * self.integral(region, last, at) / 3600
                    last = at
                job_id = o // 2
                now = 0 if (job_id == pending or job_id in jobs) else 1
                old += sign
                if now:
                    new += sign
                    compute += sign * comp_arr[o]
                    vram += sign * vram_arr[o]
                else:
                    load_delta -= sign * (ls1 if (o & 1) else ls0) * comp_arr[o]
                if new == old == 0:
                    load_delta = compute = vram = 0.0
            return _MachineDelta(tou, windows)
        events = [
            (t, sign, o, 1, 0 if (o // 2 == pending or o // 2 in jobs) else 1)
            for t, sign, o in base_events
        ]
        for o, a, b in adds:
            events.append((a, 1, o, 0, 1))
            events.append((b, -1, o, 0, 1))
        events.sort()
        last = events[0][0]
        for at, sign, o, was, now in events:
            if at > last:
                if (compute > 1.0 and compute - 1.0 > 1e-9 * compute) or (
                    vram > memory and vram - memory > (1e-9 * vram if vram > 1.0 else 1e-9)
                ):
                    return None
                kw = floor * ((new > 0) - (old > 0)) + load_delta
                if kw:
                    self._add_window(windows, last, at, kw)
                    tou += kw * self.integral(region, last, at) / 3600
                last = at
            old += sign * was
            new += sign * now
            if now:
                compute += sign * comp_arr[o]
                vram += sign * vram_arr[o]
            if now != was:
                load_delta += sign * (now - was) * (ls1 if (o & 1) else ls0) * comp_arr[o]
            if new == old == 0:
                load_delta = compute = vram = 0.0
        return _MachineDelta(tou, windows)

    def _summarize(
        self,
        flow: float,
        horizon: float,
        tou: float,
        windows: dict[int, dict[int, float]],
        patch: dict[int, dict[int, float]],
    ) -> Delta:
        short, long = sorted((horizon, self.horizon))
        direction = 1 if horizon > self.horizon else -1
        peaks = []
        for r, values in enumerate(self.windows):
            changes = patch.get(r, {})
            if horizon != self.horizon:
                changes = changes.copy()
                idle = direction * self.idle[r]
                self._add_window(changes, short, long, idle)
                tou += idle * self.integral(r, short, long) / 3600
            base = windows.get(r, {})
            if not base and not changes:
                peaks.append(self.peaks[r])
                continue
            unaffected = next(
                (values[b] for b in self.peak_order[r] if b not in base and b not in changes), 0.0
            )
            peak = unaffected
            for b, d in base.items():
                peak = max(peak, (values[b] if b < len(values) else 0.0) + d + changes.get(b, 0.0))
            for b, d in changes.items():
                if b not in base:
                    peak = max(peak, (values[b] if b < len(values) else 0.0) + d)
            peaks.append(peak)
        demand = sum(
            r.demand_rate * (after - before)
            for r, after, before in zip(self.problem.regions, peaks, self.peaks)
        )
        return Delta(True, flow, tou, demand, tuple(peaks))

    def delta(self, moves: tuple[Move, ...]) -> Delta:
        """Recompute the static difference from a complete group without a prefix cache."""
        jobs: set[int] = set()
        adds: dict[int, list[Span]] = defaultdict(list)
        touched: set[int] = set()
        newest = flow = 0.0
        for move in moves:
            if move.job in jobs or not _legal(self, move):
                return Delta(False)
            jobs.add(move.job)
            op = 2 * move.job
            end = move.sd + self.duration[op + 1]
            adds[move.p].append((op, move.sp, move.sp + self.duration[op]))
            adds[move.d].append((op + 1, move.sd, end))
            touched.update((self.ms[op], self.ms[op + 1], move.p, move.d))
            newest = max(newest, end)
            flow += end - self.ends[op + 1]
        horizon = self._horizon(jobs, newest)
        if horizon > self.limit:
            return Delta(False)
        tou = 0.0
        windows: dict[int, dict[int, float]] = defaultdict(dict)
        for m in sorted(touched):
            result = self._machine_delta(m, jobs, adds.get(m, []))
            if result is None:
                return Delta(False)
            tou += result.tou
            _accumulate(windows[self.region[m]], result.windows, 1)
        return self._summarize(flow, horizon, tou, windows, {})


def _accumulate(target: dict[int, float], source: dict[int, float], sign: int) -> None:
    for b, value in source.items():
        target[b] = target.get(b, 0.0) + sign * value


class _Prefix:
    """Transactional accumulator for an append-only open coalition."""

    def __init__(self, root: RootIndex) -> None:
        self.root = root
        self.moves: list[Move] = []
        self.jobs: set[int] = set()
        self.removed: set[int] = set()
        self.adds: dict[int, list[Span]] = defaultdict(list)
        self.machines: dict[int, _MachineDelta] = {}
        self.windows: dict[int, dict[int, float]] = defaultdict(dict)
        self.machine_tou = self.newest_end = self.flow = 0.0

    def trial(
        self,
        move: Move,
        memo: dict[tuple[int, tuple[Span, ...]], _MachineDelta | None] | None = None,
    ) -> _PrefixTrial | None:
        index = self.root
        if move.job in self.jobs or not _legal(index, move):
            return None
        o = 2 * move.job
        end = move.sd + index.duration[o + 1]
        adds: dict[int, list[Span]] = defaultdict(list)
        adds[move.p].append((o, move.sp, move.sp + index.duration[o]))
        adds[move.d].append((o + 1, move.sd, end))
        machines = {}
        patch: dict[int, dict[int, float]] = defaultdict(dict)
        tou = self.machine_tou
        for m in sorted({index.ms[o], index.ms[o + 1], move.p, move.d}):
            new_spans = adds.get(m, [])
            key = (m, tuple(new_spans))
            if memo is not None and key in memo:
                fresh = memo[key]
            else:
                fresh = index._machine_delta(
                    m, self.jobs, self.adds.get(m, []) + new_spans, move.job
                )
                if memo is not None:
                    memo[key] = fresh
            if fresh is None:
                return None
            changes = patch[index.region[m]]
            if m in self.machines:
                previous = self.machines[m]
                tou -= previous.tou
                _accumulate(changes, previous.windows, -1)
            tou += fresh.tou
            _accumulate(changes, fresh.windows, 1)
            machines[m] = fresh
        newest = max(end, self.newest_end)
        horizon = index._horizon(self.jobs, newest, move.job)
        if horizon > index.limit:
            return None
        flow = self.flow + end - index.ends[o + 1]
        delta = index._summarize(flow, horizon, tou, self.windows, patch)
        return _PrefixTrial(move, delta, machines, dict(adds), dict(patch), tou, newest)

    def commit(self, trial: _PrefixTrial) -> None:
        move = trial.move
        self.moves.append(move)
        self.jobs.add(move.job)
        self.removed.update((2 * move.job, 2 * move.job + 1))
        for m, spans in trial.adds.items():
            self.adds[m].extend(spans)
        for r, edits in trial.window_patch.items():
            _accumulate(self.windows[r], edits, 1)
        self.machines.update(trial.machines)
        self.machine_tou = trial.machine_tou
        self.newest_end = trial.newest_end
        self.flow = trial.delta.flow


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
    """First fit among exact occupancy event ends, in a single linear event sweep."""
    if start > latest:
        return None
    base = idx.events[m]
    if not base and not extras:
        return start
    duration = idx.duration[o]
    comp = idx.compute
    vram = idx.vram
    c_req = comp[o]
    v_req = vram[o]
    mem = idx.machine_vram[m]
    if duration <= 0.0:
        rows = [r for r in idx.rows[m] if r[0] not in excluded and r[2] > start]
        rows.extend(extras)
        for _ in range(len(rows) + 1):
            if start > latest:
                return None
            overlaps = [(x, b) for x, a, b in rows if a < start < b]
            if not overlaps:
                return start
            tc = c_req + sum(comp[x] for x, _ in overlaps)
            tv = v_req + sum(vram[x] for x, _ in overlaps)
            if not (
                (tc > 1.0 and tc - 1.0 > 1e-9 * tc)
                or (tv > mem and tv - mem > (1e-9 * tv if tv > 1.0 else 1e-9))
            ):
                return start
            start = min(b for _, b in overlaps)
        return None
    ex: list[tuple[float, int, int]] = []
    if extras:
        for op, a, b in extras:
            if b > a:
                ex.append((a, 1, op))
                ex.append((b, -1, op))
        if ex:
            ex.sort()
    cand = start
    active = 0
    cur_c = 0.0
    cur_v = 0.0
    prev_t = -inf
    i = 0
    n_base = len(base)
    if not ex:
        while i < n_base:
            t = base[i][0]
            if t > cand:
                if active > 0:
                    tc = c_req + cur_c
                    tv = v_req + cur_v
                    if (tc > 1.0 and tc - 1.0 > 1e-9 * tc) or (
                        tv > mem and tv - mem > (1e-9 * tv if tv > 1.0 else 1e-9)
                    ):
                        if prev_t >= cand + duration:
                            return cand
                        cand = t
                        if cand > latest:
                            return None
                    elif t >= cand + duration:
                        return cand
                elif t >= cand + duration:
                    return cand
            while i < n_base and base[i][0] == t:
                _, sign, op = base[i]
                i += 1
                if op not in excluded:
                    active += sign
                    cur_c += sign * comp[op]
                    cur_v += sign * vram[op]
            if active == 0:
                cur_c = 0.0
                cur_v = 0.0
            prev_t = t
        return cand if cand <= latest else None
    j = 0
    n_ex = len(ex)
    while i < n_base or j < n_ex:
        if i < n_base and (j >= n_ex or base[i][0] <= ex[j][0]):
            t = base[i][0]
        else:
            t = ex[j][0]
        if t > cand:
            if active > 0:
                tc = c_req + cur_c
                tv = v_req + cur_v
                if (tc > 1.0 and tc - 1.0 > 1e-9 * tc) or (
                    tv > mem and tv - mem > (1e-9 * tv if tv > 1.0 else 1e-9)
                ):
                    if prev_t >= cand + duration:
                        return cand
                    cand = t
                    if cand > latest:
                        return None
                elif t >= cand + duration:
                    return cand
            elif t >= cand + duration:
                return cand
        while i < n_base and base[i][0] == t:
            _, sign, op = base[i]
            i += 1
            if op not in excluded:
                active += sign
                cur_c += sign * comp[op]
                cur_v += sign * vram[op]
        while j < n_ex and ex[j][0] == t:
            _, sign, op = ex[j]
            j += 1
            active += sign
            cur_c += sign * comp[op]
            cur_v += sign * vram[op]
        if active == 0:
            cur_c = 0.0
            cur_v = 0.0
        prev_t = t
    return cand if cand <= latest else None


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


@dataclass(frozen=True, slots=True)
class _Offer:
    job: int
    paths: tuple[Move, ...]

    @property
    def primary(self) -> Move:
        return self.paths[0]


@dataclass(slots=True)
class _Graph:
    arcs: dict[int, list[Move]]
    sinks: dict[int, list[_Offer]]
    templates: int


def _hint(idx: RootIndex, move: Move) -> float:
    o = 2 * move.job
    return idx.old_job_cost[move.job] - sum(
        (idx._load(m, phase) + idx.floor[m])
        * idx.integral(idx.region[m], start, start + idx.duration[phase])
        / 3600
        for phase, m, start in ((o, move.p, move.sp), (o + 1, move.d, move.sd))
    )


def _peak_slot_score(idx: RootIndex, m: int, start: float, end: float) -> float:
    region = idx.region[m]
    values = idx.windows[region]
    order = idx.peak_order[region]
    return sum(
        max(0.0, min(end, (b + 1) * WINDOW) - max(start, b * WINDOW)) / WINDOW
        for b in order[:3]
        if not less(values[b], idx.peaks[region], TOL.power)
    )


def _eligible_pairs(
    idx: RootIndex,
    job: int,
    region: int,
    machines: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    op = 2 * job
    problem = idx.problem
    ps = [
        m
        for m in machines
        if 0 in problem.instances[m].phases and idx.vram[op] <= problem.instances[m].vram
    ][:3]
    ds = [
        m
        for m in machines
        if 1 in problem.instances[m].phases and idx.vram[op + 1] <= problem.instances[m].vram
    ][:3]
    if not ps or not ds:
        return ()
    old = idx.ms[op], idx.ms[op + 1]
    # Prefer one route on the lightest machine and alternatives which actually
    # expose different capacity. The packer charges their real KV and floor.
    head = (ps[0], ds[0])
    aligned = [(m, m) for m in ps if m in ds]
    fan = [(m, ds[0]) for m in ps[1:]] + [(ps[0], m) for m in ds[1:]]
    choices = [head, *aligned, *fan]
    return tuple(pair for pair in dict.fromkeys(choices) if pair != old)[:3]


def _arc(idx: RootIndex, j: int, i: int) -> Move | None:
    o = 2 * j
    pm, dm = idx.ms[2 * i : 2 * i + 2]
    if (pm, dm) == (idx.ms[o], idx.ms[o + 1]):
        return None
    release = idx.problem.jobs[j].release
    sp = max(idx.starts[2 * i], release)
    sd = max(
        idx.starts[2 * i + 1],
        sp + idx.duration[o] + idx.problem.jobs[j].kv_delay * (pm != dm),
    )
    move = Move(j, pm, dm, sp, sd, i)
    if not _legal(idx, move):
        return None
    return Move(j, pm, dm, sp, sd, i, _hint(idx, move))


def _physical_neighbors(
    idx: RootIndex,
    j: int,
    by_phase: tuple[list[tuple[float, int]], list[tuple[float, int]]],
    by_machine: tuple[list[tuple[float, int]], ...],
    selected: set[int],
    peak_support: tuple[float, ...],
) -> list[int]:
    o = 2 * j
    found: dict[int, float] = {}
    for phase in (0, 1):
        op = o + phase
        stage = idx.starts[op]
        own = idx.ms[op]
        t = bisect_left(by_phase[phase], (stage, -1))
        nearby = by_phase[phase][max(0, t - 4) : t + 5]
        resident = by_machine[own]
        ready = (
            idx.problem.jobs[j].release
            if phase == 0
            else idx.ends[o] + idx.problem.jobs[j].kv_delay * (idx.ms[o] != own)
        )
        around = bisect_left(resident, (ready, -1))
        # The own-machine entries cover release/KV blockers. Nearby
        # alternate-machine entries cover overlap/packing opportunities.
        for begin, other_op in nearby + resident[max(0, around - 2) : around + 3]:
            other = other_op // 2
            if (
                other == j
                or other not in selected
                or idx.ms[2 * other : 2 * other + 2] == idx.ms[o : o + 2]
            ):
                continue
            overlap = max(0.0, min(idx.ends[op], idx.ends[other_op]) - max(stage, begin))
            machine = idx.ms[other_op]
            c = idx.compute[op] + idx.compute[other_op]
            v = (idx.vram[op] + idx.vram[other_op]) / idx.problem.instances[machine].vram
            complement = min(c, v) if c <= 1.0 and v <= 1.0 else 0.0
            block = idx.ms[other_op] == own and begin < stage and idx.ends[other_op] > ready
            peak = max(peak_support[op], peak_support[other_op])
            if not (block or overlap > 0.0 or peak > 0.0):
                continue
            closeness = 1 / (1 + abs(stage - begin) / WINDOW)
            value = (
                2 * block
                + overlap / max(1.0, idx.duration[op]) * (1.0 + complement)
                + 0.25 * peak
                + 0.2 * closeness
            )
            found[other] = max(found.get(other, 0.0), value)
    return sorted(found, key=lambda other: (-found[other], other))[:4]


def _select_seeds(idx: RootIndex, streams: RNGManager) -> list[int]:
    problem = idx.problem
    n = len(problem.jobs)
    size = 32 if n <= 50 else 48 if n <= 100 else 64
    rng = streams.stream("I05:seed")
    jobs = list(range(n))
    rng.shuffle(jobs)
    wait_order = sorted(jobs, key=lambda j: -(idx.ends[2 * j + 1] - problem.jobs[j].release))
    bill_order = sorted(jobs, key=lambda j: -idx.old_job_cost[j])
    return list(dict.fromkeys(j for triple in zip(wait_order, bill_order, jobs) for j in triple))[
        :size
    ]


def _build_arcs(
    idx: RootIndex,
    selected: list[int],
    per_job: int,
    deadline: float,
    clock: Callable[[], float],
) -> tuple[dict[int, list[Move]], int]:
    sample = set(selected)
    arcs: dict[int, list[Move]] = defaultdict(list)
    templates = 0
    if idx._by_machine is None:
        idx._by_machine = tuple([(a, o) for o, a, _ in row] for row in idx.rows)
    by_machine = idx._by_machine
    by_phase = (
        sorted((idx.starts[2 * j], 2 * j) for j in selected),
        sorted((idx.starts[2 * j + 1], 2 * j + 1) for j in selected),
    )
    peak_cache = idx._peak_support
    peak_scores = [0.0] * len(idx.ms)
    for j in selected:
        for o in (2 * j, 2 * j + 1):
            val = peak_cache.get(o)
            if val is None:
                val = _peak_slot_score(idx, idx.ms[o], idx.starts[o], idx.ends[o])
                peak_cache[o] = val
            peak_scores[o] = val
    peak_support = tuple(peak_scores)
    for j in selected:
        if clock() >= deadline:
            break
        neighbors = _physical_neighbors(idx, j, by_phase, by_machine, sample, peak_support)
        for i in neighbors[:per_job]:
            templates += 1
            arc = _arc(idx, j, i)
            if arc is not None:
                arcs[j].append(arc)
    return {j: a for j, a in arcs.items() if a}, templates


def _build_sinks(
    idx: RootIndex,
    selected: list[int],
    deadline: float,
    clock: Callable[[], float],
) -> tuple[dict[int, list[_Offer]], int]:
    problem = idx.problem
    if idx._regions_sorted is None:
        idx._regions_sorted = tuple(
            sorted(
                range(len(problem.regions)),
                key=lambda r: (idx.tariff_floor[r], problem.regions[r].demand_rate, r),
            )
        )
    if idx._machine_order is None:
        idx._machine_order = tuple(
            tuple(
                sorted(
                    machines, key=lambda m: (idx._load(m, 0) + idx.floor[m], len(idx.rows[m]), m)
                )
            )
            for machines in idx.machine_ids
        )
    regions = idx._regions_sorted
    machine_order = idx._machine_order
    offer_cache = idx._offer_cache
    sinks: dict[int, list[_Offer]] = defaultdict(list)
    templates = 0
    for j in selected:
        if clock() >= deadline:
            break
        cached = offer_cache.get(j)
        if cached is None:
            o = 2 * j
            release = problem.jobs[j].release
            sinks_for_job: list[tuple[int, tuple[tuple[int, int], ...]]] = []
            for r in regions:
                if len(sinks_for_job) == 3:
                    break
                pairs = _eligible_pairs(idx, j, r, machine_order[r])
                if pairs:
                    sinks_for_job.append((r, pairs))
            width = 2 if len(sinks_for_job) == 3 else 3
            job_offers: list[tuple[int, _Offer]] = []
            job_templates = 0
            for r, pairs in sinks_for_job:
                paths = []
                prices: dict[tuple[float, float], tuple[float, float]] = {}
                starts = tuple(
                    dict.fromkeys((release, max(release, idx.cheapest_start[r]), idx.starts[o]))
                )
                for pm, dm in pairs[:width]:
                    job_templates += 1
                    kv = problem.jobs[j].kv_delay * (pm != dm)
                    best: Move | None = None
                    p_kw = idx._load(pm, o) + idx.floor[pm]
                    d_kw = idx._load(dm, o + 1) + idx.floor[dm]
                    for sp in starts:
                        sd = sp + idx.duration[o] + kv
                        ed = sd + idx.duration[o + 1]
                        if ed > idx.limit:
                            continue
                        slot = (sp, sd)
                        if slot not in prices:
                            prices[slot] = (
                                idx.integral(r, sp, sp + idx.duration[o]),
                                idx.integral(r, sd, ed),
                            )
                        p_price, d_price = prices[slot]
                        hint = idx.old_job_cost[j] - (p_kw * p_price + d_kw * d_price) / 3600
                        if best is None or (hint, -sp) > (best.hint, -best.sp):
                            best = Move(j, pm, dm, sp, sd, r, hint)
                    if best is not None:
                        paths.append(best)
                if paths:
                    job_offers.append(
                        (r, _Offer(j, tuple(sorted(paths, key=lambda m: (-m.hint, m.sd)))))
                    )
            cached = (tuple(job_offers), job_templates)
            offer_cache[j] = cached
        job_offers_t, job_templates = cached
        templates += job_templates
        for r, offer in job_offers_t:
            sinks[r].append(offer)
    return dict(sinks), templates


def _build(
    idx: RootIndex,
    streams: RNGManager,
    deadline: float,
    clock: Callable[[], float],
    *,
    build_b: bool = True,
) -> _Graph:
    selected = _select_seeds(idx, streams)
    arcs, arc_templates = _build_arcs(idx, selected, 2 if build_b else 4, deadline, clock)
    if not build_b:
        return _Graph(arcs, {}, arc_templates)
    # Leave at most six B templates per Job after two A attempts. Keep
    # up to three cheapest eligible regions (two paths each, or three paths
    # with fewer sinks) so foreign regions are not crowded out by home.
    sinks, sink_templates = _build_sinks(idx, selected, deadline, clock)
    return _Graph(arcs, sinks, arc_templates + sink_templates)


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


def _track(idx: RootIndex, delta: Delta, frame: Frame, mode: Mode) -> Track | None:
    if not delta.feasible:
        return None
    original = idx.root.evaluation.flow
    planned = original + delta.flow
    if frame.cap is not None and less(frame.cap, planned, TOL.time):
        if less(frame.cap, original, TOL.time) and less(planned, original, TOL.time):
            return "recovery"
        return None
    if delta.bill < -BILL_MARGIN or (mode == "A" and less(planned, original, TOL.time)):
        return "direct"
    if frame.cap is not None and less(frame.cap, original, TOL.time):
        return "direct"
    return None


def _move_key(moves: tuple[Move, ...]) -> tuple[tuple[int, int, int], ...]:
    return tuple(sorted((m.job, m.p, m.d) for m in moves))


def _flex_two_swaps(
    idx: RootIndex,
    graph: _Graph,
    frame: Frame,
    batch: Batch,
    completed: list[Group],
    visited: set[tuple[tuple[int, int, int], ...]],
    deadline: float,
    clock: Callable[[], float],
    max_checks: int = 10,
) -> int:
    checks = 0
    tested_pairs: set[tuple[int, int]] = set()
    problem = idx.problem
    for j in list(graph.arcs)[:16]:
        if clock() >= deadline or checks >= max_checks:
            break
        if sum(g.track == "direct" for g in completed) >= 4:
            break
        jp, jd = idx.ms[2 * j], idx.ms[2 * j + 1]
        j_rel = problem.jobs[j].release
        for arc in graph.arcs[j]:
            if clock() >= deadline or checks >= max_checks:
                break
            if sum(g.track == "direct" for g in completed) >= 4:
                break
            i = arc.target
            if i == j:
                continue
            pair_id = (j, i) if j < i else (i, j)
            if pair_id in tested_pairs:
                continue
            tested_pairs.add(pair_id)
            ip, id_ = idx.ms[2 * i], idx.ms[2 * i + 1]
            variants = [(ip, id_, jp, jd)]
            # Single-phase P/D swaps keep P/D inside the same region when both jobs share regions.
            if idx.region[jp] == idx.region[ip]:
                if ip != jp:
                    variants.append((ip, jd, jp, id_))
                if id_ != jd:
                    variants.append((jp, id_, ip, jd))
            removed = {2 * j, 2 * j + 1, 2 * i, 2 * i + 1}
            i_rel = problem.jobs[i].release
            pair_best: list[Delta] = []
            for njp, njd, nip, nid in variants:
                if clock() >= deadline or checks >= max_checks:
                    break
                if sum(g.track == "direct" for g in completed) >= 4:
                    break
                if (njp, njd) == (jp, jd) and (nip, nid) == (ip, id_):
                    continue
                key = _move_key((Move(j, njp, njd, 0.0, 0.0, i), Move(i, nip, nid, 0.0, 0.0, j)))
                if key in visited:
                    continue
                mpj, mdj = problem.instances[njp], problem.instances[njd]
                mpi, mdi = problem.instances[nip], problem.instances[nid]
                if not (
                    mpj.region == mdj.region
                    and mpi.region == mdi.region
                    and 0 in mpj.phases
                    and not less(mpj.vram, idx.vram[2 * j], TOL.vram)
                    and 1 in mdj.phases
                    and not less(mdj.vram, idx.vram[2 * j + 1], TOL.vram)
                    and 0 in mpi.phases
                    and not less(mpi.vram, idx.vram[2 * i], TOL.vram)
                    and 1 in mdi.phases
                    and not less(mdi.vram, idx.vram[2 * i + 1], TOL.vram)
                ):
                    continue
                adds: dict[int, list[Span]] = {}
                m1 = _place(idx, j, njp, njd, i, j_rel, 0.0, removed, adds, idx.limit)
                if m1 is None:
                    continue
                adds.setdefault(m1.p, []).append((2 * j, m1.sp, m1.sp + idx.duration[2 * j]))
                adds.setdefault(m1.d, []).append(
                    (2 * j + 1, m1.sd, m1.sd + idx.duration[2 * j + 1])
                )
                m2 = _place(idx, i, nip, nid, j, i_rel, 0.0, removed, adds, idx.limit)
                if m2 is None:
                    continue
                visited.add(key)
                checks += 1
                delta = idx.delta((m1, m2))
                if delta.feasible:
                    if any(
                        not less(delta.flow, b.flow, TOL.time)
                        and not less(delta.bill, b.bill, TOL.cost)
                        for b in pair_best
                    ):
                        continue
                    pair_best.append(delta)
                    track = _track(idx, delta, frame, "A")
                    group = Group(
                        "A", (m1, m2), delta, _score(idx, delta, frame), track=track or "direct"
                    )
                    if track is not None:
                        completed.append(group)
                    else:
                        batch.audit.append(group)
    return checks


def _closed(
    idx: RootIndex,
    graph: _Graph,
    frame: Frame,
    batch: Batch,
    deadline: float,
    clock: Callable[[], float],
) -> list[Group]:
    completed: list[Group] = []
    visited: set[tuple[tuple[int, int, int], ...]] = set()
    frontier: list[tuple[Move, ...]] = [(e,) for j in list(graph.arcs)[:16] for e in graph.arcs[j]]
    n = len(idx.problem.jobs)
    limit = 96 if n <= 50 else 128 if n <= 100 else 176
    delta_limit = 24 if n <= 100 else 32
    flex_checks = _flex_two_swaps(
        idx, graph, frame, batch, completed, visited, deadline, clock, min(10, delta_limit)
    )
    expanded = delta_checks = flex_checks
    for depth in (2, 3, 4, 5, 6):
        if sum(g.track == "direct" for g in completed) >= 4:
            break
        if depth > 4 and (frame.tight or frame.weight[0] >= 0.8) and completed:
            break
        following = []
        for path in frontier:
            if clock() >= deadline or expanded >= limit or delta_checks >= delta_limit:
                break
            outgoing = list(graph.arcs.get(path[-1].target, ()))
            if depth == 2 and not any(e.target == path[0].job for e in outgoing):
                closing = _arc(idx, path[-1].target, path[0].job)
                if closing is not None:
                    outgoing.insert(0, closing)
            for e in outgoing:
                expanded += 1
                chain = (*path, e)
                jobs = tuple(x.job for x in chain)
                if len(set(jobs)) < len(jobs):
                    continue
                if e.target == jobs[0]:
                    key = _move_key(chain)
                    if key in visited:
                        continue
                    visited.add(key)
                    delta_checks += 1
                    delta = idx.delta(chain)
                    if delta.feasible:
                        track = _track(idx, delta, frame, "A")
                        group = Group(
                            "A", chain, delta, _score(idx, delta, frame), track=track or "direct"
                        )
                        if track is not None:
                            completed.append(group)
                        else:
                            batch.audit.append(group)
                    if delta_checks >= delta_limit:
                        break
                elif e.target not in jobs:
                    following.append(chain)
        if (
            sum(g.track == "direct" for g in completed) >= 4
            or not following
            or expanded >= limit
            or delta_checks >= delta_limit
            or clock() >= deadline
        ):
            break
        following.sort(key=lambda path: (-sum(m.hint for m in path), tuple(m.job for m in path)))
        frontier = following[:32]
    batch.counts["closed_states"] = expanded
    batch.counts["flex_swaps"] = flex_checks
    completed.sort(key=lambda g: (g.track == "recovery", g.score, len(g.moves)))
    return completed[:4]


def _opening_bound(idx: RootIndex, ordered: list[_Offer], remaining: int) -> float:
    # Favorable removal of all source loads and floor, all base idle and all
    # demand covers every group in the static bill-only template domain.
    savings = sorted((idx.old_job_cost[offer.job] for offer in ordered), reverse=True)
    return fsum(savings[:remaining]) + idx.baseline_idle_tou + sum(idx.root.evaluation.demand)


def _placement_key(idx: RootIndex, frame: Frame, trial: _PrefixTrial) -> tuple:
    fscale = max(1.0, frame.top[0] - frame.ideal[0])
    bscale = max(0.01, frame.top[1] - frame.ideal[1])
    wf, wb = frame.weight
    delta = trial.delta
    return (
        wf * delta.flow / fscale + wb * delta.bill / bscale,
        delta.bill,
        delta.flow,
        trial.move.sd,
        trial.move.p,
        trial.move.d,
    )


def _pack_offer(
    idx: RootIndex,
    prefix: _Prefix,
    offer: _Offer,
    region: int,
    frame: Frame,
    ceiling: float,
    deadline: float,
    clock: Callable[[], float],
    *,
    tight: bool = False,
    promote: bool = False,
) -> tuple[_PrefixTrial | None, bool]:
    """Try distinct placements against the same immutable prefix snapshot."""
    job = offer.job
    o = 2 * job
    removed = prefix.removed | {o, o + 1}
    release = idx.problem.jobs[job].release
    best = promoted = None
    memo: dict[tuple[int, tuple[Span, ...]], _MachineDelta | None] = {}
    excluded_by_peak = False
    bill_focused = frame.weight[0] < 0.2 and not tight
    for edge in offer.paths:
        if clock() >= deadline:
            break
        move = _place(
            idx, job, edge.p, edge.d, region, edge.sp, edge.sd, removed, prefix.adds, idx.limit
        )
        earliest_sd = (
            release + idx.duration[o] + idx.problem.jobs[job].kv_delay * (edge.p != edge.d)
        )
        if (move is None or move.sd > edge.sd + WINDOW) and (
            edge.sp > release + TOL.time or edge.sd > earliest_sd + TOL.time
        ):
            alternate = _place(
                idx,
                job,
                edge.p,
                edge.d,
                region,
                release,
                0.0,
                removed,
                prefix.adds,
                idx.limit,
            )
            if alternate is not None and (move is None or alternate.sd < move.sd):
                move = alternate
        if move is None:
            continue
        trial = prefix.trial(move, memo)
        if trial is None:
            continue
        excess = trial.delta.peaks[region] - idx.peaks[region]
        if excess > ceiling + TOL.power:
            excluded_by_peak = True
            if promote and (
                promoted is None
                or _placement_key(idx, frame, trial) < _placement_key(idx, frame, promoted)
            ):
                promoted = trial
            if bill_focused and move.sp <= edge.sp + TOL.time and move.sd <= edge.sd + TOL.time:
                break
            continue
        if (
            tight
            and frame.cap is not None
            and less(frame.cap, idx.root.evaluation.flow + trial.delta.flow, TOL.time)
        ):
            continue
        if best is None or _placement_key(idx, frame, trial) < _placement_key(idx, frame, best):
            best = trial
        if bill_focused or (move.sp <= edge.sp + TOL.time and move.sd <= edge.sd + TOL.time):
            break
    return best if best is not None else promoted, excluded_by_peak


def _peak_tiers(idx: RootIndex, region: int, initial: list[_Offer]) -> list[float]:
    primaries = [offer.primary for offer in initial[:4]]
    samples = [idx.delta((m,)) for m in primaries]
    if len(primaries) > 1:
        samples.append(idx.delta(tuple(primaries[:2])))
    values = sorted(
        d.peaks[region] - idx.peaks[region]
        for d in samples
        if d.feasible and d.peaks[region] > idx.peaks[region] + TOL.power
    )
    if not values:
        return [0.0]
    return sorted({0.0, values[(len(values) - 1) // 2], values[-1]})


def _source_peak_credit(idx: RootIndex, job: int) -> float:
    """Upper-bound demand bill credit (CNY) from removing `job` from source near-peak windows."""
    o = 2 * job
    credit = 0.0
    for op in (o, o + 1):
        m = idx.ms[op]
        src = idx.region[m]
        rate = idx.problem.regions[src].demand_rate
        peak = idx.peaks[src]
        wins = idx.windows[src]
        a, b = idx.starts[op], idx.ends[op]
        if rate <= 0.0 or peak <= TOL.power or b <= a:
            continue
        kw = idx._load(m, op) + idx.floor[m]
        for w in range(int(a // WINDOW), ceil(b / WINDOW)):
            if w < len(wins) and wins[w] >= 0.95 * peak - TOL.power:
                width = min(b, (w + 1) * WINDOW) - max(a, w * WINDOW)
                if width > 0.0:
                    credit += rate * kw * (width / WINDOW) * ((wins[w] / peak) ** 2)
    return credit


def _lands_in_valley(idx: RootIndex, move: Move) -> bool:
    """Return True if all touched target windows are existing valleys that fit marginal load."""
    region = move.target
    peak = idx.peaks[region]
    wins = idx.windows[region]
    if peak <= TOL.power or not wins:
        return False
    added: dict[int, float] = {}
    for op, machine, start in (
        (2 * move.job, move.p, move.sp),
        (2 * move.job + 1, move.d, move.sd),
    ):
        end = start + idx.duration[op]
        if end <= start:
            continue
        kw = idx._load(machine, op)
        for w in range(int(start // WINDOW), ceil(end / WINDOW)):
            if w >= len(wins):
                return False
            width = min(end, (w + 1) * WINDOW) - max(start, w * WINDOW)
            if width > 0.0:
                added[w] = added.get(w, 0.0) + kw * width / WINDOW
    return bool(added) and all(
        wins[w] < peak - TOL.power and wins[w] + delta <= peak + TOL.power
        for w, delta in added.items()
    )


def _open(
    idx: RootIndex,
    graph: _Graph,
    frame: Frame,
    batch: Batch,
    deadline: float,
    clock: Callable[[], float],
    *,
    tight: bool = False,
) -> list[Group]:
    n = len(idx.problem.jobs)
    wf, wb = frame.weight
    u = wf / (wf + wb) if wf + wb else 0.5
    maximum = min(n, 4 if tight else min(16, 2 + int(14 * (1 - u) ** 2 + 0.5)))
    limit = 20 if tight else (32 if n <= 50 else 48 if n <= 100 else 64)
    best: list[Group] = []
    tried = promotions = 0
    targets = sorted(
        graph.sinks, key=lambda r: (-max(offer.primary.hint for offer in graph.sinks[r]), r)
    )
    for region in targets:
        if clock() >= deadline or tried >= limit:
            break
        edges = graph.sinks[region]
        upper = _opening_bound(idx, edges, maximum)
        root_in_cap = frame.cap is None or not less(frame.cap, idx.root.evaluation.flow, TOL.time)
        if upper < BILL_MARGIN - TOL.cost and (tight or root_in_cap):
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
        initial = sorted(edges, key=lambda x: (-x.primary.hint, x.primary.sp, x.job))
        ranked_ratio = sorted(
            edges,
            key=lambda x: (
                -x.primary.hint / (1 + x.primary.sd - idx.problem.jobs[x.job].release),
                x.job,
            ),
        )
        tiers = [0.0] if tight else _peak_tiers(idx, region, initial)
        batch.counts["tiers"] = batch.counts.get("tiers", 0) + len(tiers)
        # Try a bounded zero-target-peak valley pre-pass first when initial
        # offers would lift target peak, then dynamically share remaining budget.
        branches: list[tuple[list[_Offer], float, int, int, bool]] = []
        if not tight and tiers[-1] > TOL.power:
            valley = [x for x in edges if any(_lands_in_valley(idx, m) for m in x.paths)]
            if valley:
                valley.sort(
                    key=lambda x: (
                        -(x.primary.hint + _source_peak_credit(idx, x.job)),
                        x.primary.sp,
                        x.job,
                    )
                )
                branches.append((valley, 0.0, 0, min(12, len(valley)), True))
        branches.append((initial, tiers[-1], 0, -1, False))
        branches.append((ranked_ratio, tiers[-1], 0 if tight else 4, -2, False))
        region_cap = min(limit, tried + 10) if tight else limit
        rem_after_valley = region_cap - tried
        for ordered, start_ceiling, start_promos, budget_code, is_valley in branches:
            if budget_code == -1:
                rem_after_valley = max(0, region_cap - tried)
                budget = max(6 if tight else 16, (rem_after_valley * 2) // 3)
            elif budget_code == -2:
                budget = max(4 if tight else 16, rem_after_valley - (rem_after_valley * 2) // 3)
            else:
                budget = budget_code
            prefix = _Prefix(idx)
            ceiling = start_ceiling
            promotions_left = start_promos
            first = 0
            first_track: Track = "direct"
            fallback: Group | None = None
            best_after: Group | None = None
            branch_end = min(region_cap, tried + budget)
            for offer in ordered:
                if clock() >= deadline or tried >= branch_end or len(prefix.moves) >= maximum:
                    break
                tried += 1
                trial, blocked = _pack_offer(
                    idx,
                    prefix,
                    offer,
                    region,
                    frame,
                    ceiling,
                    deadline,
                    clock,
                    tight=tight,
                    promote=promotions_left > 0,
                )
                if (
                    trial is not None
                    and trial.delta.peaks[region] - idx.peaks[region] > ceiling + TOL.power
                ):
                    ceiling = trial.delta.peaks[region] - idx.peaks[region]
                    promotions_left -= 1
                    promotions += 1
                if trial is None:
                    if blocked:
                        batch.counts["tier_rejections"] = batch.counts.get("tier_rejections", 0) + 1
                    continue
                prefix.commit(trial)
                k = len(prefix.moves)
                delta = trial.delta
                track = _track(idx, delta, frame, "B")
                if tight and track != "direct":
                    track = None
                group = Group(
                    "B",
                    tuple(prefix.moves),
                    delta,
                    _score(idx, delta, frame),
                    0,
                    first,
                    track or "direct",
                    tight,
                )
                if first:
                    if (not tight or track == "direct") and (
                        best_after is None or group.score < best_after.score
                    ):
                        best_after = Group(
                            "B",
                            group.moves,
                            delta,
                            group.score,
                            0 if is_valley else 1,
                            first,
                            track or first_track,
                            tight,
                        )
                    if k == min(first + 2, maximum):
                        break
                elif track is not None and (
                    k >= 2 or delta.peaks[region] <= idx.peaks[region] + TOL.power
                ):
                    first = k
                    first_track = track
                    best.append(Group("B", group.moves, delta, group.score, 0, first, track, tight))
                elif k >= 2 and (fallback is None or delta.bill < fallback.delta.bill):
                    fallback = group
            if best_after is not None:
                best.append(best_after)
            if fallback is not None:
                batch.audit.append(fallback)
            if len(prefix.moves) >= maximum:
                batch.counts["capacity_exhausted"] = batch.counts.get("capacity_exhausted", 0) + 1
            if not first and prefix.moves:
                batch.counts["proxy_no_crossing"] = batch.counts.get("proxy_no_crossing", 0) + 1
    batch.counts["open_states"] = tried
    batch.counts["peak_promotions"] = promotions
    return best


def _flow_cutoff(idx: RootIndex, frame: Frame, track: Track) -> float | None:
    return idx.root.evaluation.flow if track == "recovery" else frame.cap


def _flow_pruned(idx: RootIndex, frame: Frame, track: Track, bound: float) -> bool:
    threshold = _flow_cutoff(idx, frame, track)
    if threshold is None:
        return False
    if track == "recovery":
        return not less(bound, threshold, TOL.time)
    return less(threshold, bound, TOL.time)


def generate(
    index: RootIndex,
    frame: Frame,
    streams: RNGManager,
    *,
    mode: Route = "AB",
    deadline: float = inf,
    clock: Callable[[], float] = perf_counter,
) -> Batch:
    """Generate bounded, unique static groups and separate proxy-audit candidates."""
    batch = Batch()
    start = clock()
    wf, wb = frame.weight
    u = wf / (wf + wb) if wf + wb else 0.5
    tight_b = (
        mode == "AB_tightB"
        and frame.tight
        and frame.cap is not None
        and not less(frame.cap, index.root.evaluation.flow, TOL.time)
    )
    bill_route = (mode in ("AB", "AB_tightB") and not frame.tight and u < 0.8) or tight_b
    selected = _select_seeds(index, streams)
    arcs: dict[int, list[Move]] | None = None
    sinks: dict[int, list[_Offer]] | None = None
    templates = 0
    per_job = 2 if bill_route else 4
    build_s = clock() - start

    def ensure_arcs() -> dict[int, list[Move]]:
        nonlocal arcs, templates, build_s
        if arcs is None:
            t0 = clock()
            arcs, count = _build_arcs(index, selected, per_job, deadline, clock)
            build_s += clock() - t0
            templates += count
        return arcs

    def ensure_sinks() -> dict[int, list[_Offer]]:
        nonlocal sinks, templates, build_s
        if sinks is None:
            t0 = clock()
            sinks, count = _build_sinks(index, selected, deadline, clock)
            build_s += clock() - t0
            templates += count
        return sinks

    b_hint = 0.0
    b_scale = max(0.05, 0.1 * max(frame.top[1] - frame.ideal[1], 0.01))
    if not bill_route:
        order: tuple[str, ...] = ("A",)
    elif tight_b:
        order = ("A", "B")
    elif u < 0.4:
        b_hint = max((e.primary.hint for row in ensure_sinks().values() for e in row), default=0.0)
        signal = max(-12.0, min(12.0, 4 * (0.5 - u) + b_hint / b_scale))
        probability = max(0.1, min(0.9, 1 / (1 + exp(-signal))))
        order = ("B", "A") if streams.stream("I05:route").random() < probability else ("A", "B")
    else:
        a_arcs = ensure_arcs()
        a_hint = max((e.hint for row in a_arcs.values() for e in row), default=0.0)
        signal = max(-12.0, min(12.0, 4 * (0.5 - u) - a_hint / b_scale))
        probability = 1.0 if not a_arcs else max(0.1, min(0.9, 1 / (1 + exp(-signal))))
        order = ("B", "A") if streams.stream("I05:route").random() < probability else ("A", "B")
    for shape in order:
        started = clock()
        groups = (
            _closed(index, _Graph(ensure_arcs(), {}, templates), frame, batch, deadline, clock)
            if shape == "A"
            else _open(
                index,
                _Graph({}, ensure_sinks(), templates),
                frame,
                batch,
                deadline,
                clock,
                tight=tight_b,
            )
        )
        batch.times["closed" if shape == "A" else "open"] = clock() - started
        batch.groups.extend(groups)
        if not tight_b:
            direct = [g for g in groups if g.track == "direct"]
            if direct:
                if shape == "B" or u >= 0.4:
                    break
                if b_hint == 0.0:
                    b_hint = max(
                        (e.primary.hint for row in ensure_sinks().values() for e in row),
                        default=0.0,
                    )
                if max(-g.delta.bill for g in direct) >= max(0.01, 0.25 * b_hint):
                    break
    batch.times["build"] = build_s
    batch.counts["templates"] = templates
    batch.counts["edges"] = (sum(map(len, arcs.values())) if arcs is not None else 0) + (
        sum(map(len, sinks.values())) if sinks is not None else 0
    )
    seen = set()
    unique = []
    for g in sorted(
        batch.groups, key=lambda g: (g.bracket, g.track == "recovery", g.score, len(g.moves))
    ):
        key = _move_key(g.moves)
        if key in seen:
            continue
        seen.add(key)
        # Flow lower bounds may certify this declared cap domain. This checks
        # the eventual fixed assignment, not the proxy schedule alone.
        if frame.cap is not None:
            bound = assignment_bound(index.problem, _assignment(index, g.moves))
            threshold = _flow_cutoff(index, frame, g.track)
            assert threshold is not None
            if _flow_pruned(index, frame, g.track, bound.flow):
                batch.certificates.append(
                    dict(
                        domain=f"fixed-ms:any-timing:{g.track}",
                        lower=bound.flow,
                        threshold=threshold,
                        margin=bound.flow - threshold,
                        ms=_assignment(index, g.moves),
                    )
                )
                continue
        unique.append(g)
    batch.groups = unique[:16]
    audit_rng = streams.stream("I05:audit")
    batch.audit = [g for g in batch.audit if audit_rng.random() < 0.1]
    batch.times["score_and_filter"] = max(0.0, clock() - start - sum(batch.times.values()))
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
