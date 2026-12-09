"""Certificate-free source extraction and bounded multi-window coalition assembly."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from random import Random

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.neural_timing.spatial_moves import (
    Mutation,
    Pair,
    SpatialDomain,
    apply_moves,
)
from geo_llm_scheduler.scheduling.resources import ResourceCalendar, _earliest_intervals

from ..duals import DualMap

WINDOW = 900.0
BLOCK_SIZES = (4, 8, 12, 16)


@dataclass(frozen=True)
class Block:
    """A complete legal MS mutation and optional absolute operation anchors."""

    mutation: Mutation
    anchors: tuple[float, ...] | None
    source: int
    receiver: int
    windows: tuple[int, ...]
    atomic_sizes: tuple[int, ...]
    estimated_tou_saving: float
    estimated_entry: float
    estimated_source_peak_saving: float
    estimated_flow_change: float
    crossed_proxy_barrier: bool
    prefix_deficits: int
    atom_windows: tuple[int, ...] = ()


_Member = tuple[int, Pair, float, float]
_Interval = tuple[int, float, float]
_MS = tuple[int, ...]


@dataclass(frozen=True)
class _Placement:
    members: tuple[_Member, ...]
    added: dict[int, list[_Interval]]
    cash: float
    peak: float
    flow: float
    window: int


def _overlap(a: float, b: float, x: float, y: float) -> float:
    return max(0.0, min(b, y) - max(a, x))


def _cash(p: ProblemInstance, region: int, start: float, end: float) -> float:
    return sum(
        _overlap(start, end, t.start, t.end) * t.price / 3600.0
        for t in p.regions[region].tariffs
    )


def _window_area(target: dict[int, float], a: float, b: float, kw: float) -> None:
    if kw == 0.0:
        return
    for win in range(int(a // WINDOW), ceil(b / WINDOW)):
        target[win] += kw * _overlap(a, b, win * WINDOW, (win + 1) * WINDOW) / WINDOW


class CoalitionSearch:
    """Instance-local operators sharing the same random-control block sizes."""

    def __init__(self, domain: SpatialDomain, rng: Random) -> None:
        self.p = domain.problem
        self.domain = domain
        self.rng = rng
        self.min_price = tuple(min(t.price for t in r.tariffs) for r in self.p.regions)
        self.horizon = min(r.tariffs[-1].end for r in self.p.regions)
        self.duration = tuple(self.p.profile(o).duration for o in range(self.p.operation_count))
        self._cheap = tuple(tuple(sorted(r.tariffs, key=lambda t: (t.price, t.start))[:3])
                            for r in self.p.regions)

    def _routes(
        self, parent: Candidate, dual: DualMap | None
    ) -> list[tuple[int, int, int | None, list[int]]]:
        p = self.p
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for j, m in enumerate(parent.genotype.ms[::2]):
            src = p.instances[m].region
            for dst in self.domain.groups[j]:
                if dst != src:
                    groups[src, dst].append(j)
        windows = parent.evaluation.windows
        pressure = {}
        for r, power in enumerate(windows):
            prices = tuple(_cash(p, r, w * WINDOW, (w + 1) * WINDOW) * 4
                           for w in range(len(power)))
            dark = {} if dual is None else {w: abs(v) for (region,w),v in dual.peak_duals.items() if region==r}
            best = max(range(len(power)), key=lambda w: (dark.get(w, 0.0), power[w] * prices[w], -w),
                       default=None)
            pressure[r] = (best, dark.get(best,0.0))
        max_dark = max((amount for _, amount in pressure.values()), default=0.) or 1.
        prices = [self.domain.region_tariff_proxy[r] for r in self.domain.routing_regions]
        price_span = max(prices, default=0.) - min(prices, default=0.)
        def priority(item: tuple[int, int]) -> tuple[float, float, float, int, int]:
            src, dst = item
            price = self.domain.region_tariff_proxy
            headroom = max(windows[dst], default=0.0) - min(windows[dst], default=0.0)
            slack = 0 if dual is None else sum(r==dst for r,w in dual.slack_zero_windows)
            signal = pressure[src][1]/max_dark
            contrast = price[src]-price[dst] + self.min_price[src]-self.min_price[dst]
            guided = max(.05, price_span)*(.75*signal+.04*min(5, slack))
            return contrast+guided, signal, headroom, -src, -dst
        return [(a, b, pressure[a][0], groups[a,b]) for a,b in sorted(groups, key=priority, reverse=True)]

    def _atoms(
        self, jobs: Sequence[int], starts: Sequence[float], ms: Sequence[int]
    ) -> list[tuple[int, ...]]:
        if self.p.power_model.beta < 0.25:
            return [(j,) for j in jobs]
        remaining = set(jobs)
        ranked = []
        per_machine: dict[int, list[int]] = defaultdict(list)
        for j in jobs:
            for o in (2*j, 2*j+1):
                per_machine[ms[o]].append(o)
        for machine, ops in per_machine.items():
            ops.sort(key=lambda o: (starts[o], o))
            for i, o in enumerate(ops):
                end = starts[o]+self.duration[o]
                for q in ops[i+1:]:
                    if starts[q] >= end:
                        break
                    if q//2 == o//2:
                        continue
                    overlap = _overlap(starts[o], end, starts[q], starts[q]+self.duration[q])
                    if overlap >= 0.55 * min(self.duration[o], self.duration[q]):
                        ranked.append((overlap * self.p.floor_kw(machine), min(o//2,q//2), max(o//2,q//2)))
        atoms = []
        for _, a, b in sorted(ranked, key=lambda pair:(-pair[0],pair[1],pair[2])):
            if a in remaining and b in remaining:
                remaining.difference_update((a,b))
                atoms.append((a,b))
        return atoms + [(j,) for j in sorted(remaining)]

    def _deltas(
        self, region: int, added: Mapping[int, Sequence[tuple[int,float,float]]],
        removed: frozenset[int], background: Mapping[int, Sequence[tuple[int,float,float]]],
    ) -> tuple[float, tuple[tuple[int, float], ...]]:
        p = self.p
        dw: dict[int,float] = defaultdict(float)
        energy = 0.
        for m, changes in added.items():
            old = background[m]
            old_floor = [(a,b) for _,a,b in old]
            new_floor = [(a,b) for o,a,b in old if o not in removed]+[(a,b) for _,a,b in changes]
            for floor, sign in ((old_floor,-1),(new_floor,1)):
                for a,b in _union(floor):
                    k = sign*p.floor_kw(m)
                    energy += k*_cash(p,region,a,b)
                    _window_area(dw,a,b,k)
            for sign, rows in ((-1, ((o,a,b) for o,a,b in old if o in removed)),(1,iter(changes))):
                for o,a,b in rows:
                    k = sign*p.load_kw(o,m)
                    energy += k*_cash(p,region,a,b)
                    _window_area(dw,a,b,k)
        return energy, tuple(sorted(dw.items()))

    def _window_targets(
        self, parent: Candidate, dst: int, jobs: tuple[int, ...], dual: DualMap | None
    ) -> dict[int, float]:
        release = max(self.p.jobs[j].release for j in jobs)
        first = parent.schedule.starts[2*jobs[0]]
        targets: dict[int, float] = {}

        def add(onset: float) -> None:
            if onset < self.horizon:
                win = int(onset // WINDOW)
                targets.setdefault(win, onset)

        # Each of the least expensive segments can supply multiple windows,
        # including a partial first window whose tariff changes mid-window.
        for tariff in self._cheap[dst]:
            onset = max(release, tariff.start)
            win = int(onset // WINDOW)
            for target in (onset, (win+1)*WINDOW, (win+2)*WINDOW):
                if target < tariff.end:
                    add(target)
        add(release)
        add(max(release, first))
        if dual is not None:
            nearby = sorted((w for r,w in dual.slack_zero_windows if r == dst),
                            key=lambda w: abs(w-int(first//WINDOW)))
            for win in nearby[:2]:
                if (win+1)*WINDOW > release:
                    add(max(release, win*WINDOW))
        return targets

    def _place(
        self, parent: Candidate, dst: int, jobs: tuple[int, ...], onset: float,
        calendar: ResourceCalendar,
    ) -> tuple[_Member, ...]:
        """Try one window against the shared calendar with a private atom overlay."""
        trial: dict[int, list[_Interval]] = defaultdict(list)
        members: list[_Member] = []

        def earliest(machine: int, operation: int, target: float) -> float:
            if not trial[machine]:
                return calendar.earliest(machine, operation, target)
            return _earliest_intervals(self.p, machine, operation, target,
                                       sorted(calendar.items[machine]+trial[machine]))

        for j in jobs:
            o = 2*j
            release = max(self.p.jobs[j].release, onset)
            paths = self.domain.groups[j][dst]
            prefill = {m: earliest(m, o, release) for m in dict.fromkeys(m for m, _ in paths)}
            options = []
            for mp, md in paths:
                ps = prefill[mp]
                ready = ps+self.duration[o]+(self.p.jobs[j].kv_delay if mp != md else 0.)
                ds = earliest(md, o+1, ready)
                end = ds+self.duration[o+1]
                if end <= self.horizon:
                    colocated = bool(members and (mp, md) == members[0][1])
                    options.append((end, not colocated, mp != md, ps, ds, mp, md))
            if not options:
                return ()
            end, _, _, ps, ds, mp, md = min(options)
            trial[mp].append((o, ps, ps+self.duration[o]))
            trial[md].append((o+1, ds, end))
            members.append((j, (mp, md), ps, ds))
        return tuple(members)

    def _placement(
        self, parent: Candidate, dst: int, jobs: tuple[int, ...],
        calendar: ResourceCalendar, background: Mapping[int, Sequence[_Interval]],
        placed: dict[int, list[_Interval]], used: Counter[int], dual: DualMap | None,
        allowed: Callable[[], bool],
    ) -> _Placement | None:
        targets = self._window_targets(parent, dst, jobs, dual)
        windows = parent.evaluation.windows[dst]
        region = self.p.regions[dst]
        original = max(windows, default=0.)
        order = sorted(targets, key=lambda w: (
            _cash(self.p, dst, targets[w], min(self.horizon, targets[w]+WINDOW)) * 4
            + .07*used[w], targets[w]))
        best: _Placement | None = None
        best_key: tuple[float, int, float, int] | None = None
        # Try at most four cheap/current-slack windows per atom. Re-evaluate
        # target peak on the complete placed prefix and prefer the lower charge.
        for win in order[:4]:
            if not allowed():
                break
            members = self._place(parent, dst, jobs, targets[win], calendar)
            if not members:
                continue
            additions = {m: list(v) for m,v in placed.items()}
            flow = 0.
            for j, (mp, md), ps, ds in members:
                for o, m, a in ((2*j, mp, ps), (2*j+1, md, ds)):
                    additions.setdefault(m, []).append((o, a, a+self.duration[o]))
                flow += ds-parent.schedule.starts[2*j+1]
            cash, delta = self._deltas(dst, additions, frozenset(), background)
            peak = max(0., _peak(windows, dict(delta))-original)*region.demand_rate
            # Use actual onset window after resource waiting, not the request.
            actual = min(int(ps//WINDOW) for _,_,ps,_ in members)
            key = (cash+peak+.00025*max(0., flow), used[actual], flow, actual)
            if best_key is None or key < best_key:
                best_key = key
                best = _Placement(members, additions, cash, peak, flow, actual)
        return best

    def propose(
        self, parent: Candidate, mode: str, dual: DualMap | None = None,
        allowed: Callable[[], bool] = lambda: True,
        *,
        seen: Callable[[_MS], bool] = lambda _: False,
        route_log: list[dict] | None = None,
    ) -> tuple[Block, ...]:
        """Generate common-sized prefixes, retrying bounded alternative directed routes."""
        if mode not in ("coalition_nodual", "pdcs_full", "random_block"):
            raise ValueError(f"Unknown coalition mode {mode}")
        min_jobs = 2 if mode == "random_block" else BLOCK_SIZES[0]
        routes = [r for r in self._routes(parent, dual if mode=="pdcs_full" else None)
                  if len(r[3]) >= min_jobs]
        if not routes:
            return ()
        if mode == "random_block":
            src,dst,_,jobs=self.rng.choice(routes)
            jobs=sorted(jobs)
            self.rng.shuffle(jobs)
            blocks=[]
            for k in _sizes(len(jobs)):
                if not allowed():
                    break
                moves={j:self.rng.choice(self.domain.groups[j][dst]) for j in jobs[:k]}
                mutation=apply_moves(self.p,parent.genotype.ms,"random_block",moves)
                assert mutation is not None
                blocks.append(Block(mutation,None,src,dst,(),(1,)*k,0.,0.,0.,0.,False,0))
            return tuple(blocks)

        bg: dict[int, list[_Interval]] = defaultdict(list)
        for o,m in enumerate(parent.genotype.ms):
            a = parent.schedule.starts[o]
            bg[m].append((o, a, a+self.duration[o]))

        winners: dict[int, Block] = {}
        for src,dst,pressure,jobs in routes[:3]:
            if not allowed():
                break
            examined = dict(source=src, receiver=dst, jobs=len(jobs), seen=0, emitted=[],
                            unplaced_atoms=0, ended="completed", proxy_k_star=None)
            if route_log is not None:
                route_log.append(examined)
            self._assemble(parent, mode, src, dst, pressure, jobs, bg, dual, allowed,
                           seen, winners, examined)
            # Common sizes, with at most four complete evaluations per pulse.
            if len(winners) == len(BLOCK_SIZES):
                break
        return tuple(winners[k] for k in sorted(winners))

    def _assemble(
        self, parent: Candidate, mode: str, src: int, dst: int, pressure: int | None,
        jobs: list[int], background: Mapping[int, Sequence[_Interval]], dual: DualMap | None,
        allowed: Callable[[], bool], seen: Callable[[_MS], bool], winners: dict[int, Block],
        examined: dict,
    ) -> None:
        p = self.p
        ms = parent.genotype.ms
        starts = parent.schedule.starts
        jobs = sorted(jobs, key=lambda j: (
            -(sum(p.load_kw(o, ms[o])*self.duration[o] for o in (2*j, 2*j+1))
              if p.power_model.beta < .25 else self.duration[2*j]+self.duration[2*j+1]),
            starts[2*j], j,
        ))[:48]
        atoms = self._atoms(jobs, starts, ms)
        candidate_atoms = []
        for atom in atoms:
            if not allowed():
                examined["ended"] = "proposal_deadline"
                break
            removed = frozenset(o for j in atom for o in (2*j, 2*j+1))
            src_machines: dict[int, list[_Interval]] = {ms[o]: [] for o in removed}
            cash, delta = self._deltas(src, src_machines, removed, background)
            pressure_gain = 0. if pressure is None else max(0., -dict(delta).get(pressure, 0.))
            candidate_atoms.append(((-cash+.12*pressure_gain)/len(atom), atom))
        atoms = [atom for _,atom in sorted(candidate_atoms, key=lambda a: (-a[0], a[1]))]
        calendar = ResourceCalendar(p)
        for m in range(len(p.instances)):
            if p.instances[m].region == dst:
                for o,a,_ in background[m]:
                    calendar.commit(m,o,a)
        moves: dict[int, Pair] = {}
        anchors = list(starts)
        used: Counter[int] = Counter()
        sizes: list[int] = []
        atom_windows: list[int] = []
        to_add: dict[int, list[_Interval]] = {}
        to_remove: dict[int, list[_Interval]] = {}
        removed_ops: set[int] = set()
        source = parent.evaluation.windows[src]
        sr = p.regions[src].demand_rate
        flow = 0.
        crossed = False
        deficit = 0
        tried = 0
        for goal in _sizes(len(jobs)):
            while len(moves) < goal:
                if not allowed():
                    examined["ended"] = "proposal_deadline"
                    return
                i = next((i for i,a in enumerate(atoms) if len(a) <= goal-len(moves)), None)
                if i is None:
                    break
                atom = atoms.pop(i)
                tried += 1
                placed = self._placement(parent, dst, atom, calendar, background, to_add, used,
                                         dual, allowed)
                if placed is None:
                    examined["unplaced_atoms"] += 1
                    # Don't consume the entire route budget on repeated impossible atoms.
                    if tried >= 4 and len(moves) < 2 and examined["unplaced_atoms"] >= 3:
                        break
                    continue
                to_add = placed.added
                for j, (mp, md), ps, ds in placed.members:
                    moves[j] = mp,md
                    anchors[2*j:2*j+2] = ps,ds
                    for o,m,a in ((2*j,mp,ps),(2*j+1,md,ds)):
                        calendar.commit(m,o,a)
                        to_remove.setdefault(ms[o], [])
                        removed_ops.add(o)
                sizes.append(len(atom))
                flow += placed.flow
                used[placed.window] += 1
                atom_windows.append(placed.window)
                removed_cash, removed = self._deltas(src,to_remove,frozenset(removed_ops),background)
                totals = -removed_cash-placed.cash
                entry = placed.peak
                relieved = max(0.,max(source,default=0.)-_peak(source,dict(removed)))*sr
                hit = totals+relieved > entry+1e-9
                deficit += not hit
                if hit and not crossed:
                    examined["proxy_k_star"] = len(moves)
                crossed = crossed or hit
            if len(moves) != goal or goal in winners:
                continue
            mutation = apply_moves(p,parent.genotype.ms,mode,moves)
            assert mutation is not None
            if seen(mutation.ms):
                examined["seen"] += 1
                continue
            examined["emitted"].append(goal)
            winners[goal] = Block(mutation, tuple(anchors), src, dst, tuple(sorted(used)), tuple(sizes),
                                  totals, entry, relieved, flow, crossed, deficit, tuple(atom_windows))


def _peak(windows: Sequence[float], delta: Mapping[int,float]) -> float:
    return max((windows[w]+delta.get(w,0.) if w<len(windows) else delta.get(w,0.)
                for w in set(range(len(windows))) | delta.keys()),default=0.)


def _sizes(n: int) -> tuple[int,...]:
    return tuple(v for v in BLOCK_SIZES if v <= n)


def _union(intervals: Sequence[tuple[float,float]]) -> list[tuple[float,float]]:
    merged=[]
    for a,b in sorted(intervals):
        if not merged or a>merged[-1][1]:
            merged.append((a,b))
        else:
            x,y=merged[-1]
            merged[-1]=(x,max(b,y))
    return merged

