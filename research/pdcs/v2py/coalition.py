"""Certificate-free source extraction and bounded multi-window coalition assembly."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil, inf
from random import Random
from time import perf_counter

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.neural_timing.spatial_moves import (
    Mutation, Pair, SpatialDomain, apply_moves,
)
from geo_llm_scheduler.scheduling.resources import ResourceCalendar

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


@dataclass(frozen=True)
class _Unit:
    jobs: tuple[int, ...]
    saving: float
    members: tuple[tuple[int, Pair, float, float], ...]
    added: tuple[tuple[int, float], ...]
    removed: tuple[tuple[int, float], ...]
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

    def _unit(
        self, parent: Candidate, src: int, dst: int, jobs: tuple[int,...],
        background: Mapping[int, Sequence[tuple[int,float,float]]],
        pressure: int | None, dual: DualMap | None,
    ) -> _Unit | None:
        p = self.p
        starts = parent.schedule.starts
        ms = parent.genotype.ms
        ops = frozenset(o for j in jobs for o in (2*j,2*j+1))
        old = {ms[o]: [] for o in ops}
        saved, removed = self._deltas(src,old,ops,background)
        opportunities = {int(starts[2*jobs[0]]//WINDOW), int(max(p.jobs[j].release for j in jobs)//WINDOW)}
        for tariff in sorted(p.regions[dst].tariffs, key=lambda x:(x.price,x.start))[:3]:
            window=max(int(tariff.start//WINDOW), int(max(p.jobs[j].release for j in jobs)//WINDOW))
            if window*WINDOW < tariff.end:
                opportunities.add(window)
        windows = parent.evaluation.windows[dst]
        potentials = [] if dual is None else [w for r,w in dual.slack_zero_windows if r==dst]
        opportunities.update(sorted(potentials, key=lambda w: abs(w-int(starts[2*jobs[0]]//WINDOW)))[:2])
        best = None
        best_key = None
        for win in sorted(opportunities):
            if win*WINDOW >= self.horizon:
                continue
            calendar = ResourceCalendar(p)
            placed: dict[int,list[tuple[int,float,float]]] = defaultdict(list)
            eligible_paths = {j:self.domain.groups[j][dst] for j in jobs}
            supported = {m for j in jobs for pair in eligible_paths[j] for m in pair}
            for m in sorted(supported):
                for o,a,_ in background[m]:
                    calendar.commit(m,o,a)
            members = []
            flow = 0.
            for j in jobs:
                a = 2*j
                job=p.jobs[j]
                onset=max(job.release, win*WINDOW)
                if starts[a]//WINDOW == win:
                    onset=max(onset,starts[a])
                options=[]
                for mp, md in eligible_paths[j]:
                    ps=calendar.earliest(mp,a,onset)
                    ready=ps+self.duration[a]+(job.kv_delay if mp!=md else 0.)
                    ds=calendar.earliest(md,a+1,ready)
                    end=ds+self.duration[a+1]
                    if end<=self.horizon:
                        same_atom = bool(members and mp == members[0][1][0] and md == members[0][1][1])
                        options.append((end, not same_atom, mp!=md, ps,ds,mp,md))
                if not options:
                    break
                end,_,_,ps,ds,mp,md=min(options)
                calendar.commit(mp,a,ps)
                calendar.commit(md,a+1,ds)
                placed[mp].append((a,ps,ps+self.duration[a]))
                placed[md].append((a+1,ds,end))
                members.append((j,(mp,md),ps,ds))
                flow += ds-starts[a+1]
            if len(members) != len(jobs):
                continue
            added_cash, added = self._deltas(dst,placed,frozenset(),background)
            saving=-saved-added_cash
            new_peak = _peak(windows, dict(added))
            entry = (new_peak-max(windows,default=0.0))*p.regions[dst].demand_rate
            temporal = max(0., flow)/1800
            local = 0 if pressure is None else dict(removed).get(pressure,0.0)
            key=((saving+.12*max(0.,-local)-.15*entry)/(1.+temporal), -flow, -win)
            if best_key is None or key>best_key:
                best_key=key
                best=_Unit(jobs,saving,tuple(members),added,removed,flow,win)
        return best

    def propose(
        self, parent: Candidate, mode: str, dual: DualMap | None = None,
        allowed: Callable[[], bool] = lambda: True,
    ) -> tuple[Block,...]:
        """Assemble threshold prefixes from the live parent without any job labels."""
        if mode not in ("coalition_nodual","pdcs_full","random_block"):
            raise ValueError(f"Unknown coalition mode {mode}")
        routes = self._routes(parent, dual if mode=="pdcs_full" else None)
        if not routes:
            return ()
        if mode == "random_block":
            viable = [r for r in routes if len(r[3]) >= 2]
            if not viable:
                return ()
            src,dst,_,jobs=self.rng.choice(viable)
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

        p=self.p
        ms=parent.genotype.ms
        starts=parent.schedule.starts
        bg: dict[int,list[tuple[int,float,float]]] = defaultdict(list)
        for o,m in enumerate(ms):
            bg[m].append((o,starts[o],starts[o]+self.duration[o]))
        # One directed transfer per pulse. Alternate basins appear as the parent changes.
        src,dst,pressure,jobs=next((r for r in routes if len(r[3])>=2),routes[0])
        if len(jobs)<2:
            return ()
        jobs=sorted(jobs,key=lambda j:(
            -(sum(p.load_kw(o,ms[o])*self.duration[o] for o in (2*j,2*j+1))
              if p.power_model.beta<.25 else sum(self.duration[o] for o in (2*j,2*j+1))),
            starts[2*j], j,
        ))[:64]
        collection_limit = perf_counter() + .07
        atoms = self._atoms(jobs,starts,ms)
        units=[]
        for jobs_ in atoms:
            if not allowed() or perf_counter() >= collection_limit:
                break
            unit=self._unit(parent,src,dst,jobs_,bg,pressure,dual)
            if unit is not None:
                units.append(unit)
        return self._assemble(parent,mode,src,dst,units,bg,allowed)

    def _assemble(
        self, parent: Candidate, mode: str, src: int, dst: int, units: list[_Unit],
        background: Mapping[int, Sequence[tuple[int,float,float]]],
        allowed: Callable[[], bool],
    ) -> tuple[Block,...]:
        p=self.p
        out=[]
        moves: dict[int,Pair]={}
        anchors=list(parent.schedule.starts)
        used: Counter[int]=Counter()
        sizes=[]
        to_add: dict[int,list[tuple[int,float,float]]] = defaultdict(list)
        to_remove: dict[int,list[tuple[int,float,float]]] = defaultdict(list)
        removed_ops: set[int] = set()
        target=parent.evaluation.windows[dst]
        source=parent.evaluation.windows[src]
        sr,dr=p.regions[src].demand_rate,p.regions[dst].demand_rate
        totals=0.
        flow=0.
        crossed=False
        deficit=0
        goals = iter(_sizes(len(self.p.jobs)))
        goal = next(goals, None)
        while units and goal is not None and allowed():
            def score(v: _Unit) -> tuple[float,float,int,int]:
                return (
                    v.saving/(1+max(0.,v.flow)/900)-.15*used[v.window],
                    v.saving, -v.window, -v.jobs[0],
                )
            viable = [unit for unit in units if len(unit.jobs) <= goal-len(moves)]
            if not viable:
                goal = next(goals, None)
                continue
            u=max(viable,key=score)
            units.remove(u)
            for j,pair,ps,ds in u.members:
                moves[j]=pair
                anchors[2*j:2*j+2]=(ps,ds)
            sizes.append(len(u.jobs))
            used[u.window]+=1
            for j, (mp, md), ps, ds in u.members:
                for o, m, a in ((2*j, mp, ps), (2*j+1, md, ds)):
                    to_add[m].append((o, a, a+self.duration[o]))
                    to_remove[parent.genotype.ms[o]]
                    removed_ops.add(o)
            removed_cash, removed = self._deltas(src,to_remove,frozenset(removed_ops),background)
            added_cash, added = self._deltas(dst,to_add,frozenset(),background)
            totals = -removed_cash-added_cash
            flow+=u.flow
            entry=max(0.,_peak(target,dict(added))-max(target,default=0.))*dr
            relieved=max(0.,max(source,default=0.)-_peak(source,dict(removed)))*sr
            hit=totals+relieved>entry+1e-9
            if not hit:
                deficit+=1
            crossed=crossed or hit
            if len(moves) != goal:
                continue
            goal = next(goals, None)
            m=apply_moves(p,parent.genotype.ms,mode,moves)
            assert m is not None
            out.append(Block(m,tuple(anchors),src,dst,tuple(sorted(used)),tuple(sizes),
                             totals,entry,relieved,flow,crossed,deficit))
        return tuple(out)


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

