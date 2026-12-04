"""Optional assignment-only late macros with exact parent timing as read-only input."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from geo_llm_scheduler.neural_timing.curve_union import Point, SkeletonCurve, local_front
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal, regional_signals
from geo_llm_scheduler.neural_timing.spatial_moves import Pair, SpatialDomain, apply_moves

LATE_KINDS = ("elite_gap_recombine", "surgical_lns", "directed_cross_swap", "multi_sink_evacuate")
LAMBDAS = (0.0, 0.3, 0.7, 1.0)


@dataclass(frozen=True)
class ParentCertificate:
    """One live parent's independently scored timing and regional window means."""

    starts: tuple[float, ...]
    windows: tuple[tuple[float, ...], ...]
    objectives: Point


def peak_job_weights(
    domain: SpatialDomain, ms: MS, cert: ParentCertificate, region: int, window: int
) -> dict[int, float]:
    """Compute each job's marginal window energy reduction on fixed machine calendars."""
    prob = domain.problem
    start, end = 900.0 * window, 900.0 * (window + 1)
    legacy = prob.power_model.legacy
    events: dict[int, list[tuple[float, int, int]]] = defaultdict(list)
    weights: dict[int, float] = defaultdict(float)
    for op, machine in enumerate(ms):
        if domain.regions[machine] != region:
            continue
        a = max(start, cert.starts[op])
        b = min(end, cert.starts[op] + prob.profile(op).duration)
        if b > a:
            events[machine].extend(((a, op // 2, 1), (b, op // 2, -1)))
            weights[op // 2] += (b - a) * (0.0 if legacy else prob.load_kw(op, machine))
    for machine, times in events.items():
        server = prob.instances[machine]
        floor = server.active_kw - server.idle_kw if legacy else prob.floor_kw(machine)
        active: dict[int, int] = {}
        previous = start
        for time, job, delta in sorted(times):
            if len(active) == 1:
                weights[next(iter(active))] += (time - previous) * floor
            count = active.get(job, 0) + delta
            if count:
                active[job] = count
            else:
                active.pop(job, None)
            previous = time
    return dict(weights)


class LateOperators:
    """A fixed subset of late macros with one explicit independent random stream."""

    def __init__(
        self, kinds: Sequence[str], certificates: Mapping[MS, ParentCertificate], rng: random.Random
    ) -> None:
        if not kinds or len(set(kinds)) != len(kinds) or not set(kinds) <= set(LATE_KINDS):
            raise ValueError("Select a nonempty unique subset of the late operators")
        self.kinds = tuple(kinds)
        self.certificates = certificates
        self.rng = rng
        self.counts: Counter[str] = Counter()
        self._domain: SpatialDomain | None = None
        self._front_members: Sequence[SkeletonCurve] | None = None
        self._front_owners: tuple[MS, ...] = ()
        self.last_recombine_branch = ""

    def _prepare(self, domain: SpatialDomain) -> None:
        if domain is self._domain:
            return
        self._domain = domain
        prob = domain.problem
        self.duration = tuple(prob.profile(o).duration for o in range(prob.operation_count))
        self.compute = tuple(prob.profile(o).compute * d for o, d in enumerate(self.duration))
        self.memory = tuple(prob.profile(o).vram * d for o, d in enumerate(self.duration))
        self.inverse_vram = tuple(1.0 / m.vram if m.vram > 0.0 else 0.0 for m in prob.instances)
        demand = {x.region: x.active_demand_cny for x in regional_signals(domain)}
        self.demand_scale = max(0.0, *demand.values())
        self.demand = tuple(demand.get(r, 0.0) for r in domain.regions)
        scale = max(1e-9, *domain.region_tariff_proxy.values())
        self.price = tuple(domain.region_tariff_proxy[r] / scale for r in domain.regions)
        self.active_kw = tuple(m.active_kw - m.idle_kw for m in prob.instances)
        self.kv = tuple(j.kv_delay for j in prob.jobs)

    def _partners(
        self, members: Sequence[SkeletonCurve], parent: SkeletonCurve, peers: tuple[int, ...]
    ) -> list[MS]:
        a = parent.ms
        if len(peers) == 2:
            left, right = (members[i].ms for i in peers)
            for first, other in ((left, right), (right, left)):
                if a == first and self._different_enough(a, other):
                    return [other]
        if not isinstance(members, tuple) or members is not self._front_members:
            front = set(local_front([p for curve in members for p in curve.points]))
            self._front_owners = tuple(c.ms for c in members if any(p in front for p in c.points))
            self._front_members = members if isinstance(members, tuple) else None
        return [ms for ms in self._front_owners if self._different_enough(a, ms)]

    @staticmethod
    def _different_enough(a: MS, b: MS) -> bool:
        found = 0
        for i in range(0, len(a), 2):
            if a[i] != b[i] or a[i + 1] != b[i + 1]:
                found += 1
                if found == 2:
                    return True
        return False

    @staticmethod
    def _region_jobs(domain: SpatialDomain, ms: MS) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for j, machine in enumerate(ms[::2]):
            groups[domain.regions[machine]].append(j)
        return dict(groups)

    @staticmethod
    def _exchange(
        domain: SpatialDomain, regions: Mapping[int, Sequence[int]]
    ) -> list[tuple[int, int, list[int], list[int]]]:
        pairs = []
        for a, ja in sorted(regions.items()):
            for b, jb in sorted(regions.items()):
                if a >= b:
                    continue
                first = [j for j in ja if b in domain.groups[j]]
                second = [j for j in jb if a in domain.groups[j]]
                if first and second:
                    pairs.append((a, b, first, second))
        return pairs

    def legal(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        parent: SkeletonCurve,
        peers: tuple[int, ...],
    ) -> tuple[str, ...]:
        """Return macros with constructive support for the selected parent."""
        out = []
        for kind in self.kinds:
            if kind == "elite_gap_recombine":
                possible = bool(self._partners(members, parent, peers))
            elif kind == "surgical_lns":
                possible = bool(domain.active)
            elif kind == "directed_cross_swap":
                possible = bool(self._exchange(domain, self._region_jobs(domain, parent.ms)))
            else:
                possible = any(
                    len(domain.groups[j]) > 1
                    and domain.regions[parent.ms[2 * j]] in domain.groups[j]
                    for j in domain.active
                )
            if possible:
                out.append(kind)
        return tuple(out)

    def _loads(self, ms: MS, removed: Sequence[int] = ()) -> tuple[list[float], list[float]]:
        omit = set(removed)
        c = [0.0] * len(self.inverse_vram)
        v = c.copy()
        for o, m in enumerate(ms):
            if o // 2 not in omit:
                c[m] += self.compute[o]
                v[m] += self.memory[o] * self.inverse_vram[m]
        return c, v

    def _repair(
        self,
        domain: SpatialDomain,
        ms: MS,
        jobs: Sequence[int],
        weight: float,
        routes: Mapping[int, Sequence[Pair]],
        c: list[float],
        v: list[float],
    ) -> dict[int, Pair]:
        if not jobs:
            return {}
        cs = max(1e-9, max(c), max(domain.work[j] for j in jobs))
        vs = max(
            1e-9,
            max(v),
            max(
                self.memory[2 * j] * self.inverse_vram[p]
                + self.memory[2 * j + 1] * self.inverse_vram[d]
                for j in jobs
                for p, d in routes[j]
            ),
        )
        moves = {}
        for j in sorted(
            jobs,
            key=lambda j: (-(self.duration[2 * j] + self.duration[2 * j + 1]), self.rng.random()),
        ):
            a, b = self.compute[2 * j : 2 * j + 2]
            va, vb = self.memory[2 * j : 2 * j + 2]

            def score(route: Pair) -> float:
                p, d = route
                cp, cd = c[p] + a, c[d] + b
                vp, vd = v[p] + va * self.inverse_vram[p], v[d] + vb * self.inverse_vram[d]
                if p == d:
                    cp = cd = cp + b
                    vp = vd = vp + vb * self.inverse_vram[d]
                load = max(cp / cs, cd / cs, vp / vs, vd / vs)
                demand = (
                    (self.demand[p] / self.demand_scale) * ((cp + cd) / (2 * cs))
                    if self.demand_scale > 0.0
                    else 0.0
                )
                cost = self.price[p] + 0.35 * demand + 0.15 * (p != d and self.kv[j] > 0.0)
                return (1.0 - weight) * load + weight * cost + 0.001 * self.rng.random()

            p, d = min(routes[j], key=score)
            moves[j] = (p, d)
            c[p] += a
            c[d] += b
            v[p] += va * self.inverse_vram[p]
            v[d] += vb * self.inverse_vram[d]
        return moves

    def _recombine(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        parent: SkeletonCurve,
        peers: tuple[int, ...],
        partners: Sequence[MS] | None = None,
    ) -> tuple[dict[int, Pair], MS | None]:
        self.last_recombine_branch = ""
        if partners is None:
            partners = self._partners(members, parent, peers)
        if not partners:
            self.counts["recombine_no_partner"] += 1
            return {}, None
        a = parent.ms
        b = self.rng.choice(partners)
        diff = [j for j in domain.active if a[2 * j] != b[2 * j] or a[2 * j + 1] != b[2 * j + 1]]
        if self.rng.randrange(2) == 0:
            self.last_recombine_branch = "fraction"
            fraction = self.rng.choice((0.25, 0.5, 0.75))
            if self.rng.randrange(2) == 0:
                score = {j: domain.work[j] for j in diff}
            else:
                score = {j: self.price[a[2 * j]] - self.price[b[2 * j]] for j in diff}
            diff.sort(key=lambda j: (-score[j], self.rng.random()))
            n = min(len(diff) - 1, max(1, round(fraction * len(diff))))
            return {j: (b[2 * j], b[2 * j + 1]) for j in diff[:n]}, b
        self.last_recombine_branch = "region"
        region = self.rng.choice(sorted({domain.regions[b[2 * j]] for j in diff}))
        draft = list(a)
        for j in diff:
            if domain.regions[b[2 * j]] == region:
                draft[2 * j : 2 * j + 2] = b[2 * j : 2 * j + 2]
        ops_by_machine: list[list[int]] = [[] for _ in self.inverse_vram]
        c = [0.0] * len(ops_by_machine)
        v = c.copy()
        for o, m in enumerate(draft):
            ops_by_machine[m].append(o)
            c[m] += self.compute[o]
            v[m] += self.memory[o] * self.inverse_vram[m]
        stressed = set(sorted(range(len(c)), key=lambda m: (-max(c[m], v[m]), m))[:2])
        selected = sorted(
            (j for j in domain.active if draft[2 * j] in stressed or draft[2 * j + 1] in stressed),
            key=lambda j: (-domain.work[j], j),
        )[:2]
        omit = set(selected)
        affected = {draft[2 * j + phase] for j in selected for phase in (0, 1)}
        # Re-sum affected machines in their original order to preserve floating ties.
        for m in affected:
            c[m] = v[m] = 0.0
            for o in ops_by_machine[m]:
                if o // 2 not in omit:
                    c[m] += self.compute[o]
                    v[m] += self.memory[o] * self.inverse_vram[m]
        repairs = self._repair(
            domain,
            tuple(draft),
            selected,
            0.0,
            {j: domain.groups[j][domain.regions[draft[2 * j]]] for j in selected},
            c,
            v,
        )
        for j, route in repairs.items():
            draft[2 * j : 2 * j + 2] = route
        return {
            j: (draft[2 * j], draft[2 * j + 1])
            for j in domain.active
            if draft[2 * j] != a[2 * j] or draft[2 * j + 1] != a[2 * j + 1]
        }, b

    def _peak(self, domain: SpatialDomain, cert: ParentCertificate) -> tuple[int, int] | None:
        regions = domain.problem.regions
        region = max(
            range(len(regions)),
            key=lambda r: (regions[r].demand_rate * max(cert.windows[r], default=0.0), -r),
        )
        bins = cert.windows[region]
        if not bins or regions[region].demand_rate * max(bins) <= 0.0:
            return None
        return region, max(range(len(bins)), key=bins.__getitem__)

    def _weighted(self, jobs: Sequence[int], weights: Mapping[int, float], k: int) -> list[int]:
        return sorted(
            jobs,
            key=lambda j: (
                -math.log(max(self.rng.random(), 1e-300)) / max(1e-12, weights.get(j, 0.0))
            ),
        )[:k]

    def _surgical(
        self, domain: SpatialDomain, ms: MS, cert: ParentCertificate | None
    ) -> dict[int, Pair]:
        mode = self.rng.randrange(3)
        weight = self.rng.choice(LAMBDAS)
        n = len(domain.routes)
        k = min(
            len(domain.active),
            max(1, min(24, max(1, n // 4))),
            max(3, round(self.rng.uniform(0.05, 0.15) * n)),
        )
        c, v = self._loads(ms)
        costs = {
            j: sum(
                self.price[ms[o]] * self.active_kw[ms[o]] * self.duration[o] / 3600.0
                for o in (2 * j, 2 * j + 1)
            )
            + (self.kv[j] / 900.0 if ms[2 * j] != ms[2 * j + 1] else 0.0)
            for j in domain.active
        }
        if mode == 0:
            machines = set(sorted(range(len(c)), key=lambda i: (-max(c[i], v[i]), i))[:2])
            if cert is None:
                self.counts["fallback_no_cert"] += 1
            scale = (
                max(1.0, max((t + d for t, d in zip(cert.starts, self.duration)), default=0.0))
                if cert
                else 1.0
            )
            weights = {
                j: 1.0
                + int(ms[2 * j] in machines or ms[2 * j + 1] in machines)
                + ((cert.starts[2 * j + 1] + self.duration[2 * j + 1]) / scale if cert else 0.0)
                for j in domain.active
            }
        elif mode == 1:
            weights = costs
            if cert is None:
                self.counts["fallback_no_cert"] += 1
            elif (peak := self._peak(domain, cert)) is None:
                self.counts["peak_no_demand"] += 1
            else:
                raw = peak_job_weights(domain, ms, cert, *peak)
                positive = [j for j in domain.active if raw.get(j, 0.0) > 0.0]
                if positive:
                    # Fill the remainder by the frozen cost proxy if fewer than k jobs contribute.
                    selected = self._weighted(positive, raw, min(k, len(positive)))
                    residual = [j for j in domain.active if j not in selected]
                    selected.extend(self._weighted(residual, costs, k - len(selected)))
                    return self._repair(
                        domain,
                        ms,
                        selected,
                        weight,
                        {j: domain.routes[j] for j in selected},
                        *self._loads(ms, selected),
                    )
                self.counts["peak_window_zero_weight_fallback"] += 1
        else:
            weights = costs
        jobs = self._weighted(domain.active, weights, k)
        return self._repair(
            domain, ms, jobs, weight, {j: domain.routes[j] for j in jobs}, *self._loads(ms, jobs)
        )

    def _swap(
        self, domain: SpatialDomain, ms: MS, cert: ParentCertificate | None
    ) -> dict[int, Pair]:
        pairs = self._exchange(domain, self._region_jobs(domain, ms))
        if not pairs:
            self.counts["swap_no_pair"] += 1
            return {}
        use_peak = bool(self.rng.randrange(2))
        if use_peak and cert is None:
            self.counts["fallback_no_cert"] += 1
        peak = self._peak(domain, cert) if use_peak and cert else None
        if peak is not None:
            pairs = [p for p in pairs if peak[0] in p[:2]] or pairs
        prices = domain.region_tariff_proxy
        a, b, first, second = max(
            pairs, key=lambda p: (abs(prices[p[0]] - prices[p[1]]), self.rng.random())
        )
        if (peak is not None and b == peak[0]) or (peak is None and prices[a] < prices[b]):
            a, b, first, second = b, a, second, first
        if peak is not None and cert is not None and a == peak[0]:
            lo, hi = peak[1] * 900.0, (peak[1] + 1) * 900.0

            def overlap(j: int) -> float:
                return sum(
                    max(0.0, min(hi, cert.starts[o] + self.duration[o]) - max(lo, cert.starts[o]))
                    for o in (2 * j, 2 * j + 1)
                )

            inside = [j for j in first if overlap(j) > 0.0]
            outside = [j for j in second if overlap(j) == 0.0]
            if inside and outside:
                first, second = inside, outside
        first.sort(key=lambda j: (-domain.work[j], self.rng.random()))
        second.sort(key=lambda j: (domain.work[j], self.rng.random()))
        k = min(self.rng.randint(1, 4), len(first), len(second))
        jobs = first[:k] + second[:k]
        routes = {j: domain.groups[j][b] for j in first[:k]} | {
            j: domain.groups[j][a] for j in second[:k]
        }
        return self._repair(domain, ms, jobs, 0.0, routes, *self._loads(ms, jobs))

    def _evacuate(self, domain: SpatialDomain, ms: MS) -> dict[int, Pair]:
        choices = {}
        for region, jobs in self._region_jobs(domain, ms).items():
            movers = {
                j: tuple(
                    pair for r, routes in domain.groups[j].items() if r != region for pair in routes
                )
                for j in jobs
            }
            allowed = {j: routes for j, routes in movers.items() if routes}
            if allowed:
                choices[region] = (jobs, allowed)
        if not choices:
            self.counts["evacuate_no_receiver"] += 1
            return {}
        region = max(
            choices,
            key=lambda r: (
                domain.region_tariff_proxy[r] * sum(domain.work[j] for j in choices[r][0])
                + domain.problem.regions[r].demand_rate,
                self.rng.random(),
            ),
        )
        assigned, allowed = choices[region]
        full = len(assigned) == len(allowed) and self.rng.randrange(2) == 0
        k = len(assigned) if full else max(1, round(len(assigned) * self.rng.uniform(0.25, 0.6)))
        jobs = sorted(allowed, key=lambda j: (-domain.work[j], self.rng.random()))[:k]
        self.counts["full_evacuate" if len(jobs) == len(assigned) else "partial_offload"] += 1
        return self._repair(
            domain, ms, jobs, self.rng.choice(LAMBDAS), allowed, *self._loads(ms, jobs)
        )

    def propose(
        self,
        kind: str,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        parent: SkeletonCurve,
        peers: tuple[int, ...],
        *,
        partners: Sequence[MS] | None = None,
    ) -> SpatialProposal:
        """Materialize one macro, optionally reusing this draw's legal recombination partners."""
        self._prepare(domain)
        a = parent.ms
        cert = self.certificates.get(a)
        secondary = None
        self.counts[f"{kind}/attempts"] += 1
        if kind == "elite_gap_recombine":
            moves, secondary = self._recombine(domain, members, parent, peers, partners)
        elif kind == "surgical_lns":
            moves = self._surgical(domain, a, cert)
        elif kind == "directed_cross_swap":
            moves = self._swap(domain, a, cert)
        elif kind == "multi_sink_evacuate":
            moves = self._evacuate(domain, a)
        else:
            raise ValueError(f"Unrecognized late operator {kind!r}")
        effective = {j: (p, d) for j, (p, d) in moves.items() if (p, d) != a[2 * j : 2 * j + 2]}
        mutation = apply_moves(domain.problem, a, kind, effective)
        if mutation is not None and mutation.ms == secondary:
            mutation = None
        if moves and mutation is None:
            self.counts["noop_same_ms" if not effective else "recombine_equals_secondary"] += 1
        receivers = (
            tuple(
                sorted(
                    {
                        domain.regions[p]
                        for j, (p, _) in effective.items()
                        if domain.regions[p] != domain.regions[a[2 * j]]
                    }
                )
            )
            if mutation
            else ()
        )
        return SpatialProposal(
            parent,
            "macro",
            mutation,
            () if mutation else (kind,),
            receiver=receivers[0] if len(receivers) == 1 else None,
            receivers=receivers,
            secondary_parent=secondary,
        )
