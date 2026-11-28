"""Wait and active-base specialists for the opt-in L3 replay experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.lsv2.billing import PowerProfile, difference, merge
from geo_llm_scheduler.lsv2.destroy_repair import TargetedDestroyRepair
from geo_llm_scheduler.scheduling.resources import ResourceCalendar, ResourceView, calendar_fits
from geo_llm_scheduler.utils.numeric import TOL


@dataclass(frozen=True)
class Target:
    """A prescreened pair of jobs, one alternative path and optional anchor timing."""

    job: int
    other: int
    path: tuple[int, int]
    score: float
    prefill_start: float | None = None


@dataclass
class Diagnosis:
    """Candidate-bound physical signals and optional predecision targets."""

    waiting: float
    kv: float
    concentration: float
    idle_tail: float
    peak_gap: float
    demand: float
    high_price_load: float
    peak_upper: float
    available: float
    congested: Target | None
    packing: Target | None
    view: ResourceView
    power: PowerProfile


def _price(problem: ProblemInstance, machine: int, a: float, b: float) -> float:
    region = problem.regions[problem.instances[machine].region]
    return (
        sum(
            max(0.0, min(b, t.end) - max(a, t.start)) * t.price
            for t in region.tariffs
            if t.start < b and a < t.end
        )
        / 3600
    )


def _path(problem: ProblemInstance, c: Candidate, job: int, o: int, m: int) -> tuple[int, int]:
    p, d = c.genotype.ms[2 * job : 2 * job + 2]
    return (m, d) if o % 2 == 0 else (p, m)


def diagnose(problem: ProblemInstance, parent: Candidate) -> Diagnosis:
    """Read parent timing, its exact summary, and existing calendars only."""
    timings = parent.schedule.starts
    machines = parent.genotype.ms
    power = PowerProfile(problem, machines, timings)
    view = ResourceView(problem, parent.genotype, parent.schedule)
    cal = ResourceCalendar(problem)
    waits: list[tuple[float, int, int, float]] = []
    ends: list[float] = []
    kv = 0.0
    for i, request in enumerate(problem.jobs):
        p, d = 2 * i, 2 * i + 1
        migration = request.kv_delay if machines[p] != machines[d] else 0.0
        dep = timings[p] + request.prefill.duration + migration
        wp, wd = timings[p] - request.release, timings[d] - dep
        waits.append(
            (max(0.0, wp + wd), i, p if wp >= wd else d, request.release if wp >= wd else dep)
        )
        kv += migration
        ends.append(timings[d] + request.decode.duration)
    for m, items in enumerate(view.items):
        for o, a, _ in items:
            cal.commit(m, o, a)
    waits.sort(reverse=True)
    congested = None
    if waits and waits[0][0] > TOL.time:
        wait, job, op, earliest = waits[0]
        machine = machines[op]
        # A blocker must overlap the missed earliest placement and release before the real start.
        blockers = [
            (min(b, timings[op]) - max(a, earliest), o // 2)
            for o, a, b in view.items[machine]
            if o // 2 != job
            and earliest < b <= timings[op] + TOL.time
            and a < earliest + problem.profile(op).duration
        ]
        region = problem.instances[machine].region
        alternate = [
            (p, d)
            for p in problem.eligible(job * 2, region)
            for d in problem.eligible(job * 2 + 1, region)
            if (p, d) != machines[2 * job : 2 * job + 2]
        ]
        if blockers and alternate:

            def rank(pd: tuple[int, int]) -> tuple[int, int, tuple[int, int]]:
                p, d = pd
                # A split parent gets a colocation contrast. A colocated parent gets a split contrast.
                old_split = machines[2 * job] != machines[2 * job + 1]
                return (int((p != d) == old_split), len(view.items[p]) + len(view.items[d]), pd)

            congested = Target(job, max(blockers)[1], min(alternate, key=rank), wait)

    exposed: list[tuple[float, int, int, float]] = []
    high_load = 0.0
    high_threshold = [
        (max(t.price for t in r.tariffs) + min(t.price for t in r.tariffs)) / 2
        for r in problem.regions
    ]
    for m, items in enumerate(view.items):
        r = problem.instances[m].region
        for o, a, b in items:
            others = merge([(x, y) for idx, x, y in items if idx != o])
            amount = problem.floor_kw(m) * sum(
                _price(problem, m, x, y) for x, y, sign in difference(others, [(a, b)]) if sign > 0
            )
            if amount > TOL.cost:
                exposed.append((amount, o, m, a))
            high_load += problem.load_kw(o, m) * sum(
                max(0.0, min(b, t.end) - max(a, t.start)) * t.price / 3600
                for t in problem.regions[r].tariffs
                if t.price >= high_threshold[r] and t.start < b and a < t.end
            )
    packing = None
    tested = compatible = 0
    for amount, op, old, a in sorted(exposed, reverse=True)[:4]:
        job = op // 2
        region = problem.instances[old].region
        for m in problem.eligible(op, region):
            if m == old:
                continue
            end = a + problem.profile(op).duration
            overlap = [
                (min(end, y) - max(a, x), idx // 2)
                for idx, x, y in view.items[m]
                if idx // 2 != job and x < end and a < y
            ]
            tested += 1
            if overlap and calendar_fits(cal, m, op, a, cal.items[m]):
                compatible += 1
                packing = Target(
                    job,
                    max(overlap)[1],
                    _path(problem, parent, job, op, m),
                    amount,
                    a if op % 2 == 0 else None,
                )
                break
        if packing is not None:
            break
    ends.sort()
    last = ends[-1]
    prev = ends[-2] if len(ends) > 1 else 0.0
    tail = sum(
        server.idle_kw * _price(problem, m, prev, last)
        for m, server in enumerate(problem.instances)
    )
    peaks = [
        sorted(values, reverse=True)[:2] for values in parent.evaluation.windows if len(values) >= 2
    ]
    gap = min(((p - q) / max(p, 1e-9) for p, q in peaks), default=0.0)
    bill = max(parent.evaluation.bill, 1e-9)
    waiting = sum(w[0] for w in waits)
    flow = max(parent.evaluation.flow, 1e-9)
    demand = sum(parent.evaluation.demand)
    # Idle floor cannot be removed by moving jobs inside a fixed horizon.
    peak_upper = sum(
        r.demand_rate * max(0.0, max(values, default=0.0) - idle)
        for r, values, idle in zip(
            problem.regions,
            parent.evaluation.windows,
            [
                sum(m.idle_kw for m in problem.instances if m.region == i)
                for i in range(len(problem.regions))
            ],
            strict=True,
        )
    )
    return Diagnosis(
        waiting / flow,
        kv / flow,
        waits[0][0] / max(waiting, 1e-9),
        tail / bill,
        gap,
        demand / bill,
        high_load / bill,
        peak_upper / bill,
        compatible / max(tested, 1),
        congested,
        packing,
        view,
        power,
    )


def specialist(
    action: str,
    diagnosis: Diagnosis,
    weight: tuple[float, float],
    span: tuple[float, float],
) -> TargetedDestroyRepair | None:
    """Configure one bounded, within-Region specialist from parent-only diagnostics."""
    if action not in ("C", "D"):
        raise ValueError(f"Unknown L3 specialist: {action}")
    target = diagnosis.congested if action == "C" else diagnosis.packing
    if target is None:
        return None
    damage: Callable[[int, int, int, float, float], float] | None = None
    if action == "C":

        def displacement(job: int, mp: int, md: int, tp: float, td: float) -> float:
            # An overlap proxy penalizes occupying existing start boundaries.
            view = diagnosis.view
            moved = {target.job, target.other}
            return sum(
                max(0.0, end - start)
                for o, machine, tick in ((2 * job, mp, tp), (2 * job + 1, md, td))
                for end in [tick + view.problem.profile(o).duration]
                for competitor, start, _ in view.items[machine]
                if competitor // 2 not in moved and tick < start < end
            )

        damage = displacement
    return TargetedDestroyRepair(
        mode="FLOW" if action == "C" else "TOU",
        weight=(max(weight[0], 0.7), max(weight[1], 0.05))
        if action == "C"
        else (max(weight[0], 0.15), max(weight[1], 0.7)),
        scale=span,
        targets=(target.job, target.other),
        bounded_paths=True,
        paths_k=2,
        slots_k=2,
        preferred_paths={target.job: target.path},
        preferred_p_start={target.job: target.prefill_start}
        if target.prefill_start is not None
        else None,
        damage=damage,
        record_timetable=True,
        record_timetable_schedule=True,
    )
