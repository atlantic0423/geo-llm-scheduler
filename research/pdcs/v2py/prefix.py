"""Two EST witnesses using the same Python calendar and exact evaluator as GS4."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import ceil, floor, isfinite
from random import Random
from time import perf_counter
from typing import Literal, Sequence

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.initial_bill_mixture import guided_genotype
from geo_llm_scheduler.io.validation import validate_genotype, validate_problem
from geo_llm_scheduler.scheduling.resources import ResourceCalendar
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, less

Mode = Literal["two_est", "zero_target_only"]


@dataclass(frozen=True)
class Est:
    """Complete starts and the native policy's canonical commit order."""

    starts: tuple[float, ...]
    order: tuple[int, ...]
    flow: float
    policy: str


@dataclass(frozen=True)
class CachedWitness:
    """Private, winning witness for the prefix's fastest-only interface."""

    problem: ProblemInstance
    genotype: Genotype
    fastest: dict | None
    candidate: Candidate | None

    @property
    def payload(self) -> dict:
        return {"frontier": () if self.fastest is None else (self.fastest,), "os_ssgs": ()}


@dataclass(frozen=True)
class DualWitness(CachedWitness):
    """Winning witness plus the pre-certified, explicitly ordered alternate row."""

    alternate_row: dict
    alternate: Candidate

    @property
    def payload(self) -> dict:
        return {"frontier": (self.fastest,), "os_ssgs": (self.alternate_row,)}


class PythonBatchEngine:
    """Pure Python implementation of the consumed fastest-only EST interface."""

    def __init__(self, problem: ProblemInstance, *, witness_mode: Mode = "two_est") -> None:
        validate_problem(problem)
        if witness_mode not in ("two_est", "zero_target_only"):
            raise ValueError("Unknown witness_mode")
        self.problem = problem
        self.mode = witness_mode
        self.releases = tuple(job.release for job in problem.jobs)
        self.kv = tuple(job.kv_delay for job in problem.jobs)
        self.duration = tuple(problem.profile(i).duration for i in range(problem.operation_count))
        self.horizon = min(reg.tariffs[-1].end for reg in problem.regions)
        self.canonical = tuple(i // 2 for i in range(problem.operation_count))
        self.release_order = tuple(
            o
            for j in sorted(range(len(self.kv)), key=lambda j: (self.releases[j], j))
            for o in (2 * j, 2 * j + 1)
        )
        self.machines = tuple(
            tuple(i for i, m in enumerate(problem.instances) if m.region == r)
            for r in range(len(problem.regions))
        )
        self.counters: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()
        self.second_front: Sequence[tuple[float, float]] | None = None

    def _decode(
        self,
        ms: tuple[int, ...],
        policy: str,
        offsets: tuple[float, ...] | None = None,
        anchors: tuple[float, ...] | None = None,
    ) -> Est | None:
        """Reserve on continuous events, preserving each native tie break."""
        t = perf_counter()
        self.counters["decode_calls"] += 1
        self.counters["decode_" + policy] += 1
        try:
            by_job = self.releases
            duration = self.duration
            kv = self.kv
            horizon = self.horizon
            size = len(ms)
            starts = [0.0] * size
            order: list[int] = []
            if policy == "serial":
                # Global non-overlap implies per-machine resource admissibility.
                end = 0.0
                for o in self.release_order:
                    j = o // 2
                    ready = (
                        (starts[o - 1] + duration[o - 1]) + (kv[j] if ms[o] != ms[o - 1] else 0.0)
                        if o % 2
                        else by_job[j]
                    )
                    start = max(ready, end)
                    end = start + duration[o]
                    if end > horizon:
                        return None
                    starts[o] = start
                order = list(self.release_order)
            else:
                by_target = policy == "zero_target"
                if by_target:
                    if offsets is None:
                        queue = [
                            (release, duration[2 * j], 2 * j) for j, release in enumerate(by_job)
                        ]
                    else:
                        queue = [
                            (self._target(2 * j, release, offsets, anchors), duration[2 * j], 2 * j)
                            for j, release in enumerate(by_job)
                        ]
                else:
                    queue = [
                        (
                            (duration[2 * j] + duration[2 * j + 1])
                            + (kv[j] if ms[2 * j] != ms[2 * j + 1] else 0.0),
                            0.0,
                            2 * j,
                        )
                        for j in range(len(by_job))
                    ]
                heapify(queue)
                calendar = ResourceCalendar(self.problem)
                while queue:
                    priority, _, o = heappop(queue)
                    j = o // 2
                    m = ms[o]
                    d = duration[o]
                    target = (
                        priority
                        if by_target
                        else (
                            (starts[o - 1] + duration[o - 1]) + (kv[j] if m != ms[o - 1] else 0.0)
                            if o % 2
                            else by_job[j]
                        )
                    )
                    if not isfinite(target) or target + d > horizon:
                        return None
                    start = calendar.earliest(m, o, target)
                    end = start + d
                    if end > horizon:
                        return None
                    calendar.commit(m, o, start)
                    starts[o] = start
                    order.append(o)
                    if not o % 2:
                        if by_target:
                            ready = end + (kv[j] if m != ms[o + 1] else 0.0)
                            target = (
                                ready
                                if offsets is None
                                else self._target(o + 1, ready, offsets, anchors)
                            )
                            heappush(queue, (target, duration[o + 1], o + 1))
                        else:
                            heappush(queue, (duration[o + 1], 0.0, o + 1))
            flow = sum(
                (starts[2 * j + 1] + duration[2 * j + 1]) - release
                for j, release in enumerate(by_job)
            )
            return Est(tuple(starts), tuple(order), flow, policy)
        finally:
            self.seconds["decode"] += perf_counter() - t

    def aligned_candidate(
        self, ms: tuple[int, ...], anchors: tuple[float, ...]
    ) -> Candidate | None:
        """Decode absolute timing targets and validate the complete resulting witness."""
        timing = self._decode(ms, "zero_target", (0.0,) * len(ms), anchors)
        if timing is None:
            return None
        genotype = Genotype(ms, tuple(o // 2 for o in timing.order))
        schedule = Schedule(timing.starts)
        score = evaluate(self.problem, genotype, schedule)
        if not score.feasible:
            raise AssertionError("Aligned serial decoder produced an infeasible schedule")
        return Candidate(genotype, schedule, score, "pdcs:alignment")

    @staticmethod
    def _target(
        o: int, ready: float, offsets: tuple[float, ...], anchors: tuple[float, ...] | None
    ) -> float:
        return ready + (
            offsets[o] if anchors is None else max(0.0, anchors[o] - ready) + offsets[o]
        )

    def _tie_key(self, ms: tuple[int, ...], timing: Est) -> float:
        """Mirror native.cpp charge() order solely for exact-Flow tie selection."""
        t = perf_counter()
        self.counters["tie_bill_checks"] += 1
        p = self.problem
        starts = timing.starts
        ends = tuple(a + b for a, b in zip(starts, self.duration))
        horizon = max(ends[1::2], default=0.0)
        windows = int(ceil(horizon / 900.0))
        tou = 0.0
        demand = []
        occupied = [[] for _ in p.regions]
        legacy = p.power_model.legacy
        powers = () if legacy else tuple(p.load_kw(o, m) for o, m in enumerate(ms))
        floors = (
            () if legacy else tuple(m.idle_kw + p.floor_kw(i) for i, m in enumerate(p.instances))
        )
        for o, m in enumerate(ms):
            if ends[o] > starts[o]:
                item = m + 1 if legacy else o + 1
                occupied[p.instances[m].region].extend(((starts[o], item), (ends[o], -item)))
        for r, rg in enumerate(p.regions):
            counted = [0] * len(p.instances)
            active = [] if legacy else [set() for _ in p.instances]
            sums = [0.0] * windows
            events = sorted([(0.0, 0), (horizon, 0), *occupied[r]])
            index = 0
            tariff = 0
            while index < len(events):
                left = events[index][0]
                while index < len(events) and events[index][0] == left:
                    code = events[index][1]
                    if code and legacy:
                        counted[abs(code) - 1] += 1 if code > 0 else -1
                    elif code:
                        o = abs(code) - 1
                        if code > 0:
                            active[ms[o]].add(o)
                        else:
                            active[ms[o]].remove(o)
                    index += 1
                if index >= len(events):
                    break
                right = events[index][0]
                if legacy:
                    power = sum(
                        p.instances[m].active_kw if counted[m] else p.instances[m].idle_kw
                        for m in self.machines[r]
                    )
                else:
                    power = sum(
                        floors[m] + sum(powers[o] for o in sorted(active[m]))
                        if active[m]
                        else p.instances[m].idle_kw
                        for m in self.machines[r]
                    )
                while tariff < len(rg.tariffs) and rg.tariffs[tariff].end <= left:
                    tariff += 1
                for k in range(tariff, len(rg.tariffs)):
                    w = rg.tariffs[k]
                    if w.start >= right:
                        break
                    overlap = max(0.0, min(right, w.end) - max(left, w.start))
                    tou += power * overlap * w.price / 3600.0
                for w in range(floor(left / 900.0), min(windows, ceil(right / 900.0))):
                    overlap = max(0.0, min(right, 900.0 * (w + 1)) - max(left, 900.0 * w))
                    sums[w] += power * overlap / 900.0
            demand.append(rg.demand_rate * max(sums, default=0.0))
        self.seconds["tie_bill"] += perf_counter() - t
        return tou + sum(demand)

    def build_witnesses(
        self,
        ms: Sequence[int],
        *,
        features: bool = False,
        extra_os: bool = False,
        paired_os: bool = False,
        single_os: bool = False,
        work_metrics: bool = False,
    ) -> CachedWitness:
        """Validate MS and generate only the winner consumed by the EST prefix."""
        if features or extra_os or paired_os or single_os or work_metrics:
            raise NotImplementedError("Only the frozen fastest-only EST prefix is implemented")
        t = perf_counter()
        g = Genotype(tuple(ms), self.canonical)
        validate_genotype(self.problem, g)
        self.seconds["validation"] += perf_counter() - t
        self.counters["skeleton_calls"] += 1
        candidates = []
        zero = self._decode(g.ms, "zero_target")
        if zero is not None:
            candidates.append(zero)
        if self.mode == "two_est":
            short = self._decode(g.ms, "short_remaining")
            if short is not None and (zero is None or short.starts != zero.starts):
                candidates.append(short)
        if not candidates:
            rescue = self._decode(g.ms, "serial")
            if rescue is not None:
                candidates.append(rescue)
        if not candidates:
            self.counters["no_witness"] += 1
            return CachedWitness(self.problem, g, None, None)
        # Validate the accepted candidate independently. A failed native-fastest
        # candidate would be rejected at the frozen certify_row seam as well.
        tie = len(candidates) == 2 and candidates[0].flow == candidates[1].flow
        if tie:
            self.counters["distinct_flow_ties"] += 1
            timing = min(candidates, key=lambda c: self._tie_key(g.ms, c))
        else:
            timing = min(candidates, key=lambda c: c.flow)
        start = perf_counter()
        schedule = Schedule(timing.starts)
        result = evaluate(self.problem, g, schedule)
        self.seconds["exact"] += perf_counter() - start
        self.counters["primary_exact_checks"] += 1
        if not result.feasible:
            raise AssertionError(f"Reservation failed exact: {result.violations}")
        assert result.flow == timing.flow
        candidate = Candidate(g, schedule, result, "target_cpp")
        payload = dict(
            origin=timing.policy,
            starts=timing.starts,
            order=timing.order,
            flow=result.flow,
            bill=result.bill,
            tou=result.tou,
            demand=result.demand,
            windows=result.windows,
            horizon=schedule.horizon(self.problem),
        )
        if self.second_front is not None and len(candidates) == 2:
            alt = candidates[1] if timing is candidates[0] else candidates[0]
            alternate = self._second(g, candidate, alt)
            if alternate is not None:
                e = alternate.evaluation
                alternate_row = dict(
                    origin=alt.policy,
                    starts=alt.starts,
                    order=alt.order,
                    flow=e.flow,
                    bill=e.bill,
                    tou=e.tou,
                    demand=e.demand,
                )
                return DualWitness(self.problem, g, payload, candidate, alternate_row, alternate)
        return CachedWitness(self.problem, g, payload, candidate)

    def _second(self, g: Genotype, winner: Candidate, timing: Est) -> Candidate | None:
        """Screen a distinct second witness with conservative dominance and an online audit."""
        self.counters["second_witness_candidates"] += 1
        bill = self._tie_key(g.ms, timing)
        assert self.second_front is not None
        flow = timing.flow
        margin_bill = 10 * max(TOL.cost, TOL.relative * abs(bill))
        margin_flow = 10 * max(TOL.time, TOL.relative * abs(flow))
        w = winner.evaluation
        dominating = (w.flow, w.bill) if w.flow <= flow and w.bill < bill - margin_bill else None
        if dominating is None and self.second_front:
            i = bisect_right(self.second_front, (flow - margin_flow, float("inf"))) - 1
            if i >= 0 and self.second_front[i][1] < bill - margin_bill:
                dominating = self.second_front[i]
        if dominating is not None:
            self.counters["second_witness_skipped"] += 1
            if self.counters["second_witness_skipped"] % 32:
                return None
        schedule = Schedule(timing.starts)
        result = evaluate(self.problem, g, schedule)
        self.counters["second_witness_exact_calls"] += 1
        assert result.feasible and result.flow == flow
        error = abs(result.bill - bill)
        if error > 1e-11:
            raise AssertionError(f"Second-witness cheap bill differs by {error}")
        if dominating is not None:
            assert dominating[0] <= result.flow and less(dominating[1], result.bill, TOL.cost)
            self.counters["second_witness_audit_ok"] += 1
            return None
        serial = Genotype(g.ms, tuple(i // 2 for i in timing.order))
        return Candidate(serial, schedule, result, "target_cpp")

    def certify_row(
        self,
        witnesses: CachedWitness,
        batch: dict,
        row: int,
        *,
        diagnostics: bool = True,
        serial_order: bool = False,
    ) -> Candidate:
        """Reuse exact only for an unchanged, explicitly matched winning witness."""
        if witnesses.problem is not self.problem:
            raise ValueError("Witness belongs to another instance")
        if not 0 <= row < len(batch["feasible"]) or not batch["feasible"][row]:
            raise ValueError("Cannot certify unavailable row")
        if isinstance(witnesses, DualWitness) and serial_order:
            alt = witnesses.alternate
            if (
                tuple(batch["starts"][row]) != alt.schedule.starts
                or tuple(batch["commit_orders"][row]) != witnesses.alternate_row["order"]
                or batch["fell_back"][row]
            ):
                raise ValueError("Alternate witness identity mismatch")
            self.counters["reused_certifications"] += 1
            if diagnostics:
                return Candidate(
                    alt.genotype,
                    refresh_diagnostics(self.problem, alt.genotype, alt.schedule),
                    alt.evaluation,
                    alt.origin,
                )
            return alt
        c = witnesses.candidate
        f = witnesses.fastest
        if (
            c is None
            or f is None
            or tuple(batch["starts"][row]) != c.schedule.starts
            or tuple(batch["commit_orders"][row]) != f["order"]
            or batch["fell_back"][row]
        ):
            raise NotImplementedError("Only the matching winning EST witness is supported")
        if serial_order:
            g = Genotype(c.genotype.ms, tuple(i // 2 for i in f["order"]))
            c = Candidate(g, c.schedule, c.evaluation, c.origin)
        if not diagnostics:
            self.counters["reused_certifications"] += 1
            return c
        t = perf_counter()
        self.counters["requested_diagnostics"] += 1
        result = Candidate(
            c.genotype,
            refresh_diagnostics(self.problem, c.genotype, c.schedule),
            c.evaluation,
            c.origin,
        )
        self.seconds["diagnostics_requested"] += perf_counter() - t
        return result

    def guide_bill(self, rng: Random, weight: float) -> Genotype:
        """Reuse the accelerated but pure Python BILL constructor and its RNG."""
        t = perf_counter()
        self.counters["guide_calls"] += 1
        try:
            return guided_genotype(self.problem, "BILL", rng, weight, accelerated=True)[0]
        finally:
            self.seconds["guide"] += perf_counter() - t

    def expand(self, *args, **kwargs):
        """Refuse neural/expanded modes at the edge of the backend."""
        raise NotImplementedError("No expanded-target/neural engine")

    def extract_est_features(self, *args, **kwargs):
        """Refuse calls outside the fastest-only prefix."""
        raise NotImplementedError("No native feature extraction")
