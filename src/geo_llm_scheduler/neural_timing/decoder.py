"""Deterministic continuous target-time reservations for one fixed MS."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.validation import validate_genotype
from geo_llm_scheduler.scheduling.resources import ResourceCalendar, est_for
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics


@dataclass(frozen=True)
class Reservation:
    """Continuous phenotype and reservation order, or the reason it was discarded."""

    starts: tuple[float, ...]
    commit_order: tuple[int, ...]
    reason: str | None = None


def space_genotype(problem: ProblemInstance, ms: Sequence[int]) -> Genotype:
    """Validate MS and attach a canonical legacy OS for evaluation only."""
    genotype = Genotype(tuple(ms), tuple(o // 2 for o in range(problem.operation_count)))
    validate_genotype(problem, genotype)
    return genotype


def tariff_horizon(problem: ProblemInstance) -> float:
    """Return the earliest tariff coverage end across all regions."""
    return min(region.tariffs[-1].end for region in problem.regions)


def _reserve(
    problem: ProblemInstance,
    genotype: Genotype,
    offsets: tuple[float, ...],
    order: tuple[int, ...] | None = None,
    *,
    serial: bool = False,
    anchors: tuple[float, ...] | None = None,
) -> Reservation:
    starts = [-1.0] * problem.operation_count
    committed: list[int] = []
    queue: list[tuple[float, float, int, int]] = []
    calendar = ResourceCalendar(problem)
    horizon = tariff_horizon(problem)
    serial_end = 0.0

    def push(o: int, ready: float) -> None:
        delay = offsets[o] if anchors is None else max(0.0, anchors[o] - ready) + offsets[o]
        heapq.heappush(queue, (ready + delay, problem.profile(o).duration, o // 2, o % 2))

    if order is None:
        for job, item in enumerate(problem.jobs):
            push(2 * job, item.release)
    for slot in range(problem.operation_count):
        if order is None:
            target, duration, job, phase = heapq.heappop(queue)
            operation = 2 * job + phase
        else:
            operation = order[slot]
            duration = problem.profile(operation).duration
            target = est_for(problem, genotype, Schedule(tuple(starts)), operation)
        if serial:
            target = max(target, serial_end)
        if not math.isfinite(target) or target + duration > horizon:
            return Reservation((), tuple(committed), "tariff_horizon")
        machine = genotype.ms[operation]
        start = calendar.earliest(machine, operation, target)
        end = start + duration
        # exact does not accept even a sub-tolerance uncovered price tail.
        if end > horizon:
            return Reservation((), tuple(committed), "tariff_horizon")
        calendar.commit(machine, operation, start)
        starts[operation] = start
        committed.append(operation)
        serial_end = end
        if order is None and operation % 2 == 0:
            job_info = problem.jobs[operation // 2]
            kv = job_info.kv_delay if machine != genotype.ms[operation + 1] else 0.0
            push(operation + 1, end + kv)
    return Reservation(tuple(starts), tuple(committed))


def reserve(
    problem: ProblemInstance,
    ms: Sequence[int],
    offsets: Sequence[float],
    *,
    anchors: Sequence[float] | None = None,
) -> Reservation:
    """Reserve each operation at the first continuous feasible start after its target."""
    genotype = space_genotype(problem, ms)
    targets = None if anchors is None else tuple(map(float, anchors))
    if targets is not None and (
        len(targets) != problem.operation_count
        or any(not math.isfinite(t) or t < -1 for t in targets)
    ):
        raise ValueError("Invalid absolute anchors")
    return _reserve(problem, genotype, _validated_offsets(problem, offsets), anchors=targets)


def _validated_offsets(problem: ProblemInstance, offsets: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in offsets)
    if len(values) != problem.operation_count:
        raise ValueError("One offset per operation is required")
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("Offsets must be finite and nonnegative")
    return values


def offsets_for(
    problem: ProblemInstance, ms: Sequence[int], starts: Sequence[float]
) -> tuple[float, ...]:
    """Recover nonnegative waiting offsets from a continuous feasible phenotype."""
    genotype = space_genotype(problem, ms)
    schedule = Schedule(tuple(starts))
    if len(schedule.starts) != problem.operation_count or any(
        not math.isfinite(t) for t in schedule.starts
    ):
        raise ValueError("Invalid phenotype dimension or time")
    offsets = tuple(
        t - est_for(problem, genotype, schedule, o) for o, t in enumerate(schedule.starts)
    )
    return _validated_offsets(problem, offsets)


def certify(
    problem: ProblemInstance,
    genotype: Genotype,
    reservation: Reservation,
    origin: str,
    *,
    diagnostics: bool = True,
) -> Candidate:
    """Score exact starts and optionally reconstruct their resource-wait diagnostics."""
    if reservation.reason is not None:
        raise ValueError(f"Cannot certify a rejected reservation: {reservation.reason}")
    schedule = Schedule(reservation.starts)
    result = evaluate(problem, genotype, schedule)
    if not result.feasible:
        raise AssertionError(f"Reservation failed exact: {result.violations}")
    if diagnostics:
        schedule = refresh_diagnostics(problem, genotype, schedule)
    return Candidate(genotype, schedule, result, origin)
