"""Exact-certified fallback and Pareto witnesses bound to one immutable problem and MS."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.neural_timing.decoder import (
    Reservation,
    _reserve,
    _validated_offsets,
    certify,
    space_genotype,
)


@dataclass(frozen=True)
class Witness:
    """An exact candidate and its original reservation order."""

    candidate: Candidate
    commit_order: tuple[int, ...]


@dataclass(frozen=True)
class WitnessSet:
    """Certified fastest and non-dominated schedules for a single spatial assignment."""

    problem: ProblemInstance
    genotype: Genotype
    fastest: Witness | None
    frontier: tuple[Witness, ...]
    reason: str | None = None


@dataclass(frozen=True)
class DecodeResult:
    """A certified schedule, its provenance, and the attempted trajectory's rejection."""

    witness: Witness | None
    fell_back: bool
    reason: str | None


def _remaining_order(problem: ProblemInstance, genotype: Genotype) -> tuple[int, ...]:
    queue = [
        (
            j.prefill.duration
            + j.decode.duration
            + (j.kv_delay if genotype.ms[2 * i] != genotype.ms[2 * i + 1] else 0.0),
            2 * i,
        )
        for i, j in enumerate(problem.jobs)
    ]
    heapq.heapify(queue)
    order: list[int] = []
    while queue:
        _, o = heapq.heappop(queue)
        order.append(o)
        if o % 2 == 0:
            heapq.heappush(queue, (problem.profile(o + 1).duration, o + 1))
    return tuple(order)


def _certified(
    problem: ProblemInstance, genotype: Genotype, reservation: Reservation, origin: str
) -> Witness:
    return Witness(certify(problem, genotype, reservation, origin), reservation.commit_order)


def build_witnesses(problem: ProblemInstance, ms: Sequence[int]) -> WitnessSet:
    """Try deterministic zero-wait policies and a serial rescue if needed."""
    genotype = space_genotype(problem, ms)
    zero = (0.0,) * problem.operation_count
    proposals = [
        ("zero_target", _reserve(problem, genotype, zero)),
        ("short_remaining", _reserve(problem, genotype, zero, _remaining_order(problem, genotype))),
    ]
    if all(r.reason is not None for _, r in proposals):
        serial_order = tuple(
            o
            for i in sorted(range(len(problem.jobs)), key=lambda i: (problem.jobs[i].release, i))
            for o in (2 * i, 2 * i + 1)
        )
        proposals.append(("serial", _reserve(problem, genotype, zero, serial_order, serial=True)))
    witnesses: list[Witness] = []
    seen: set[tuple[float, ...]] = set()
    for origin, reservation in proposals:
        if reservation.reason is None and reservation.starts not in seen:
            witnesses.append(_certified(problem, genotype, reservation, origin))
            seen.add(reservation.starts)
    if not witnesses:
        return WitnessSet(problem, genotype, None, (), "no_feasible_witness")
    witnesses.sort(key=lambda w: w.candidate.evaluation.objectives)
    frontier: list[Witness] = []
    best_bill = float("inf")
    for witness in witnesses:
        bill = witness.candidate.evaluation.bill
        if bill < best_bill:
            best_bill = bill
            frontier.append(witness)
    return WitnessSet(problem, genotype, witnesses[0], tuple(frontier))


def decode(
    problem: ProblemInstance,
    ms: Sequence[int],
    offsets: Sequence[float],
    *,
    witnesses: WitnessSet | None = None,
) -> DecodeResult:
    """Decode and independently certify; on overflow use the same MS's certified witness."""
    values = _validated_offsets(problem, offsets)
    group = witnesses if witnesses is not None else build_witnesses(problem, ms)
    if group.problem is not problem or group.genotype.ms != tuple(ms):
        raise ValueError("Fallback witnesses must belong to this problem and MS")
    if group.fastest is None:
        return DecodeResult(None, False, group.reason)
    reservation = _reserve(problem, group.genotype, values)
    if reservation.reason is not None:
        return DecodeResult(group.fastest, True, reservation.reason)
    return DecodeResult(_certified(problem, group.genotype, reservation, "target"), False, None)
