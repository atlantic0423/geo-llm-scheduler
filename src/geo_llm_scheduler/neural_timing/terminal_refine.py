"""Budgeted timing-only refinement of a frozen spatial-search archive."""

from __future__ import annotations

import copy
import math
from bisect import bisect_left, insort
from collections import Counter
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.lsv2.polish import FastRightShiftPolish
from geo_llm_scheduler.lsv2.polish_selection import PhysicalKey, physical_key
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, local_front
from geo_llm_scheduler.neural_timing.terminal_a7 import append_a7_pass2
from geo_llm_scheduler.neural_timing.terminal_sources import pass1_sources, same_target
from geo_llm_scheduler.operators.active_pack import ActivePack
from geo_llm_scheduler.operators.base import Proposal
from geo_llm_scheduler.operators.peak_coalition import PeakCoalition
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, identity

_OPERATORS = (
    ("right_shift", FastRightShiftPolish().propose),
    ("active_pack", ActivePack().propose),
    ("peak_coalition", PeakCoalition().propose),
)
_CONFIG = Config()
_CANDIDATES_PER_CALL = 3


def terminal_source_order(candidates: Sequence[Candidate]) -> tuple[int, ...]:
    """Return unique physical sources, prioritizing endpoints, gap, then middle."""
    physical: dict[tuple, int] = {}
    for i, candidate in enumerate(candidates):
        ms, _, starts = identity(candidate)
        physical.setdefault((ms, starts), i)
    if not physical:
        return ()
    unique = list(physical.values())
    objective_to_index: dict[tuple[float, float], int] = {}
    for i in unique:
        objective_to_index.setdefault(candidates[i].evaluation.objectives, i)
    front = local_front(list(objective_to_index))
    indices = [objective_to_index[p] for p in front]
    frame = Frame.fit(front)
    normalized = [frame.project(p) for p in front]
    gaps = sorted(
        range(len(front) - 1),
        key=lambda i: (-math.dist(normalized[i], normalized[i + 1]), i),
    )
    priority = [indices[0], indices[-1]]
    if gaps:
        i = gaps[0]
        priority.extend((indices[i], indices[i + 1]))
    priority.append(indices[len(indices) // 2])
    for i in gaps[1:]:
        priority.extend((indices[i], indices[i + 1]))
    return tuple(dict.fromkeys((*priority, *unique)))


def _check_timing(source: Candidate, proposal: Proposal) -> Schedule:
    schedule = proposal.schedule
    starts = source.schedule.starts
    if proposal.genotype != source.genotype or schedule is None:
        raise AssertionError("Terminal operator changed the frozen genotype")
    selected = set(proposal.selected)
    if (
        not selected
        or len(selected) != len(proposal.selected)
        or any(type(o) is not int or not 0 <= o < len(starts) for o in selected)
        or len(schedule.starts) != len(starts)
        or any(
            t != old for i, (t, old) in enumerate(zip(schedule.starts, starts)) if i not in selected
        )
    ):
        raise AssertionError("Terminal operator changed timing outside its declared selection")
    return schedule


@dataclass(frozen=True)
class Pass1Cursor:
    """Frozen sources, next operator call and RNG at a committed Pass 1 boundary."""

    sources: tuple[Candidate, ...]
    order: tuple[int, ...]
    next_call: int
    rng: tuple[Any, ...]


def refine_archive(
    problem: ProblemInstance,
    archive: Archive,
    rng: Random,
    elapsed: Callable[[], float],
    cutoff_s: float,
    *,
    deferred_sources: bool = False,
    chained_a7: bool = False,
    chained_a7_budget_share: float = 0.50,
    pass1_budget_share: float = 1.0,
    chained_a7_seconds: float | None = None,
    pass1_checkpoint: float | None = None,
    pass1_resume: Pass1Cursor | None = None,
    dedup_terminal_sources: bool = False,
    prune_empty_a7_roots: bool = False,
    chained_scan: bool = False,
    pass1_alternatives: int = 3,
    alternate_peak_only: bool = False,
    done_physical_keys: set[PhysicalKey] | None = None,
    dispatch_floor_s: Mapping[str, float] | None = None,
) -> tuple[Archive, dict[str, Any], list[dict[str, Any]]]:
    """Spend the remaining common wall budget on exact terminal archive admission.

    The baseline uses frozen sources. Opt-in A7 may chain after baseline exhaustion.
    """
    started = elapsed()
    if not 0 <= pass1_budget_share <= 1:
        raise ValueError("Pass 1 budget share must be in [0, 1]")
    if pass1_checkpoint is not None and not math.isfinite(pass1_checkpoint):
        raise ValueError("Pass 1 checkpoint must be finite")
    if pass1_budget_share != 1:
        pass1_cutoff = started + max(0.0, cutoff_s - started) * pass1_budget_share
    else:
        pass1_cutoff = cutoff_s
    if chained_scan and not dedup_terminal_sources:
        raise ValueError("Chained scan requires objective deduplication")
    if dedup_terminal_sources and (pass1_resume is not None or pass1_checkpoint is not None):
        raise ValueError("Deduplicated refinement uses a pre-terminal fork")
    if dedup_terminal_sources and not 0 <= pass1_alternatives <= 3:
        raise ValueError("Pass 1 supports zero to three alternate MS per bucket")
    if pass1_resume is None:
        sources = tuple(archive.members)
        plan = (
            pass1_sources(sources, 0 if chained_scan else pass1_alternatives, tight=chained_scan)
            if dedup_terminal_sources
            else ()
        )
        order = (
            tuple(i for _, i, _ in plan)
            if dedup_terminal_sources
            else terminal_source_order(sources)
        )
        first_call = 0
    else:
        sources = pass1_resume.sources
        order = pass1_resume.order
        first_call = pass1_resume.next_call
        plan = ()
        rng.setstate(pass1_resume.rng)
    calls: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    next_call = first_call

    done = done_physical_keys if done_physical_keys is not None else set()
    visits_count = 0
    tariff_end = min(r.tariffs[-1].end for r in problem.regions) if dedup_terminal_sources else None
    late_proposal = late_exact = 0.0
    operator_seconds: dict[str, float] = {}
    targets: list[Point] = []
    target_ms: dict[Point, set[tuple[int, ...]]] = {}

    def bucket_for(point: Point) -> Point:
        if point in target_ms:
            return point
        # Tolerance equality is anchored, never transitively chained.
        tolerance = max(TOL.time, abs(point[0]) * TOL.relative)
        at = bisect_left(targets, (point[0] - 2 * tolerance, -math.inf))
        for i in range(at, len(targets)):
            target = targets[i]
            if target[0] > point[0] + 2 * tolerance:
                break
            if same_target(point, target):
                return target
        return point

    def record_target(point: Point, ms: tuple[int, ...]) -> None:
        point = bucket_for(point)
        if point not in target_ms:
            insort(targets, point)
            target_ms[point] = set()
        target_ms[point].add(ms)

    if chained_scan and done:
        for c in sources:
            if physical_key(c) in done:
                record_target(c.evaluation.objectives, c.genotype.ms)

    scan_round = 0

    def visits() -> Iterator[tuple[int, int, Candidate, Point, int]]:
        nonlocal scan_round
        if not chained_scan:
            for rank, index in enumerate(order):
                point, _, alternate = (
                    plan[rank] if plan else (sources[index].evaluation.objectives, index, 0)
                )
                yield rank, index, sources[index], point, alternate
            return
        i = visits_count
        current = tuple(archive.members)
        primaries = plan if not i and current == sources else pass1_sources(current, 0, tight=True)
        alternatives: tuple[tuple[Point, int, int], ...] = ()
        next_alternate = 1
        while True:
            before = archive.insertions
            if primaries:
                queue = primaries
                primaries = ()
            elif next_alternate <= pass1_alternatives:
                if not alternatives:
                    alternatives = pass1_sources(current, pass1_alternatives, tight=True)
                queue = tuple(row for row in alternatives if row[2] == next_alternate)
                next_alternate += 1
            else:
                return

            scan_round += 1
            for point, index, alternate in queue:
                c = current[index]
                visited = target_ms.get(bucket_for(point), ())
                if (
                    (alternate or not visited)
                    and len(visited) <= pass1_alternatives
                    and c.genotype.ms not in visited
                    and physical_key(c) not in done
                ):
                    if not alternate:
                        next_alternate = 1
                    yield i, i, c, point, alternate
                    i += 1

            if archive.insertions != before:
                # Keep new admissions out of the current snapshot, including A7
                # admissions made while the scanner is suspended inside this round.
                current = tuple(archive.members)
                primaries = pass1_sources(current, 0, tight=True)
                alternatives = ()

    def scan(limit: float, phase: str) -> Generator[str, tuple[float, str], None]:
        nonlocal archive, late_proposal, late_exact, visits_count, next_call
        for rank, index, incumbent, point, alternate in visits():
            if (rank + 1) * len(_OPERATORS) <= first_call:
                continue
            if elapsed() >= limit:
                limit, phase = yield "deadline"
            key = physical_key(incumbent) if dedup_terminal_sources else None
            if key is not None and key in done:
                continue
            if deferred_sources and not incumbent.schedule.resource_wait:
                incumbent = replace(
                    incumbent,
                    schedule=refresh_diagnostics(problem, incumbent.genotype, incumbent.schedule),
                )
            # Preserve operator rotation; alternate-only lanes may use just PeakCoalition.
            offset = rank % len(_OPERATORS)
            operators = (*_OPERATORS[offset:], *_OPERATORS[:offset])
            if alternate and alternate_peak_only:
                operators = tuple(pair for pair in operators if pair[0] == "peak_coalition")
            for slot, (name, propose) in enumerate(operators):
                call_index = rank * len(_OPERATORS) + slot
                if call_index < first_call:
                    continue
                call_start = elapsed()
                if pass1_checkpoint is not None and call_start >= pass1_checkpoint:
                    next_call = call_index
                    yield "checkpoint"
                    return
                if call_start >= limit:
                    limit, phase = yield "deadline"
                    call_start = elapsed()
                if dispatch_floor_s is not None:
                    expected = max(
                        dispatch_floor_s.get(name, 0.0), 1.35 * operator_seconds.get(name, 0.0)
                    )
                    if call_start + expected >= limit:
                        limit, phase = yield "dispatch_guard"
                        call_start = elapsed()
                if dedup_terminal_sources and call_start + 1.25 * late_proposal + 0.005 >= limit:
                    limit, phase = yield "dispatch_guard"
                    call_start = elapsed()
                if key is not None and key not in done:
                    done.add(key)
                    if chained_scan:
                        record_target(point, incumbent.genotype.ms)
                    visits_count += 1
                batch = propose(problem, incumbent, _CANDIDATES_PER_CALL, _CONFIG, rng)
                proposed = elapsed()
                if dispatch_floor_s is not None:
                    operator_seconds[name] = max(
                        operator_seconds.get(name, 0.0), proposed - call_start
                    )
                if dedup_terminal_sources:
                    late_proposal = max(late_proposal, proposed - call_start)
                call: dict[str, Any] = {
                    "source": index,
                    "operator": name,
                    "started_s": call_start,
                    "proposal_finished_s": proposed,
                    "finished_s": proposed,
                    "construction_attempts": batch.attempts,
                    "generated": len(batch.proposals),
                    "instrumentation": batch.instrumentation,
                    "candidates": [],
                }
                if dedup_terminal_sources:
                    call.update(
                        phase=phase,
                        cutoff_s=limit,
                        alternate_rank=alternate,
                        source_ms=incumbent.genotype.ms,
                        source_os=incumbent.genotype.os,
                        source_starts=incumbent.schedule.starts,
                    )
                    if chained_scan:
                        call["source_round"] = scan_round
                        call["source_flow"] = incumbent.evaluation.flow
                calls.append(call)
                counts["calls"] += 1
                counts["construction_attempts"] += batch.attempts
                counts["generated"] += len(batch.proposals)
                if len(batch.proposals) > _CANDIDATES_PER_CALL:
                    raise AssertionError("Terminal operator exceeded the candidate budget")
                continuation = False
                if proposed >= limit:
                    call["cutoff"] = "proposal"
                    limit, phase = yield "deadline"
                    continuation = True

                for proposal in batch.proposals:
                    exact_start = elapsed()
                    if exact_start >= limit:
                        call["cutoff"] = "before_exact"
                        call["finished_s"] = elapsed()
                        limit, phase = yield "deadline"
                        continuation = True
                        exact_start = elapsed()
                    if dedup_terminal_sources and exact_start + 1.25 * late_exact + 0.005 >= limit:
                        call["finished_s"] = exact_start
                        limit, phase = yield "dispatch_guard"
                        continuation = True
                        exact_start = elapsed()
                    if continuation:
                        call = dict(
                            call,
                            phase=phase,
                            cutoff_s=limit,
                            started_s=exact_start,
                            proposal_finished_s=exact_start,
                            finished_s=exact_start,
                            construction_attempts=0,
                            generated=0,
                            instrumentation={},
                            candidates=[],
                            continuation=True,
                        )
                        call.pop("cutoff", None)
                        calls.append(call)
                        counts["calls"] += 1
                        continuation = False
                    schedule = _check_timing(incumbent, proposal)
                    if tariff_end is not None and schedule.horizon(problem) > tariff_end:
                        counts["tariff_outside_pass1"] += 1
                        continue
                    exact = evaluate(problem, proposal.genotype, schedule)
                    exact_finished = elapsed()
                    row: dict[str, Any] = {
                        "selected": proposal.selected,
                        "starts": schedule.starts,
                        "feasible": exact.feasible,
                        "exact_started_s": exact_start,
                        "exact_finished_s": exact_finished,
                        "outcome": "infeasible",
                    }
                    call["candidates"].append(row)
                    counts["exact_checks"] += 1
                    if exact.feasible:
                        row.update(
                            flow=exact.flow, bill=exact.bill, tou=exact.tou, demand=exact.demand
                        )
                        counts["feasible_exact"] += 1
                    if exact_finished >= limit:
                        row["outcome"] = "deadline"
                        call["cutoff"] = "exact"
                        call["finished_s"] = elapsed()
                        limit, phase = yield "deadline"
                        continuation = True
                        continue
                    if not exact.feasible:
                        continue

                    staged = copy.copy(archive)
                    staged.members = list(archive.members)
                    candidate = Candidate(proposal.genotype, schedule, exact, "terminal:" + name)
                    insert = staged.consider(candidate)
                    front = None
                    if insert:
                        refreshed = refresh_diagnostics(problem, candidate.genotype, schedule)
                        assert refreshed.starts == schedule.starts
                        staged.members[staged.members.index(candidate)] = replace(
                            candidate, schedule=refreshed
                        )
                        row.update(
                            resource_wait=refreshed.resource_wait,
                            intentional_wait=refreshed.intentional_wait,
                        )
                        front = local_front([c.evaluation.objectives for c in staged.members])
                    completed = elapsed()
                    if dedup_terminal_sources:
                        late_exact = max(late_exact, completed - exact_start)
                    if completed >= limit:
                        row["outcome"] = "deadline"
                        call["cutoff"] = "admission"
                        call["finished_s"] = elapsed()
                        limit, phase = yield "deadline"
                        continuation = True
                        continue
                    archive = staged
                    counts["archive_attempts"] += 1
                    row["completed_s"] = completed
                    row["outcome"] = "inserted" if insert else "rejected"
                    if insert:
                        counts["archive_insertions"] += 1
                        assert front is not None
                        updates.append(
                            {
                                "elapsed_s": completed,
                                "front": front,
                                "archive_attempts": archive.attempts,
                            }
                        )
                if not continuation:
                    call["finished_s"] = elapsed()

    # Suspending the scan keeps the current operator batch and its unevaluated suffix
    # alive across A7. The candidate that actually overran is logged and discarded.
    scanner = scan(pass1_cutoff, "pass1")
    stop = next(scanner, "sources_exhausted")
    audit: dict[str, Any] = {
        "started_s": started,
        "finished_s": elapsed(),
        "stop": stop,
        "candidate_limit": _CANDIDATES_PER_CALL,
        "source_order": order,
        "counts": dict(counts),
        "calls": calls,
    }
    if pass1_budget_share != 1:
        audit["pass1_cutoff_s"] = pass1_cutoff
    if dedup_terminal_sources:
        audit.update(
            dedup_sources=True,
            chained_scan=chained_scan,
            source_members=len(sources),
            frontier_sources=sum(alt == 0 for _, _, alt in plan),
            alternate_sources=sum(alt != 0 for _, _, alt in plan),
            source_visits=visits_count,
            pass1_finished_s=audit["finished_s"],
        )

    if stop == "checkpoint":
        audit["_pass1_cursor"] = Pass1Cursor(sources, order, next_call, rng.getstate())
    elif chained_a7 or chained_a7_seconds is not None:
        archive = append_a7_pass2(
            problem,
            archive,
            elapsed,
            cutoff_s,
            chained_a7_budget_share,
            audit,
            updates,
            _check_timing,
            chained_a7_seconds=chained_a7_seconds,
            dedup_terminal_sources=dedup_terminal_sources,
            prune_empty_a7_roots=prune_empty_a7_roots,
        )
        if dedup_terminal_sources:
            began = audit["pass2_end_s"]
            interrupted = stop in ("deadline", "dispatch_guard") and pass1_cutoff < cutoff_s
            new_front = chained_scan and any(
                row["outcome"] == "inserted"
                for call in calls
                if call.get("phase") == "pass2"
                for row in call["candidates"]
            )
            if (interrupted or new_front) and began + 1.25 * max(
                late_proposal, late_exact
            ) + 0.005 < cutoff_s:
                counts.clear()
                counts.update(audit["counts"])
                if not interrupted:
                    # Re-enter the chain after A7 changes an exhausted frontier.
                    scanner = scan(cutoff_s, "pass1_resume")
                    resumed_stop = next(scanner, "sources_exhausted")
                else:
                    try:
                        resumed_stop = scanner.send((cutoff_s, "pass1_resume"))
                    except StopIteration:
                        resumed_stop = "sources_exhausted"
                finished = elapsed()
                audit.update(
                    counts=dict(counts),
                    finished_s=finished,
                    source_visits=visits_count,
                    pass1_resume_started_s=began,
                    pass1_resume_finished_s=finished,
                    pass1_resume_stop=resumed_stop,
                    reclaim_budget_left_s=max(0.0, cutoff_s - finished),
                )
    return archive, audit, updates


def extend_terminal_refinement(
    problem: ProblemInstance,
    archive: Archive,
    elapsed: Callable[[], float],
    cutoff_s: float,
    audit: dict[str, Any],
    *,
    budget_share: float = 0.50,
    chained_a7_seconds: float | None = None,
) -> tuple[Archive, list[dict[str, Any]], int]:
    """Extend a committed Pass 1 ledger and return only newly committed events."""
    polish = audit["polish"] if audit.get("kind") == "T1" else audit
    if "pass2_schema" in polish:
        raise ValueError("Refinement already passed its chain boundary")
    checks = polish["counts"].get("exact_checks", 0)
    events: list[dict[str, Any]] = []
    refined = append_a7_pass2(
        problem,
        archive,
        elapsed,
        cutoff_s,
        budget_share,
        polish,
        events,
        _check_timing,
        chained_a7_seconds=chained_a7_seconds,
    )
    new_checks = polish["counts"].get("exact_checks", 0) - checks
    if polish is not audit:
        audit["exact"] += new_checks
        audit["finished_s"] = polish["finished_s"]
    return refined, events, new_checks
