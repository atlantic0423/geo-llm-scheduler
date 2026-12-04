"""Budgeted timing-only refinement of a frozen spatial-search archive."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.lsv2.polish import FastRightShiftPolish
from geo_llm_scheduler.lsv2.polish_selection import PhysicalKey, physical_key
from geo_llm_scheduler.neural_timing.curve_union import Frame, local_front
from geo_llm_scheduler.neural_timing.terminal_a7 import append_a7_pass2
from geo_llm_scheduler.neural_timing.terminal_sources import prioritized_frontier
from geo_llm_scheduler.operators.active_pack import ActivePack
from geo_llm_scheduler.operators.base import Proposal
from geo_llm_scheduler.operators.peak_coalition import PeakCoalition
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import identity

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
    chained_scan: bool = False,
    done_physical_keys: set[PhysicalKey] | None = None,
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
    if pass1_resume is None:
        sources = tuple(archive.members)
        order = (
            prioritized_frontier(sources, tight=chained_scan)
            if dedup_terminal_sources
            else terminal_source_order(sources)
        )
        first_call = 0
    else:
        sources = pass1_resume.sources
        order = pass1_resume.order
        first_call = pass1_resume.next_call
        rng.setstate(pass1_resume.rng)
    calls: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    stop = "sources_exhausted"
    next_call = first_call

    done = done_physical_keys if done_physical_keys is not None else set()
    done_objectives = {c.evaluation.objectives for c in sources if done and physical_key(c) in done}
    visits_count = 0
    tariff_end = min(r.tariffs[-1].end for r in problem.regions) if dedup_terminal_sources else None
    late_proposal = late_exact = 0.0

    def visits() -> Iterator[tuple[int, int, Candidate]]:
        if not chained_scan:
            for rank, index in enumerate(order):
                yield rank, index, sources[index]
            return
        cached_insertions = -1
        candidates: Iterator[Candidate] = iter(())
        i = 0
        while elapsed() < pass1_cutoff:
            if archive.insertions != cached_insertions:
                cached_insertions = archive.insertions
                current = tuple(archive.members)
                candidates = (current[index] for index in prioritized_frontier(current, tight=True))
            target = next(
                (
                    c
                    for c in candidates
                    if physical_key(c) not in done
                    and c.evaluation.objectives not in done_objectives
                ),
                None,
            )
            if target is None:
                return
            yield i, i, target
            i += 1

    for rank, index, incumbent in visits():
        if (rank + 1) * len(_OPERATORS) <= first_call:
            continue
        if elapsed() >= pass1_cutoff:
            stop = "deadline"
            break
        key = physical_key(incumbent) if dedup_terminal_sources else None
        if key is not None and key in done:
            continue
        if deferred_sources and not incumbent.schedule.resource_wait:
            incumbent = replace(
                incumbent,
                schedule=refresh_diagnostics(problem, incumbent.genotype, incumbent.schedule),
            )
        # Vary which operator gets the first chance when the remaining budget is small.
        offset = rank % len(_OPERATORS)
        for slot, (name, propose) in enumerate((*_OPERATORS[offset:], *_OPERATORS[:offset])):
            call_index = rank * len(_OPERATORS) + slot
            if call_index < first_call:
                continue
            call_start = elapsed()
            if pass1_checkpoint is not None and call_start >= pass1_checkpoint:
                stop = "checkpoint"
                next_call = call_index
                break
            if call_start >= pass1_cutoff:
                stop = "deadline"
                break
            if dedup_terminal_sources and call_start + 1.25 * late_proposal + 0.005 >= pass1_cutoff:
                stop = "dispatch_guard"
                break
            if key is not None and key not in done:
                done.add(key)
                done_objectives.add(incumbent.evaluation.objectives)
                visits_count += 1
            batch = propose(problem, incumbent, _CANDIDATES_PER_CALL, _CONFIG, rng)
            proposed = elapsed()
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
                    phase="pass1",
                    source_ms=incumbent.genotype.ms,
                    source_os=incumbent.genotype.os,
                    source_starts=incumbent.schedule.starts,
                )
            calls.append(call)
            counts["calls"] += 1
            counts["construction_attempts"] += batch.attempts
            counts["generated"] += len(batch.proposals)
            if len(batch.proposals) > _CANDIDATES_PER_CALL:
                raise AssertionError("Terminal operator exceeded the candidate budget")
            if proposed >= pass1_cutoff:
                call["cutoff"] = "proposal"
                stop = "deadline"
                break

            for proposal in batch.proposals:
                exact_start = elapsed()
                if exact_start >= pass1_cutoff:
                    call["cutoff"] = "before_exact"
                    stop = "deadline"
                    break
                if (
                    dedup_terminal_sources
                    and exact_start + 1.25 * late_exact + 0.005 >= pass1_cutoff
                ):
                    stop = "dispatch_guard"
                    break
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
                    row.update(flow=exact.flow, bill=exact.bill, tou=exact.tou, demand=exact.demand)
                    counts["feasible_exact"] += 1
                if exact_finished >= pass1_cutoff:
                    row["outcome"] = "deadline"
                    call["cutoff"] = "exact"
                    stop = "deadline"
                    break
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
                if completed >= pass1_cutoff:
                    row["outcome"] = "deadline"
                    call["cutoff"] = "admission"
                    stop = "deadline"
                    break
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
            call["finished_s"] = elapsed()
            if stop in ("deadline", "dispatch_guard"):
                break
        if stop in ("deadline", "checkpoint", "dispatch_guard"):
            break

    audit = {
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
            frontier_sources=len(order),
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
