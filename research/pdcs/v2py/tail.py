"""Frozen neural K20 expansion before exact terminal polishing."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable
from dataclasses import replace
from time import perf_counter
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.batch import NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import local_front
from geo_llm_scheduler.neural_timing.terminal_refine import refine_archive, terminal_source_order
from geo_llm_scheduler.neural_timing.terminal_sources import prioritized_frontier
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, close

from .engine import CertifiedBatch, ExpansionDeadline, PythonBatchEngine

BatchEngine = PythonBatchEngine
Expander = Callable[[BatchEngine, NativeWitnesses], dict[str, Any]]


def physical_row(c: Candidate) -> dict[str, Any]:
    """Collect independently recomputable candidate fields."""
    e = c.evaluation
    return {
        "ms": c.genotype.ms,
        "starts": c.schedule.starts,
        "origin": c.origin,
        "flow": e.flow,
        "bill": e.bill,
        "tou": e.tou,
        "demand": e.demand,
    }


def stage_deadlines(budget: float) -> tuple[float, float]:
    """Reserve the eight LP slots and a bounded inter-stage handoff buffer."""
    reserve = max(2.5, .02*budget) if budget >= 120. else max(.02*budget, min(1.2, .08*budget))
    guard = min(.15, .012*budget)
    cutoff = budget-reserve-guard
    return cutoff-.04*budget, cutoff


def neural_terminal(
    problem: ProblemInstance,
    archive: Archive,
    rng: random.Random,
    elapsed: Callable[[], float],
    cutoff_s: float,
    prepare: Callable[[], Expander],
    *,
    deferred_sources: bool = False,
    pass1_budget_share: float = 1.0,
    chained_a7_seconds: float | None = None,
    pass1_fork_reserve_s: float | None = None,
    chained_a7: bool = False,
    chained_a7_budget_share: float = 0.50,
    dedup_terminal_sources: bool = False,
    prune_empty_a7_roots: bool = False,
    t1_budget_share: float = 1.0 / 3.0,
    chained_scan: bool = False,
    pass1_alternatives: int = 3,
    alternate_peak_only: bool = False,
    handoff_guard: bool = False,
) -> tuple[Archive, dict[str, Any], list[dict[str, Any]]]:
    """Expand timing witnesses and refine, optionally using a deduplicated handoff."""
    started = elapsed()
    expansion_cutoff = cutoff_s - max(0.0, cutoff_s - started) * 0.5
    if dedup_terminal_sources:
        if not math.isfinite(t1_budget_share) or not 0 < t1_budget_share <= 0.5:
            raise ValueError("Deduplicated T1 requires a budget share in (0, 0.5]")
        if pass1_fork_reserve_s is not None:
            raise ValueError("Deduplicated T1 uses a pre-terminal fork")
        expansion_cutoff = started + max(0.0, cutoff_s - started) * t1_budget_share
    # At this experimental boundary, reserve enough tail for Pass 2 and reclaim.
    if pass1_fork_reserve_s is not None:
        expansion_cutoff = min(expansion_cutoff, cutoff_s - pass1_fork_reserve_s - 0.65)
    expander = prepare() if expansion_cutoff > elapsed() else None
    engine = BatchEngine(problem) if expander is not None and expansion_cutoff > elapsed() else None
    if isinstance(engine, PythonBatchEngine):
        engine.expansion_allowed = lambda: elapsed() < expansion_cutoff
    prepared = elapsed()
    snapshots = tuple(archive.members)
    indices = (
        prioritized_frontier(snapshots)
        if dedup_terminal_sources
        else terminal_source_order(snapshots)
    )
    order = dict.fromkeys(snapshots[i].genotype.ms for i in indices)
    expansion: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    exact_count = 0
    max_native_error = 0.0
    expansion_batches = 0
    batch_max = 0.0
    exact_max = 0.0
    native_exact_calls = 0
    reused_exact = 0
    aborted_batches = 0
    times = dict(features_s=0.,infer_s=0.,archive_score_s=0.,archive_diagnostics_s=0.)
    for ms in order:
        if engine is None or elapsed() >= expansion_cutoff:
            break
        if dedup_terminal_sources or handoff_guard:
            batch_start = elapsed()
            if batch_start + 1.25 * batch_max + 0.005 >= expansion_cutoff:
                break
        began = perf_counter()
        group = engine.extract_est_features(ms)
        times["features_s"] += perf_counter() - began
        if group.fastest is None:
            raise AssertionError("A frozen feasible MS lost its EST witness")
        if elapsed() >= expansion_cutoff:
            break
        began = perf_counter()
        try:
            batch = expander(engine, group)
        except ExpansionDeadline:
            aborted_batches += 1
            break
        finally:
            times["infer_s"] += perf_counter() - began
        if dedup_terminal_sources or handoff_guard:
            batch_max = max(batch_max, elapsed() - batch_start)
        expansion_batches += 1
        assert len(batch["feasible"]) == 20 and batch["feasible"].all()
        for slot, starts in enumerate(batch["starts"]):
            if elapsed() >= expansion_cutoff:
                break
            if dedup_terminal_sources:
                exact_start = elapsed()
                if exact_start + 1.25 * exact_max + 0.005 >= expansion_cutoff:
                    break
            schedule = Schedule(tuple(map(float, starts)))
            began = perf_counter()
            score = batch.score_for(problem,group.genotype,schedule) if isinstance(batch,CertifiedBatch) else None
            if score is None:
                score = evaluate(problem, group.genotype, schedule)
                native_exact_calls += 1
            else:
                reused_exact += 1
            times["archive_score_s"] += perf_counter()-began
            if not score.feasible:
                raise AssertionError("Timing expansion failed independent exact feasibility")
            checks = [
                (batch["flows"][slot], score.flow, TOL.time),
                (batch["bills"][slot], score.bill, TOL.cost),
                (batch["tous"][slot], score.tou, TOL.cost),
                *(
                    (a, b, TOL.cost)
                    for a, b in zip(batch["demands"][slot], score.demand, strict=True)
                ),
            ]
            if not all(close(float(a), b, tol) for a, b, tol in checks):
                raise AssertionError("Native expansion and independent physical scorer differ")
            max_native_error = max(max_native_error, *(abs(float(a) - b) for a, b, _ in checks))
            exact_count += 1
            source = "expanded:est" if slot == 0 else "expanded:neural"
            cand = Candidate(group.genotype, schedule, score, source)
            row = physical_row(cand) | {"slot": slot, "fallback": bool(batch["fell_back"][slot])}
            expansion.append(row)
            if elapsed() >= expansion_cutoff:
                break
            staged = copy.copy(archive)
            staged.members = list(archive.members)
            inserted = staged.consider(cand)
            objectives = None
            if inserted:
                began = perf_counter()
                repaired = refresh_diagnostics(problem, cand.genotype, schedule)
                times["archive_diagnostics_s"] += perf_counter()-began
                assert repaired.starts == schedule.starts
                staged.members[staged.members.index(cand)] = replace(cand, schedule=repaired)
                objectives = local_front([c.evaluation.objectives for c in staged.members])
            committed = elapsed()
            if dedup_terminal_sources:
                exact_max = max(exact_max, committed - exact_start)
            if committed >= expansion_cutoff:
                break
            archive = staged
            row["admitted"] = inserted
            if objectives is not None:
                history.append(
                    {
                        "elapsed_s": committed,
                        "exact": exact_count,
                        "front": objectives,
                        "archive_attempts": staged.attempts,
                    }
                )

    expansion_end = elapsed()
    sources = [physical_row(c) for c in archive.members]
    chain_options: dict[str, Any] = (
        {"chained_a7": True, "chained_a7_budget_share": chained_a7_budget_share}
        if chained_a7
        else {}
    )
    if dedup_terminal_sources or chained_scan:
        chain_options.update(
            dedup_terminal_sources=dedup_terminal_sources,
            prune_empty_a7_roots=prune_empty_a7_roots,
            chained_scan=chained_scan,
            pass1_alternatives=pass1_alternatives,
            alternate_peak_only=alternate_peak_only,
        )
    checkpoint = None
    if pass1_fork_reserve_s is not None:
        pass1_start = elapsed()
        checkpoint = min(
            pass1_start + (cutoff_s - pass1_start) * 0.5,
            cutoff_s - pass1_fork_reserve_s - 0.35,
        )
    if handoff_guard:
        scale = max(.5, len(problem.jobs)/100)
        chain_options["dispatch_floor_s"] = {
            "right_shift": .06*scale, "active_pack": .18*scale, "peak_coalition": .30*scale,
        }
    if elapsed() < cutoff_s:
        archive, polish, updates = refine_archive(
            problem,
            archive,
            rng,
            elapsed,
            cutoff_s,
            deferred_sources=deferred_sources,
            pass1_budget_share=pass1_budget_share,
            chained_a7_seconds=chained_a7_seconds,
            pass1_checkpoint=checkpoint,
            **chain_options,
        )
    else:
        polish, updates = {"calls": [], "finished_s": elapsed(), "stop": "deadline"}, []
    updates_iter = iter(updates)
    checks_before_polish = exact_count
    if checkpoint is not None:
        polish["checkpoint_target_s"] = checkpoint
    for call in polish["calls"]:
        for row in call["candidates"]:
            exact_count += 1
            if row["outcome"] == "inserted":
                item = next(updates_iter)
                item["exact"] = exact_count
                history.append(item)
    assert next(updates_iter, None) is None
    return (
        archive,
        {
            "kind": "T1",
            "started_s": started,
            "prepared_s": prepared,
            "expansion_end_s": expansion_end,
            "finished_s": polish["finished_s"],
            "expansion_cutoff_s": expansion_cutoff,
            "expansion": expansion,
            "expanded_ms": len({row["ms"] for row in expansion}),
            "sources": sources,
            "polish": polish,
            "exact": exact_count,
            "expansion_exact": checks_before_polish,
            "native_max_abs_error": max_native_error,
            "batches": expansion_batches,
            "aborted_batches": aborted_batches,
            "terminal_exact_calls": native_exact_calls,
            "terminal_exact_reused": reused_exact,
            "engine_counts": dict(engine.counters) if isinstance(engine,PythonBatchEngine) else {},
            "engine_seconds": dict(engine.seconds) if isinstance(engine,PythonBatchEngine) else {},
            "seconds": times,
            **(
                dict(
                    t1_budget_share=t1_budget_share,
                    input_archive_members=len(snapshots),
                    t1_frontier_sources=len(indices),
                    t1_planned_ms=len(order),
                    t1_native_batches=expansion_batches,
                )
                if dedup_terminal_sources
                else {}
            ),
        },
        history,
    )
