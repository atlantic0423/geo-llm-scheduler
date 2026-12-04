"""Frozen neural K20 expansion before exact terminal polishing."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import local_front
from geo_llm_scheduler.neural_timing.terminal_refine import refine_archive, terminal_source_order
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, close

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
) -> tuple[Archive, dict[str, Any], list[dict[str, Any]]]:
    """Give T1 half the remaining wall budget, then refine until the deadline."""
    started = elapsed()
    expansion_cutoff = cutoff_s - max(0.0, cutoff_s - started) * 0.5
    # At this experimental boundary, reserve enough tail for Pass 2 and reclaim.
    if pass1_fork_reserve_s is not None:
        expansion_cutoff = min(expansion_cutoff, cutoff_s - pass1_fork_reserve_s - 0.65)
    expander = prepare()
    engine = BatchEngine(problem)
    prepared = elapsed()
    snapshots = tuple(archive.members)
    order = dict.fromkeys(snapshots[i].genotype.ms for i in terminal_source_order(snapshots))
    expansion: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    exact_count = 0
    max_native_error = 0.0
    for ms in order:
        if elapsed() >= expansion_cutoff:
            break
        group = engine.extract_est_features(ms)
        if group.fastest is None:
            raise AssertionError("A frozen feasible MS lost its EST witness")
        batch = expander(engine, group)
        assert len(batch["feasible"]) == 20 and batch["feasible"].all()
        for slot, starts in enumerate(batch["starts"]):
            if elapsed() >= expansion_cutoff:
                break
            schedule = Schedule(tuple(map(float, starts)))
            score = evaluate(problem, group.genotype, schedule)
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
                repaired = refresh_diagnostics(problem, cand.genotype, schedule)
                assert repaired.starts == schedule.starts
                staged.members[staged.members.index(cand)] = replace(cand, schedule=repaired)
                objectives = local_front([c.evaluation.objectives for c in staged.members])
            committed = elapsed()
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
    checkpoint = None
    if pass1_fork_reserve_s is not None:
        pass1_start = elapsed()
        checkpoint = min(
            pass1_start + (cutoff_s - pass1_start) * 0.5,
            cutoff_s - pass1_fork_reserve_s - 0.35,
        )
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
        },
        history,
    )
