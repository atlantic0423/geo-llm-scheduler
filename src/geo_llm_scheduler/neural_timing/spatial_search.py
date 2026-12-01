"""Step 3 steady-state spatial search and its independent exact archive."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, replace
from time import perf_counter
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import (
    Frame,
    SkeletonCurve,
    local_front,
    update_library,
)
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.rule_curve import rule_curve
from geo_llm_scheduler.neural_timing.spatial_moves import (
    OPERATORS,
    Mutation,
    SpatialDomain,
    initial_skeletons,
)
from geo_llm_scheduler.neural_timing.terminal_refine import refine_archive
from geo_llm_scheduler.utils.numeric import TOL, close

Supplement = Callable[[BatchEngine, NativeWitnesses], dict[str, Any]]
_SPATIAL_BUDGET_FRACTION = 0.95


class _Deadline(TimeoutError):
    pass


def _digest(ms: MS | None) -> str | None:
    if ms is None:
        return None
    return hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest()


def _serialize(c: Candidate) -> dict[str, Any]:
    result = c.evaluation
    return {
        "ms": c.genotype.ms,
        "starts": c.schedule.starts,
        "origin": c.origin,
        "flow": result.flow,
        "bill": result.bill,
        "tou": result.tou,
        "demand": result.demand,
    }


def _objectives(archive: Archive) -> list[tuple[float, float]]:
    return list(local_front([c.evaluation.objectives for c in archive.members]))


def search_spatial(
    problem: ProblemInstance,
    seed: int,
    budget_seconds: float,
    *,
    supplement: Supplement | None = None,
    started_at: float | None = None,
    clock: Callable[[], float] = perf_counter,
    capacity: int = 16,
    max_proposals: int | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    terminal_polish: bool = False,
) -> dict[str, Any]:
    """Search legal MS with rule-curve survival and optional exact archive supplementation.

    The clock starts before initialization. Only complete transactions admitted
    before the spatial cutoff contribute to the final archive and parent library.
    When enabled, the last 5% can improve the exact archive with frozen MS only.
    """
    if not math.isfinite(budget_seconds) or budget_seconds <= 0 or not 2 <= capacity <= 16:
        raise ValueError("Positive finite budget and pool capacity from 2 to 16 required")
    if max_proposals is not None and max_proposals < 0:
        raise ValueError("Proposal cap must be nonnegative")
    began = clock() if started_at is None else started_at
    spatial_cutoff = (
        budget_seconds * _SPATIAL_BUDGET_FRACTION if terminal_polish else budget_seconds
    )

    def elapsed() -> float:
        return clock() - began

    def check() -> None:
        if elapsed() >= spatial_cutoff:
            raise _Deadline

    counts: Counter[str] = Counter()
    initial: Counter[str] = Counter()
    ops: dict[str, Counter[str]] = defaultdict(Counter)
    archive = Archive()
    members: tuple[SkeletonCurve, ...] = ()
    frame: Frame | None = None
    initial_frame: Frame | None = None
    history: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    proposal_rows: list[dict[str, Any]] = []
    seen: set[MS] = set()
    stopped = "budget"
    stage = "initialization"
    initial_elapsed: float | None = None
    last_report = float("-inf")
    proposal_rng = random.Random(derive(seed, "step3-proposals"))
    init_rng = random.Random(derive(seed, "step3-initialization"))

    def heartbeat() -> None:
        nonlocal last_report
        now = elapsed()
        if on_progress is not None and now - last_report >= 5.0:
            on_progress(
                {
                    "state": "running",
                    "stage": stage,
                    "elapsed_s": now,
                    "archive_size": len(archive.members),
                    "counts": dict(counts),
                }
            )
            last_report = now

    def count_bill_exact() -> None:
        counts["bill4_exact_trials"] += 1
        check()

    def transaction(ms: MS, source: str, move: Mutation | None) -> tuple[bool, str | None]:
        nonlocal archive, members, frame
        check()
        counts["est_calls"] += 1
        group = engine.extract_est_features(ms)
        check()
        if group.fastest is None:
            counts["no_est_witness"] += 1
            return False, None
        rules = rule_curve(engine, group)
        assert len(rules["starts"]) == 20
        counts["rule_expanded_slots"] += 20
        counts["rule_fallback_slots"] += sum(bool(x) for x in rules["fell_back"])
        check()
        pieces = [(rules, "rule")]
        if supplement is not None:
            learned = supplement(engine, group)
            assert len(learned["starts"]) == 7
            counts["learned_expanded_slots"] += 7
            counts["learned_fallback_slots"] += sum(bool(x) for x in learned["fell_back"])
            check()
            pieces.append((learned, "learned"))
        staged = copy.copy(archive)
        staged.members = list(archive.members)
        physical: dict[tuple[float, ...], Candidate] = {}
        attempted: Counter[str] = Counter()
        inserted: Counter[str] = Counter()
        points = []
        for raw, via in pieces:
            for row, starts in enumerate(raw["starts"]):
                check()
                key = tuple(map(float, starts))
                label = "est" if via == "rule" and row == 0 else via
                if key not in physical:
                    proof = engine.certify_row(group, raw, row)
                    physical[key] = proof
                    counts["python_exact_checks"] += 1
                candidate = physical[key]
                objective = candidate.evaluation.objectives
                if not (
                    close(objective[0], float(raw["flows"][row]), TOL.time)
                    and close(objective[1], float(raw["bills"][row]), TOL.cost)
                ):
                    raise AssertionError(
                        "Native objective differs from the independent exact scorer"
                    )
                check()
                if via == "rule":
                    points.append(objective)
                attempted[label] += 1
                inserted[label] += int(staged.consider(replace(candidate, origin=label)))
        check()
        child = SkeletonCurve(ms, local_front(points))
        old_frame = frame
        outcome = None
        if frame is None:
            next_members, next_frame, removed = (*members, child), None, None
            retained = True
        else:
            outcome = update_library(members, child, frame, capacity)
            next_members, next_frame, removed = outcome.members, outcome.frame, outcome.removed
            retained = removed != ms
        changed = staged.insertions != archive.insertions
        shape = _objectives(staged) if changed else None
        completion = elapsed()
        if completion >= spatial_cutoff:
            raise _Deadline
        archive, members, frame = staged, next_members, next_frame
        counts["evaluated_skeletons"] += 1
        counts["committed_slots"] += sum(attempted.values())
        for label in attempted:
            counts[f"archive_attempts_{label}"] += attempted[label]
            counts[f"archive_insertions_{label}"] += inserted[label]
        if move is None:
            initial[source] += 1
            seed_rows.append(
                {
                    "source": source,
                    "ms": ms,
                    "fingerprint": _digest(ms),
                    "rule_points": child.points,
                }
            )
        else:
            assert outcome is not None
            ops[source]["evaluated"] += 1
            ops[source]["retained"] += int(retained)
            counts["library_updates"] += int(retained)
            counts["reference_expansions"] += int(old_frame != frame)
            counts["zero_contribution_children"] += int(outcome.contributions[-1] <= 1e-12)
            for index in outcome.protected:
                counts["protected_endpoint_observations"] += 1
                counts["protected_positive_contribution"] += int(
                    outcome.contributions[index] > 1e-12
                )
        if shape is not None:
            history.append(
                {"elapsed_s": completion, "front": shape, "archive_attempts": archive.attempts}
            )
        heartbeat()
        return retained, _digest(removed)

    reached_cutoff = False
    try:
        check()
        domain = SpatialDomain(problem)
        engine = BatchEngine(problem)
        heartbeat()
        for entry in initial_skeletons(domain, engine, init_rng, check, count_bill_exact):
            seen.add(entry.ms)
            transaction(entry.ms, entry.source, None)
            if len(members) == capacity:
                break
        initial_elapsed = elapsed()
        if not members:
            stopped = "no_feasible_seed"
        else:
            initial_frame = Frame.fit([p for c in members for p in c.points])
            frame = initial_frame
            stage = "search"
            while True:
                check()
                if max_proposals is not None and counts["proposal_draws"] >= max_proposals:
                    stopped = "proposal_limit"
                    break
                parent = members[proposal_rng.randrange(len(members))].ms
                attempt, empty = domain.propose(parent, proposal_rng)
                counts["proposal_draws"] += 1
                for op in empty:
                    ops[op]["empty"] += 1
                trace: dict[str, Any] = {
                    "parent": _digest(parent),
                    "empty": empty,
                    "operator": attempt.operator if attempt else None,
                    "child": _digest(attempt.ms) if attempt else None,
                }
                proposal_rows.append(trace)
                if attempt is None:
                    counts["empty_draws"] += 1
                    trace["outcome"] = "empty"
                    if len(members) == 1 or not domain.active:
                        stopped = "no_moves"
                        break
                    heartbeat()
                    continue
                k = attempt.operator
                if not domain.valid(attempt.ms):
                    raise AssertionError("Operator emitted an illegal machine pair")
                ops[k]["proposed"] += 1
                ops[k]["moved_jobs"] += len(attempt.touched)
                trace["size"] = len(attempt.touched)
                trace["kv_delta_seconds"] = attempt.kv_delta_seconds
                if attempt.ms in seen:
                    ops[k]["duplicate"] += 1
                    counts["duplicate_proposals"] += 1
                    trace["outcome"] = "duplicate"
                    heartbeat()
                    continue
                seen.add(attempt.ms)
                prior = counts["evaluated_skeletons"]
                trace["outcome"] = "unfinished"
                kept, evicted = transaction(attempt.ms, k, attempt)
                trace["outcome"] = (
                    ("retained" if kept else "rejected")
                    if counts["evaluated_skeletons"] > prior
                    else "no_witness"
                )
                trace["evicted"] = evicted
    except _Deadline:
        counts["deadline_stops"] += 1
        reached_cutoff = True
    terminal = None
    if terminal_polish and reached_cutoff and archive.members:
        stage = "terminal"
        before = {
            "cutoff_s": spatial_cutoff,
            "observed_transition_s": elapsed(),
            "archive": [_serialize(c) for c in archive.members],
            "archive_attempts": archive.attempts,
            "archive_insertions": archive.insertions,
            "evaluated_skeletons": counts["evaluated_skeletons"],
            "library_sha256": hashlib.sha256(
                json.dumps([asdict(c) for c in members], separators=(",", ":")).encode()
            ).hexdigest(),
        }
        heartbeat()
        archive, terminal, updates = refine_archive(
            problem, archive, random.Random(derive(seed, "step4-terminal")), elapsed, budget_seconds
        )
        terminal["before"] = before
        history.extend(updates)
    return {
        "state": "complete" if archive.members else "no_result",
        "seed": seed,
        "budget_s": budget_seconds,
        "elapsed_s": elapsed(),
        "initialization_s": initial_elapsed,
        "stop": stopped,
        "arm": "hybrid_archive" if supplement is not None else "rule",
        "terminal_enabled": terminal_polish,
        "terminal": terminal,
        "counts": dict(counts),
        "initial_sources": dict(initial),
        "operator_stats": {name: dict(ops[name]) for name, _ in OPERATORS},
        "initialization": seed_rows,
        "proposal_trace": proposal_rows,
        "history": history,
        "initial_frame": asdict(initial_frame) if initial_frame else None,
        "search_frame": asdict(frame) if frame else None,
        "library": [asdict(c) for c in members],
        "archive": [_serialize(c) for c in archive.members],
        "archive_totals": {
            "attempts": archive.attempts,
            "insertions": archive.insertions,
            "peak": archive.peak_size,
        },
    }
