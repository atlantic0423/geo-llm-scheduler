"""Opt-in deterministic terminal A7 chains with per-candidate deadline transactions."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import replace
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.curve_union import Frame, local_front
from geo_llm_scheduler.neural_timing.terminal_sources import frontier_owners
from geo_llm_scheduler.operators.base import Proposal
from geo_llm_scheduler.operators.packing_proxy import PackingBillProxy
from geo_llm_scheduler.scheduling.resources import ResourceView
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.scheduling.timing import move, packing_moves
from geo_llm_scheduler.utils.numeric import TOL

Move = tuple[int, float, float, float]
Key = Callable[[Move], tuple[float, ...]]
CheckTiming = Callable[[Candidate, Proposal], Schedule]
EFFICIENT = "active_pack_chain_eff"
GREEDY = "active_pack_chain_greedy"
LIMIT_STEPS = 40
LIMIT_EXACT = 240
CANDIDATE_LIMIT = 6
PROXY_WIDTH = 32


# The frozen V2 F05 handoff has its first legal move at distinct root four.
ZERO_RAW_ROOT_LIMIT = 4


def _efficiency(row: Move) -> tuple[float, ...]:
    op, start, gain, delta = row
    return (-int(delta <= TOL.time), -gain / max(1.0, delta), delta, -gain, op, start)


def _compression(row: Move) -> tuple[float, ...]:
    op, start, gain, delta = row
    return -gain, delta, op, start


def _diverse(rows: Sequence[Move], key: Key, limit: int, excluded: set[int]) -> list[Move]:
    ranked = sorted(rows, key=key)
    distinct = []
    used = set(excluded)
    for row in ranked:
        if row[0] not in used:
            distinct.append(row)
            used.add(row[0])
            if len(distinct) == limit:
                return distinct
    remaining = [row for row in ranked if row not in distinct]
    return distinct + remaining[: limit - len(distinct)]


def _proxy_pool(rows: Sequence[Move]) -> list[Move]:
    by_op: dict[int, list[Move]] = {}
    for row in rows:
        by_op.setdefault(row[0], []).append(row)
    reps: list[Move] = []
    for group in by_op.values():
        reps.extend(
            (
                min(group, key=lambda x: (-x[2], x[0], x[1])),
                min(group, key=lambda x: (x[3], x[0], x[1])),
                min(group, key=lambda x: (-x[2] / max(1.0, x[3]), x[0], x[1])),
            )
        )
    unique = tuple(dict.fromkeys(reps))
    efficiency = sorted(unique, key=_efficiency)[:PROXY_WIDTH]
    compression = sorted(unique, key=_compression)[:PROXY_WIDTH]
    return list(dict.fromkeys((*efficiency, *compression)))


def _shortlist(
    mode: str, rows: Sequence[Move], pool: Sequence[Move], scores: dict[tuple[int, float], float]
) -> list[Move]:
    direct = _diverse(rows, _efficiency if mode == EFFICIENT else _compression, 2, set())
    direct_keys = {(r[0], r[1]) for r in direct}

    def rank(r: Move) -> tuple[float, ...]:
        op, t, gain, delta = r
        saving = scores[op, t]
        if mode == EFFICIENT:
            return (
                -int(delta <= TOL.time),
                -saving / max(1.0, delta),
                -saving,
                delta,
                -gain,
                op,
                t,
            )
        return -saving, -gain, delta, op, t

    available = [r for r in pool if (r[0], r[1]) not in direct_keys]
    return direct + _diverse(available, rank, 4, {r[0] for r in direct})


def _starts(
    archive: Archive, *, dedup_terminal_sources: bool = False
) -> list[tuple[str, Candidate]]:
    owners: dict[tuple[float, float], Candidate] = {}
    representatives = (
        tuple(archive.members[i] for i in frontier_owners(archive.members))
        if dedup_terminal_sources
        else archive.members
    )
    for point in representatives:
        owners.setdefault(point.evaluation.objectives, point)
    front = tuple(owners) if dedup_terminal_sources else local_front(tuple(owners))
    if not front:
        return []
    minimum = front[0][0]
    tight = [i for i in range(1, len(front)) if front[i][0] <= 1.05 * minimum]
    e = [0]
    g = [len(front) - 1]
    if tight:
        e.append(min(tight, key=lambda i: (front[i][1], front[i][0])))
    if len(front) > 1:
        frame = Frame.fit(front)
        projected = [frame.project(point) for point in front]
        left = min(
            range(len(front) - 1), key=lambda i: (-math.dist(projected[i], projected[i + 1]), i)
        )
        e.append(left)
        g.append(left + 1)
    e.append(len(front) // 2)
    g.append(3 * (len(front) - 1) // 4)
    # Interleave role order so both modes get an early chance.
    return [
        (mode, owners[front[i]])
        for rank in range(4)
        for mode, indices in (
            (EFFICIENT, tuple(dict.fromkeys(e))),
            (GREEDY, tuple(dict.fromkeys(g))),
        )
        for i in indices[rank : rank + 1]
    ]


def _choice(
    mode: str, incumbent: Candidate, point: Candidate, op: int, t: float
) -> tuple[float, ...]:
    bill, flow = point.evaluation.bill, point.evaluation.flow
    if mode == GREEDY:
        return bill, flow, op, t
    delta = flow - incumbent.evaluation.flow
    saved = incumbent.evaluation.bill - bill
    return int(delta > TOL.time), -saved / max(1.0, delta), bill, flow, op, t


def append_a7_pass2(
    problem: ProblemInstance,
    archive: Archive,
    elapsed: Callable[[], float],
    cutoff: float,
    share: float,
    audit: dict[str, Any],
    updates: list[dict[str, Any]],
    check_timing: CheckTiming,
    *,
    chained_a7_seconds: float | None = None,
    dedup_terminal_sources: bool = False,
    prune_empty_a7_roots: bool = False,
) -> Archive:
    """Extend the Pass 1 audit and archive with budgeted A7 chain transactions."""
    if not math.isfinite(share) or not 0 <= share <= 1:
        raise ValueError("A7 budget share must be in [0, 1]")
    began = elapsed()
    if chained_a7_seconds is None:
        deadline = min(cutoff, began + max(0.0, cutoff - began) * share)
        entered = began < cutoff and share > 0
    else:
        if not math.isfinite(chained_a7_seconds) or chained_a7_seconds < 0:
            raise ValueError("A7 seconds must be finite and nonnegative")
        deadline = min(cutoff, began + chained_a7_seconds)
        entered = began < deadline
    audit.update(
        pass2_schema=1,
        pass2_entered=entered,
        pass2_start_s=began,
        pass2_deadline_s=deadline,
        pass2_skip_reason=None
        if entered
        else ("pass1_hit_cutoff" if began >= cutoff else "no_remaining_budget"),
    )
    counts: Counter[str] = Counter(audit["counts"])
    spent: dict[str, float] = {}
    worst: dict[str, float] = {}

    chain_deadline = deadline

    def room_for(kind: str) -> bool:
        return elapsed() + 1.25 * worst.get(kind, 0.0) + 0.005 < chain_deadline

    def timing(kind: str, start: float) -> float:
        done = elapsed()
        taken = done - start
        spent[kind] = spent.get(kind, 0.0) + taken
        worst[kind] = max(worst.get(kind, 0.0), taken)
        return done

    def deadline_label(now: float) -> str:
        return "deadline" if now >= cutoff else "pass2_deadline"

    def refresh(point: Candidate) -> Candidate:
        start = elapsed()
        schedule = refresh_diagnostics(problem, point.genotype, point.schedule)
        timing("refresh", start)
        if schedule.starts != point.schedule.starts:
            raise AssertionError("A7 diagnostics changed frozen timing")
        return replace(point, schedule=schedule)

    seen: set[tuple[str, tuple[int, ...], tuple[float, ...]]] = set()
    tariff_end = min(r.tariffs[-1].end for r in problem.regions)
    sources = _starts(archive, dedup_terminal_sources=dedup_terminal_sources) if entered else []
    empty_physical: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    checked_roots: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    prune = dedup_terminal_sources and prune_empty_a7_roots
    all_roots_empty = True
    early_prune = False
    for chain_id, (mode, incumbent) in enumerate(sources):
        if (chained_a7_seconds is not None or dedup_terminal_sources) and chain_id < len(
            sources
        ) - 1:
            root_share = 1.0 / 3.0 if dedup_terminal_sources else 0.50
            chain_deadline = min(deadline, elapsed() + (deadline - began) * root_share)
        else:
            chain_deadline = deadline
        chain_exact = 0
        for step in range(LIMIT_STEPS):
            current = mode, incumbent.genotype.ms, incumbent.schedule.starts
            if (
                current in seen
                or current[1:] in empty_physical
                or chain_exact >= LIMIT_EXACT
                or not room_for("packing")
            ):
                if prune and step == 0 and current[1:] not in checked_roots:
                    # A guard-skipped first visit cannot establish an empty root.
                    all_roots_empty = False
                break
            seen.add(current)
            started = elapsed()
            call: dict[str, Any] = dict(
                phase="pass2",
                operator=mode,
                mode=mode,
                chain_id=chain_id,
                step=step,
                incumbent_ms=incumbent.genotype.ms,
                incumbent_os=incumbent.genotype.os,
                incumbent_starts=incumbent.schedule.starts,
                incumbent_objectives=incumbent.evaluation.objectives,
                started_s=started,
                proposal_finished_s=started,
                finished_s=started,
                raw_moves=0,
                tariff_outside=0,
                proxy_scored=0,
                generated=0,
                construction_attempts=0,
                candidates=[],
                next_winner=None,
            )
            audit["calls"].append(call)
            counts["calls"] += 1
            view = ResourceView(problem, incumbent.genotype, incumbent.schedule)
            moves = packing_moves(problem, incumbent.genotype, incumbent.schedule, resources=view)
            legal = [m for m in moves if m[1] + problem.profile(m[0]).duration <= tariff_end]
            call.update(
                raw_moves=len(moves),
                tariff_outside=len(moves) - len(legal),
                construction_attempts=len(moves),
            )
            counts["construction_attempts"] += len(moves)
            counts["tariff_outside"] += len(moves) - len(legal)
            finished = timing("packing", started)
            call["proposal_finished_s"] = call["finished_s"] = finished
            if dedup_terminal_sources:
                if not legal:
                    empty_physical.add(current[1:])
                if step == 0:
                    checked_roots.add(current[1:])
                    all_roots_empty = all_roots_empty and not moves
                    if prune and all_roots_empty and len(checked_roots) >= ZERO_RAW_ROOT_LIMIT:
                        early_prune = True
                        break
            if not legal or not room_for("proxy"):
                break
            mark = elapsed()
            pool = _proxy_pool(legal)
            proxy = PackingBillProxy(problem, incumbent)
            scores = {}
            for op, t, _, _ in pool:
                if not room_for("proxy_score"):
                    break
                one = elapsed()
                scores[op, t] = -proxy.score(op, t)
                timing("proxy_score", one)
            call["proxy_scored"] = len(scores)
            shortlist = _shortlist(
                mode, legal, [r for r in pool if (r[0], r[1]) in scores], scores
            )[: LIMIT_EXACT - chain_exact]
            finished = timing("proxy", mark)
            call.update(generated=len(shortlist), proposal_finished_s=finished, finished_s=finished)
            counts["generated"] += len(shortlist)
            eligible = []
            for op, t, _, _ in shortlist:
                if not room_for("exact"):
                    break
                exact_start = elapsed()
                schedule = move(
                    problem, incumbent.genotype, incumbent.schedule, op, t, resources=view
                )
                if schedule is None:
                    raise AssertionError("A7 emitted an illegal shortlist move")
                proposal = Proposal(incumbent.genotype, schedule, (op,))
                score = evaluate(problem, incumbent.genotype, check_timing(incumbent, proposal))
                exact_done = timing("exact", exact_start)
                row: dict[str, Any] = dict(
                    op=op,
                    new_start=t,
                    selected=(op,),
                    starts=schedule.starts,
                    feasible=score.feasible,
                    exact_started_s=exact_start,
                    exact_finished_s=exact_done,
                    outcome="infeasible",
                )
                call["candidates"].append(row)
                counts["exact_checks"] += 1
                chain_exact += 1
                if score.feasible:
                    row.update(flow=score.flow, bill=score.bill, tou=score.tou, demand=score.demand)
                    counts["feasible_exact"] += 1
                if exact_done >= deadline:
                    row["outcome"] = deadline_label(exact_done)
                    break
                if not score.feasible:
                    continue
                point = Candidate(incumbent.genotype, schedule, score, "terminal:" + mode)
                staged = copy(archive)
                staged.members = list(archive.members)
                insert = staged.consider(point)
                front = None
                if insert:
                    if not room_for("refresh"):
                        row["outcome"] = "pass2_guard"
                        break
                    old = point
                    point = refresh(point)
                    staged.members[staged.members.index(old)] = point
                    row.update(
                        resource_wait=point.schedule.resource_wait,
                        intentional_wait=point.schedule.intentional_wait,
                    )
                    front = local_front([c.evaluation.objectives for c in staged.members])
                committed = elapsed()
                if committed >= deadline:
                    row["outcome"] = deadline_label(committed)
                    break
                archive = staged
                row.update(completed_s=committed, outcome="inserted" if insert else "rejected")
                counts["archive_attempts"] += 1
                if insert:
                    counts["archive_insertions"] += 1
                    updates.append(
                        dict(elapsed_s=committed, front=front, archive_attempts=archive.attempts)
                    )
                if score.bill < incumbent.evaluation.bill - TOL.cost:
                    eligible.append(
                        (
                            _choice(mode, incumbent, point, op, t),
                            len(call["candidates"]) - 1,
                            point,
                            insert,
                        )
                    )
            call["finished_s"] = elapsed()
            if not eligible:
                break
            _, winner, point, inserted = min(eligible, key=lambda entry: entry[0])
            if not inserted:
                if not room_for("refresh"):
                    break
                point = refresh(point)
            finished = elapsed()
            call["finished_s"] = finished
            if finished >= deadline:
                break
            call["next_winner"] = winner
            call["next_winner_s"] = finished
            incumbent = point
        if early_prune:
            break
    end = elapsed() if entered else began
    audit.update(
        counts=dict(counts),
        finished_s=end,
        pass2_end_s=end,
        pass2_elapsed_s=end - began,
        pass2_overrun_s=max(0.0, end - deadline) if entered else 0.0,
        pass1_overrun_s=max(0.0, began - cutoff),
        reclaim_budget_left_s=max(0.0, cutoff - end),
        pass2_work_s=dict(spent),
    )
    if dedup_terminal_sources:
        audit["pass2_checked_roots"] = len(checked_roots)
        if early_prune:
            audit["pass2_early_prune"] = "zero_raw_moves"
    return archive
