"""Independent exact replay of versioned chained A7 transactions."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import replace
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.curve_union import local_front
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, identity


def replay_a7(
    problem: ProblemInstance,
    baseline: Archive,
    ledger: dict[str, Any],
    updates: Sequence[dict[str, Any]],
) -> tuple[Archive, int]:
    """Recover the exact archive and every accepted chain step from a terminal audit."""
    if ledger["pass2_schema"] != 1:
        raise ValueError("Unsupported A7 ledger schema")
    archive = copy(baseline)
    archive.members = baseline.members.copy()
    deadline = ledger["pass2_deadline_s"]
    events = iter(updates)
    chain_id = -1
    expected: Candidate | None = None
    roots = {identity(c): c for c in baseline.members}
    expanded = set()
    count = chain_exact = step = 0
    for call in ledger["calls"]:
        if call.get("phase") != "pass2":
            continue
        g = Genotype(tuple(call["incumbent_ms"]), tuple(call["incumbent_os"]))
        s = Schedule(tuple(call["incumbent_starts"]))
        mode = call["mode"]
        key = (mode, g.ms, s.starts)
        assert key not in expanded
        expanded.add(key)
        if call["chain_id"] != chain_id:
            assert call["chain_id"] > chain_id
            chain_id = call["chain_id"]
            chain_exact = step = 0
            root = (g.ms, g.os, tuple(round(t / TOL.time) for t in s.starts))
            expected = roots[root]
        assert expected is not None and call["step"] == step < 40
        assert expected.genotype == g and expected.schedule.starts == s.starts
        assert expected.evaluation.objectives == tuple(call["incumbent_objectives"])
        assert call["started_s"] < deadline
        assert call["proxy_scored"] <= 64
        assert len(call["candidates"]) <= call["generated"] <= 6
        candidates = []
        for i, row in enumerate(call["candidates"]):
            op = row["op"]
            assert tuple(row["selected"]) == (op,) and 0 <= op < len(s.starts)
            schedule = Schedule(tuple(row["starts"]))
            assert schedule.starts[op] == row["new_start"]
            assert all(
                a == b or j == op
                for j, (a, b) in enumerate(zip(schedule.starts, s.starts, strict=True))
            )
            score = evaluate(problem, g, schedule)
            count += 1
            chain_exact += 1
            assert chain_exact <= 240 and score.feasible == row["feasible"]
            if score.feasible:
                assert (score.flow, score.bill, score.tou, score.demand) == (
                    row["flow"],
                    row["bill"],
                    row["tou"],
                    tuple(row["demand"]),
                )
            outcome = row["outcome"]
            if outcome in ("deadline", "pass2_deadline", "pass2_guard", "infeasible"):
                assert "completed_s" not in row
                if outcome in ("deadline", "pass2_deadline"):
                    assert call["finished_s"] >= deadline
                if outcome == "infeasible":
                    assert not score.feasible
                continue
            assert score.feasible and row["exact_finished_s"] <= row["completed_s"] < deadline
            point = Candidate(g, schedule, score, "terminal:" + mode)
            inserted = archive.consider(point)
            assert outcome == ("inserted" if inserted else "rejected")
            if inserted:
                updated = refresh_diagnostics(problem, g, schedule)
                assert updated.starts == schedule.starts
                assert tuple(row["resource_wait"]) == updated.resource_wait
                assert tuple(row["intentional_wait"]) == updated.intentional_wait
                index = archive.members.index(point)
                point = replace(point, schedule=updated)
                archive.members[index] = point
                event = next(events)
                assert event["elapsed_s"] == row["completed_s"]
                assert event["archive_attempts"] == archive.attempts
                assert tuple(map(tuple, event["front"])) == local_front(
                    [c.evaluation.objectives for c in archive.members]
                )
            gain = expected.evaluation.bill - score.bill
            if gain > TOL.cost:
                delta = score.flow - expected.evaluation.flow
                rank: tuple[float, ...] = (score.bill, score.flow, op, row["new_start"])
                if mode == "active_pack_chain_eff":
                    rank = (int(delta > TOL.time), -gain / max(1.0, delta), *rank)
                candidates.append((rank, i, point))
        winner = call["next_winner"]
        expected = None
        if winner is not None:
            _, i, expected = min(candidates, key=lambda entry: entry[0])
            assert winner == i and call["next_winner_s"] < deadline
        step += 1
    assert next(events, None) is None
    return archive, count
