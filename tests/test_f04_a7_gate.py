"""Boundary tests for the explicitly budgeted F04 development gate."""

from random import Random
from typing import Any

import pytest
from test_terminal_chained_a7 import Clock, source

from geo_llm_scheduler.neural_timing import terminal_a7, terminal_refine
from geo_llm_scheduler.neural_timing.terminal_a7_replay import replay_a7
from geo_llm_scheduler.operators.base import ProposalBatch


def test_explicit_a7_seconds_ignore_share_and_preserve_schema() -> None:
    problem, archive = source(45)
    clock = Clock()
    clock.now = 2
    audit: dict[str, Any] = {"calls": [], "counts": {}}
    final, events, count = terminal_refine.extend_terminal_refinement(
        problem,
        archive,
        clock,
        6,
        audit,
        budget_share=0.1,
        chained_a7_seconds=3,
    )
    assert audit["pass2_deadline_s"] == 5
    assert audit["pass2_schema"] == 1
    replay, checked = replay_a7(problem, archive, audit, events)
    assert replay.members == final.members and checked == count > 0


@pytest.mark.parametrize(("seconds", "deadline"), [(0, 2), (8, 6)])
def test_explicit_a7_respects_total_deadline(seconds: float, deadline: float) -> None:
    problem, archive = source(45)
    clock = Clock()
    clock.now = 2
    audit: dict[str, Any] = {"calls": [], "counts": {}}
    terminal_refine.extend_terminal_refinement(
        problem,
        archive,
        clock,
        6,
        audit,
        chained_a7_seconds=seconds,
    )
    assert audit["pass2_deadline_s"] == deadline
    assert audit["pass2_entered"] == (seconds > 0)


def test_pass1_resume_preserves_next_call_source_and_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, archive = source(45)
    clock = Clock()

    def tick(*args: Any) -> ProposalBatch:
        rng: Random = args[-1]
        clock.now += 0.2
        return ProposalBatch(attempts=rng.randrange(1, 100))

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("a", tick), ("b", tick), ("c", tick)))
    full_rng = Random(42)
    full, full_audit, full_events = terminal_refine.refine_archive(
        problem,
        archive,
        full_rng,
        clock,
        2,
    )
    clock.now = 0
    prefix, prefix_audit, prefix_events = terminal_refine.refine_archive(
        problem,
        archive,
        Random(42),
        clock,
        2,
        pass1_checkpoint=0.19,
    )
    assert prefix_audit["stop"] == "checkpoint"
    cursor = prefix_audit["_pass1_cursor"]
    assert cursor.next_call == 1
    tail_rng = Random(123)
    final, tail_audit, tail_events = terminal_refine.refine_archive(
        problem,
        prefix,
        tail_rng,
        clock,
        2,
        pass1_resume=cursor,
    )
    assert prefix_audit["calls"] + tail_audit["calls"] == full_audit["calls"]
    assert final.members == full.members and prefix_events + tail_events == full_events
    assert tail_rng.getstate() == full_rng.getstate()


def test_pass1_share_uses_remaining_time(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, archive = source(45)
    clock = Clock()
    clock.now = 4

    def tick(*args: Any) -> ProposalBatch:
        clock.now += 1.6
        return ProposalBatch()

    monkeypatch.setattr(terminal_refine, "_OPERATORS", (("a", tick), ("b", tick)))
    _, audit, _ = terminal_refine.refine_archive(
        problem,
        archive,
        Random(0),
        clock,
        10,
        pass1_budget_share=0.25,
    )
    assert audit["pass1_cutoff_s"] == 5.5
    assert [call["operator"] for call in audit["calls"]] == ["a"]


def test_explicit_soft_limit_gives_second_root_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, archive = source(45)
    clock = Clock()
    original = terminal_a7.packing_moves

    def slow(*args: Any, **kwargs: Any) -> Any:
        clock.now += 0.8
        return original(*args, **kwargs)

    monkeypatch.setattr(terminal_a7, "packing_moves", slow)
    audit: dict[str, Any] = {"calls": [], "counts": {}}
    _, _, _ = terminal_refine.extend_terminal_refinement(
        problem,
        archive,
        clock,
        5,
        audit,
        chained_a7_seconds=3,
    )
    assert {call["chain_id"] for call in audit["calls"]} == {0, 1}
    assert audit["pass2_deadline_s"] == 3
