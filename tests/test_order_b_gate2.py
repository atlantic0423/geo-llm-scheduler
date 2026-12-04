"""Regression tests for the isolated OS cost gate and witness handoff."""

import random
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.neural_timing.order_b_os import (
    OrderAudit,
    OrderEngine,
    OrderImprovement,
    explore,
    rule_witnesses,
    static_balanced,
)


def test_edit_and_batch_observers_preserve_the_search_prefix() -> None:
    problem = make_problem()
    engine = OrderEngine(problem)
    ms = static_balanced(problem, random.Random(4))
    audit = OrderAudit()
    rules, _ = rule_witnesses(engine, ms, audit)
    rows = [row for row in rules.values() if row is not None]
    cap = min(row.flow for row in rows) * 1.1
    events: list[OrderImprovement] = []
    batches: list[int] = []
    observed = explore(
        engine,
        ms,
        rows,
        cap,
        random.Random(19),
        audit,
        early=33,
        full=147,
        on_improvement=events.append,
        on_scored=batches.append,
    )
    control = explore(engine, ms, rows, cap, random.Random(19), audit, early=33, full=147)
    assert observed == control
    assert batches == sorted(set(batches)) and 33 in batches and batches[-1] == 147
    assert events and [event.step for event in events] == sorted({event.step for event in events})
    for event in events:
        assert event.parent.order != event.winner.order
        assert event.edit in {
            "insert",
            "swap_same_machine",
            *(f"move_block_{n}" for n in range(1, 7)),
        }
        assert event.winner.flow <= cap and event.lane in {"A", "B"}
        audit.certify(engine, ms, event.winner)
    assert events[-1].winner == observed.full


def test_non_est_handoff_provides_the_actual_zero_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    handoff = import_module("order_b_gate2_handoff")
    run2 = pytest.importorskip("geo_llm_scheduler.neural_timing.run2")
    actions = import_module("geo_llm_scheduler.neural_timing.actions")
    problem = make_problem()
    engine = OrderEngine(problem)
    ms = static_balanced(problem, random.Random(4))
    audit = OrderAudit()
    est = engine.extract_est_features(ms)
    assert est.fastest is not None
    rules, _ = rule_witnesses(engine, ms, audit)
    row = next(
        w for w in rules.values() if w is not None and w.starts != tuple(est.fastest["starts"])
    )
    group = handoff._from_os(engine, ms, row)
    n = problem.operation_count
    batch = run2.decode(
        engine, group, actions.catalogue(group), np.zeros((1, n), dtype=int), np.zeros((1, n))
    )
    assert handoff._bits(batch["starts"][0], row.starts)
    assert (batch["flows"][0], batch["bills"][0]) == (row.flow, row.bill)
    assert not batch["fell_back"][0]


def test_gate_keeps_recoveries_out_of_the_currency_sign_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    summary = import_module("order_b_gate2_summary")
    priced = summary._effect(1.0, 1.02)
    recovery = summary._effect(1.0, None)
    assert priced["outcome"] == "win"
    assert recovery == {"saving": None, "outcome": "recovery"}
    assert not summary._pair(priced, recovery)["win_both"]
    family = summary._family_effect(
        [dict(priced, stable=True)] * 4 + [dict(recovery, stable=False)] * 2
    )
    assert family["n_sign"] == 4 and family["sign_test_p"] == 0.0625
    assert not family["passes"]
