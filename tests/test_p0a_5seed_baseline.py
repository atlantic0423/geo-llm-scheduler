"""Regression checks for the strict P0a clock and dependency-aware matrix."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def p0a(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return tuple(
        importlib.import_module(name)
        for name in (
            "run_p0a_5seed_baseline",
            "dispatch_p0a_5seed_baseline",
            "audit_p0a_5seed_baseline",
        )
    )


def test_matrix_counts_and_lpt(p0a):
    runner, dispatch, _ = p0a
    jobs = dispatch.plan()
    assert len(jobs) == len({job.key for job in jobs}) == 600
    for arm in runner.KINDS:
        assert sum(job.kind == arm for job in jobs) == 150
    assert sum(j.nominal for j in jobs) == 430500
    assert 10762.5 <= dispatch.simulate(jobs, 40) < 12500
    scenario = dispatch.plan(("F01_200",), 20)
    prefix = next(j for j in scenario if j.kind == runner.PREFIX)
    tails = [j for j in scenario if j.kind in runner.ARMS[1:]]
    assert dispatch.choose(tails, set()) is None
    assert dispatch.choose(tails, {prefix.key}) == min(tails, key=lambda j: j.priority)


def test_strict_clock_and_reversible_frontier(p0a):
    runner, _, audit = p0a
    first = {"elapsed_s": 1.0, "exact": 3, "front": [(8.0, 10.0), (10.0, 8.0)]}
    second = {"elapsed_s": 2.0, "exact": 6, "front": [(7.0, 8.0)]}
    history = [first, second]
    encoded = runner.clocked_front(history, 2.01)
    assert len(encoded[-1]["drop"]) == 2
    assert audit.front_changes(encoded, 2.01)[-1] == (2.0, 6, {(7.0, 8.0)})
    with pytest.raises(ValueError, match="late"):
        runner.clocked_front(history, 2.0)
    with pytest.raises(ValueError, match="clock"):
        audit.front_changes(encoded, 2.0)
