"""Replays, exact budget boundaries and independent Order B verdicts."""

import random
from dataclasses import replace

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.domain.models import Candidate, Genotype, Tariff
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.order_b_metrics import Cell, summarize
from geo_llm_scheduler.neural_timing.order_b_os import (
    L1,
    OrderAudit,
    OrderEngine,
    a7_probe,
    cutoff_bills,
    explore,
    rule_witnesses,
    static_balanced,
)
from geo_llm_scheduler.neural_timing.pools import legal_paths
from geo_llm_scheduler.operators.base import Proposal, ProposalBatch
from geo_llm_scheduler.scheduling.ssgs import decode


def test_rule_orders_replay_and_batch_workers_are_bitwise_equal() -> None:
    problem = make_problem()
    engine = OrderEngine(problem)
    ms = static_balanced(problem, random.Random(34))
    assert ms == static_balanced(problem, random.Random(34))
    assert all(ms[2 * j : 2 * j + 2] in route for j, route in enumerate(legal_paths(problem)))
    audit = OrderAudit()
    rules, _ = rule_witnesses(engine, ms, audit)
    assert all(rules[key] is not None for key in L1)
    assert audit.exact == audit.replay >= len(L1)
    assert audit.maximum == 0.0
    orders = [row.order for row in rules.values() if row is not None]
    assert engine.score(ms, orders, workers=1, starts=True) == engine.score(
        ms, orders, workers=2, starts=True
    )
    for name, row in rules.items():
        if name.startswith("window"):
            assert row is not None
            limit = int(name.split("_")[1])
            opened = peak = 0
            for op in row.order:
                opened += 1 if op % 2 == 0 else -1
                peak = max(opened, peak)
            assert opened == 0 and peak <= limit


def test_order_binding_rejects_malformed_priorities_and_horizon_overflow() -> None:
    problem = make_problem()
    engine = OrderEngine(problem)
    n = problem.operation_count
    ms = static_balanced(problem, random.Random(23))
    with pytest.raises(ValueError, match="permutations"):
        engine.score(ms, [(1, 0, *range(2, n))])
    with pytest.raises(ValueError, match="permutations"):
        engine.score(ms, [(0, 0, *range(2, n))])
    with pytest.raises(ValueError, match="indices"):
        engine.score(ms, [(n, *range(1, n))])
    with pytest.raises(ValueError, match="operation orders"):
        engine.score(ms, [tuple(range(n - 2))])
    for value in (float("nan"), float("inf"), -float("inf")):
        assert engine.priority(ms, 0.5, bias=[value] * n) is None
    narrow = replace(
        problem,
        regions=tuple(
            replace(region, tariffs=(Tariff(0.0, 100.0, 1.0),)) for region in problem.regions
        ),
    )
    tight = OrderEngine(narrow)
    assert tight.score(ms, [tuple(range(n))], starts=True) == [None]
    assert tight.priority(ms, 0.5) is None


def test_strict_e1_prefix_slices_a_batch_and_lane_b_requires_a_bridge() -> None:
    p = make_problem()
    e = OrderEngine(p)
    ms = static_balanced(p, random.Random(4))
    audit = OrderAudit()
    rules, _ = rule_witnesses(e, ms, audit)
    seeds = [row for row in rules.values() if row is not None]
    cap = min(r.flow for r in seeds) * 1.1
    first = explore(e, ms, seeds, cap, random.Random(19), audit, early=33, full=33)
    combined = explore(e, ms, seeds, cap, random.Random(19), audit, early=33, full=147)
    assert first.completed == combined.early_n == 33
    assert first.full == combined.early
    assert first.full_digest == combined.early_digest != combined.full_digest
    assert combined.completed == combined.lane_a + combined.lane_b == 147
    impossible = explore(e, ms, seeds, 1.0, random.Random(19), audit, early=33, full=147)
    assert impossible.early is impossible.full is None
    assert impossible.lane_b == 0 < impossible.lane_b_skipped_no_bridge_state
    assert impossible.completed == impossible.lane_a == 147


def _cell(
    case: str,
    source: str,
    l0: float | None,
    early: float | None,
    full: float | None,
    rules: float | None,
) -> Cell:
    return Cell(
        case, source, 1.05, l0, dict.fromkeys(L1, rules), dict.fromkeys(L1, 0.5), early, full
    )


def test_lofo_keeps_missing_zero_and_rescue_convergence_distinct() -> None:
    cells = [
        _cell("F01_50", "v2_frozen", 10.0, 9.0, 9.0, None),
        _cell("F02_50", "v2_frozen", None, 8.0, 8.0, 8.0),
    ]
    m = summarize(cells, {})
    assert m["lofo"]["saving_coverage"] == 0.0
    assert m["lofo"]["l1_infeasible_on_P_count"] == 1
    assert m["lofo"]["feasibility_coverage"] == 1.0
    assert m["fallback"]["l1_infeasible_on_P_count"] == 0
    rescue = summarize([replace(cells[0], early=None, full=None), cells[1]], {})
    assert rescue["lofo"]["saving_coverage"] is None
    assert rescue["convergence"] == "RESCUE_CONVERGED"
    late = summarize([replace(cells[0], early=None, full=None), replace(cells[1], early=None)], {})
    assert late["convergence"] == "RESCUE_UNCONVERGED"
    assert late["OS_VERDICT"] == "BUDGET_UNCONVERGED"


def test_supply_gate_can_trigger_without_os_headroom() -> None:
    refs = {"F08_100": (10.0, 9.8), "F08_200": (20.0, 19.6)}
    cells = [_cell("F01_50", "v2_frozen", 3.0, 3.0, 3.0, 3.0)]
    for case, (v2, base) in refs.items():
        cells.extend(
            [
                _cell(case, "v2_frozen", v2, v2, v2, v2),
                _cell(case, "static_balanced", base, base, base, base),
            ]
        )
    cases = summarize(cells, refs)
    assert cases["OS_VERDICT"] == "NO_OS_HEADROOM"
    assert cases["SKELETON_SUPPLY_VERDICT"] == "TRIGGER_B1B_SUPPLY"
    assert cases["convergence"] == "NA"
    assert cases["lofo"]["saving_coverage"] is cases["lofo"]["feasibility_coverage"] is None


def test_a7_private_source_and_unchanged_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_problem()
    ms = static_balanced(p, random.Random(4))
    order = tuple(o // 2 for o in range(p.operation_count))
    g = Genotype(ms, order)
    schedule = decode(p, g)
    exact = evaluate(p, g, schedule)
    source = Candidate(g, schedule, exact, "fixture")
    initial = source.schedule.starts
    tight = a7_probe(p, source, 2 * exact.flow, random.Random(21), chain=True, seconds=0.001)
    assert tight["calls"] == tight["exact"] == 0
    once = a7_probe(p, source, 2 * exact.flow, random.Random(21), chain=False)
    chain = a7_probe(p, source, 2 * exact.flow, random.Random(21), chain=True)
    assert once["calls"] == 1 and once["exact"] <= 3
    assert chain["accepted"] <= 40 and chain["exact"] <= 240
    assert source.schedule.starts == initial
    bill = cutoff_bills(once["events"])["3.00"]
    assert bill is not None and bill <= exact.bill
    assert chain["archive_insertions"] >= chain["accepted"]

    def invalid(*_args: object) -> ProposalBatch:
        changed = replace(schedule, starts=(schedule.starts[0] + 1.0, *schedule.starts[1:]))
        return ProposalBatch([Proposal(g, changed, (1,))], attempts=1)

    monkeypatch.setattr("geo_llm_scheduler.operators.active_pack.ActivePack.propose", invalid)
    with pytest.raises(AssertionError, match="unselected"):
        a7_probe(p, source, 2 * exact.flow, random.Random(21), chain=True)
