"""Replays, exact budget boundaries and independent Order B verdicts."""

import random
from dataclasses import replace
from pathlib import Path

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.domain.models import Candidate, Genotype, Tariff
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing import order_b_os
from geo_llm_scheduler.neural_timing.order_b_metrics import Cell, summarize
from geo_llm_scheduler.neural_timing.order_b_os import (
    B01_PREFIXES,
    L1,
    OrderAudit,
    OrderEngine,
    a7_probe,
    a7_probe_efficient,
    cutoff_bills,
    explore,
    machine_lb,
    rule_witnesses,
    static_balanced,
    static_coloc_balanced,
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


@pytest.mark.parametrize("case", ("F04_50", "F04_100", "F08_100", "F08_200"))
def test_colocation_load_ceiling_on_public_topologies(case: str) -> None:
    public = Path(__file__).resolve().parents[3] / "outputs/stress_bench_v2_dev_20261129/dev_30"
    p = load_instance(public / f"{case}.json")
    ref_rng = random.Random(31002)
    coloc_rng = random.Random(31002)
    reference = static_balanced(p, ref_rng)
    result = static_coloc_balanced(p, coloc_rng)
    assert ref_rng.getstate() == coloc_rng.getstate()
    assert machine_lb(p, reference) == result.reference_lb
    assert machine_lb(p, result.ms) <= 1.10 * result.reference_lb
    assert not result.fallback_to_static_v1
    routes = legal_paths(p)
    assert all(result.ms[2 * j : 2 * j + 2] in route for j, route in enumerate(routes))
    splits = sum(result.ms[i] != result.ms[i + 1] for i in range(0, len(result.ms), 2))
    if case.startswith("F08"):
        assert splits == 0
    else:
        assert splits > 0
        assert len(set(result.ms)) > sum(gpu.phases == (0, 1) for gpu in p.instances)


def test_static_coloc_falls_back_if_recomputed_limit_is_crossed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = make_problem()
    ref = static_balanced(p, random.Random(2))
    worker = order_b_os._static_assignment

    def too_loaded(problem, jobs, *, coloc_limit=None):
        if coloc_limit is not None:
            return (0,) * problem.operation_count
        return worker(problem, jobs)

    monkeypatch.setattr(order_b_os, "_static_assignment", too_loaded)
    result = static_coloc_balanced(p, random.Random(2))
    assert result.fallback_to_static_v1 and result.ms == ref


def test_four_deep_prefixes_preserve_the_b0_prefix_and_monotonic_winners() -> None:
    p = make_problem()
    e = OrderEngine(p)
    ms = static_balanced(p, random.Random(4))
    audit = OrderAudit()
    rules, _ = rule_witnesses(e, ms, audit)
    rows = [row for row in rules.values() if row is not None]
    cap = min(r.flow for r in rows) * 1.1
    seed = 19
    old = explore(e, ms, rows, cap, random.Random(seed), audit, early=1024, full=2048)
    saved = {}

    def observe(request, actual, winner, digest):
        saved[request] = (actual, winner, digest)

    long = explore(
        e, ms, rows, cap, random.Random(seed), audit, extra_prefixes=B01_PREFIXES, on_prefix=observe
    )
    assert list(saved) == list(B01_PREFIXES)
    assert saved[1024] == (old.early_n, old.early, old.early_digest)
    assert saved[2048] == (old.completed, old.full, old.full_digest)
    assert saved[4096] == (long.early_n, long.early, long.early_digest)
    assert saved[8192] == (long.completed, long.full, long.full_digest)
    bills = [winner.bill for _, winner, _ in saved.values() if winner is not None]
    assert len(bills) == 4 and bills == sorted(bills, reverse=True)


def test_efficient_a7_prefilters_cap_and_uses_at_most_six_unique_moves() -> None:
    moves = [
        (1, 0.0, 12.0, 12.0),
        (0, 1.0, 9.0, 0.0),
        (0, 2.0, 8.0, 0.0),
        (2, 2.0, 4.0, 0.0),
        (3, 2.0, 5.0, 2.0),
        (5, 4.0, 7.0, 1.0),
        (7, 1.0, 0.0, 0.0),
        (9, 3.0, 9.0, 3.0),
        (11, 4.0, 6.0, 4.0),
    ]
    rows = order_b_os._efficient_pool([*moves, moves[0]], 100.0, 104.0)
    assert len(rows) == len(set(rows)) == 6
    assert len({row[0] for row in rows[:3]}) == 3
    assert all(row[2] > 0 and row[3] <= 4 for row in rows)
    assert rows[0] == moves[1]


def test_efficient_a7_private_chain_and_measured_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_problem()
    ms = static_balanced(p, random.Random(4))
    g = Genotype(ms, tuple(o // 2 for o in range(p.operation_count)))
    schedule = decode(p, g)
    exact = evaluate(p, g, schedule)
    source = Candidate(g, schedule, exact, "a7_fixture")
    cap = 2 * exact.flow
    tight = a7_probe_efficient(p, source, cap, seconds=0.001)
    assert tight["calls"] == tight["exact"] == 0
    result = a7_probe_efficient(p, source, cap)
    assert result["status"] == "complete"
    assert 0 < result["exact"] <= 240 and result["accepted"] <= 40 and result["seconds"] <= 3
    assert result["winner"]["flow"] <= cap
    assert source.schedule == schedule and tuple(result["winner"]["os"]) == g.os
    committed = {event["op"] for event in result["chain"]}
    assert all(
        a == b or i in committed
        for i, (a, b) in enumerate(zip(schedule.starts, result["winner"]["starts"], strict=True))
    )

    def invalid(*args, **kwargs):
        operation = args[3]
        other = (operation + 1) % p.operation_count
        times = list(schedule.starts)
        times[other] += 1
        return replace(schedule, starts=tuple(times))

    monkeypatch.setattr(order_b_os, "move", invalid)
    with pytest.raises(AssertionError, match="unselected"):
        a7_probe_efficient(p, source, cap)
