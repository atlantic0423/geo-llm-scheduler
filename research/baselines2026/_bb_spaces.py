"""TOU block packing and timing branch-and-bound adapted from Benedikt et al."""

from __future__ import annotations

from math import ceil
from typing import Any

from geo_llm_scheduler.domain.models import Candidate, Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import power_segments, regional_windows
from geo_llm_scheduler.scheduling.timing import legal_bounds, move
from research.baselines2026._baseline_common import ExactRun, Genome

_PACK_SIZE = 4
_MAX_NODES = 1024


def _region_bill(run: ExactRun, g: Genotype, s: Schedule, region: int) -> float:
    p = run.problem
    r = p.regions[region]
    intervals = power_segments(p, g, s, region)
    horizon = s.horizon(p)
    tou = sum(
        power * max(0.0, min(b, t.end) - max(a, t.start)) * t.price / 3600
        for a, b, power in intervals
        for t in r.tariffs
        if t.start < b and t.end > a
    )
    return tou + r.demand_rate * max(regional_windows(intervals, horizon), default=0.0)


def _slots(run: ExactRun, anchor: Candidate, op: int, region: int) -> tuple[float, ...]:
    p, g, s = run.problem, anchor.genotype, anchor.schedule
    lower, upper = legal_bounds(p, g, s, op)
    duration = p.profile(op).duration
    horizon = s.horizon(p)
    events = {t.start for t in p.regions[region].tariffs if t.start <= upper + duration}
    events.update(
        900.0 * k
        for k in range(ceil(horizon / 900.0) + 1)
        if lower <= 900.0 * k <= upper + duration
    )
    m = g.ms[op]
    events.update(
        t
        for i in range(p.operation_count)
        if g.ms[i] == m
        for t in (s.starts[i], s.end(p, i))
        if lower <= t <= upper + duration
    )
    starts = {lower, upper, s.starts[op]} | events | {e - duration for e in events}
    return tuple(sorted(x for x in starts if lower <= x <= upper))


def _block(run: ExactRun, anchor: Candidate, region: int, ops: list[int]) -> Candidate:
    g, schedule = anchor.genotype, anchor.schedule
    masked = list(schedule.starts)
    choices = {}
    for op in ops:
        choices[op] = _slots(run, anchor, op, region)
        masked[op] = -1.0
    pending = sorted(ops, key=lambda o: len(choices[o]))
    partial = Schedule(tuple(masked))
    fixed_bill = anchor.evaluation.bill - _region_bill(run, g, schedule, region)
    best = anchor
    visited = 0

    def branches(node: Schedule, op: int) -> list[tuple[float, Schedule]]:
        options = []
        for start in choices[op]:
            run.ensure_time()
            placed = move(run.problem, g, node, op, start)
            if placed is not None:
                options.append((fixed_bill + _region_bill(run, g, placed, region), placed))
        return sorted(options, key=lambda child: child[0])

    def greedy(node: Schedule) -> Candidate | None:
        for op in pending:
            options = branches(node, op)
            if not options:
                return None
            node = options[0][1]
        run.stats["pack_completions"] += 1
        return run.evaluate_timing(g, node, "bb_spaces:greedy_pack")

    def visit(node: Schedule, depth: int) -> None:
        nonlocal visited, best
        run.ensure_time()
        if visited >= _MAX_NODES:
            return
        visited += 1
        run.stats["nodes"] += 1
        if depth == len(pending):
            child = run.evaluate_timing(g, node, "bb_spaces:leaf")
            if child.evaluation.bill < best.evaluation.bill:
                best = child
            return
        for lower_bound, placed in branches(node, pending[depth]):
            if lower_bound > best.evaluation.bill + 1e-8:
                run.stats["bound_prunes"] += 1
                break
            visit(placed, depth + 1)

    heuristic = greedy(partial)
    if heuristic is not None and heuristic.evaluation.bill < best.evaluation.bill:
        best = heuristic
    visit(partial, 0)
    return best


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Pack feasible starts into an event-defined neighborhood, with an admissible bill bound."""
    anchor = run.initial[0] if run.initial else run.evaluate(run.random_genome(), "bb_spaces:init")
    run.init_seconds = run.clock() - run.started
    roots = run.initial[:5] or [anchor] * 5
    f0, b0 = (max(v, 1e-9) for v in anchor.evaluation.objectives)
    p = run.problem
    n = len(p.jobs)
    while run.running():
        index = run.steps % len(roots)
        weight = index / (len(roots) - 1)
        base = roots[index]
        ms, order = list(base.genotype.ms), list(base.genotype.os)
        if run.steps % 8 == 0:
            genome = run.random_genome()
        else:
            job = run.random.randrange(n)
            ms[2 * job : 2 * job + 2] = run.random.choice(run.legal[job])
            i, j = run.random.sample(range(2 * n), 2)
            order[i], order[j] = order[j], order[i]
            genome = Genome(Genotype(tuple(ms), tuple(order)), (0.0,) * n)
        trial = run.evaluate(genome, "bb_spaces:structural_root")
        region = p.instances[trial.genotype.ms[2 * run.random.randrange(n)]].region
        options = [
            op
            for op in range(0, 2 * n, 2)
            if p.instances[trial.genotype.ms[op]].region == region
            and legal_bounds(p, trial.genotype, trial.schedule, op)[1]
            > legal_bounds(p, trial.genotype, trial.schedule, op)[0] + 1e-9
        ]
        if options:
            trial = _block(
                run, trial, region, run.random.sample(options, min(len(options), _PACK_SIZE))
            )
        if (
            weight * (trial.evaluation.flow - base.evaluation.flow) / f0
            + (1 - weight) * (trial.evaluation.bill - base.evaluation.bill) / b0
            < 0
        ):
            roots[index] = trial
        run.steps += 1
    diagnostics.update(max_pack=_PACK_SIZE, max_nodes_per_pack=_MAX_NODES)
