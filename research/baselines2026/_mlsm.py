"""Regional column-pool matheuristic adapted from Laganà and Paronuzzi (EJOR 2026)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import (  # type: ignore[import-untyped]
    Bounds,
    LinearConstraint,
    OptimizeWarning,
    milp,
)

from geo_llm_scheduler.domain.models import Candidate, Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import power_segments, regional_windows
from research.baselines2026._baseline_common import ExactRun, Genome


@dataclass(frozen=True)
class _Column:
    region: int
    jobs: tuple[int, ...]
    order: tuple[int, ...]
    ms: tuple[int, ...]
    starts: tuple[float, ...]
    flow: float
    cost: float
    end: float


def _columns(run: ExactRun, candidate: Candidate, horizon: float) -> list[_Column]:
    p = run.problem
    g, s = candidate.genotype, candidate.schedule
    groups: list[list[int]] = [[] for _ in p.regions]
    for job in range(len(p.jobs)):
        groups[p.instances[g.ms[2 * job]].region].append(job)
    output = []
    for r, group in enumerate(groups):
        run.ensure_time()
        ops = tuple(op for j in group for op in (2 * j, 2 * j + 1))
        end = max((s.end(p, op) for op in ops), default=0.0)
        if end > horizon:
            continue
        by_job = set(group)
        segments = tuple(
            (a, min(b, horizon), power) for a, b, power in power_segments(p, g, s, r) if a < horizon
        )
        candidate_horizon = s.horizon(p)
        if candidate_horizon < horizon:
            idle = sum(m.idle_kw for m in p.instances if m.region == r)
            segments += ((candidate_horizon, horizon, idle),)
        region = p.regions[r]
        tou = sum(
            power * max(0.0, min(b, t.end) - max(a, t.start)) * t.price / 3600
            for a, b, power in segments
            for t in region.tariffs
            if t.start < b and t.end > a
        )
        demand = region.demand_rate * max(regional_windows(segments, horizon), default=0.0)
        output.append(
            _Column(
                r,
                tuple(group),
                tuple(j for j in g.os if j in by_job),
                tuple(g.ms[o] for o in ops),
                tuple(s.starts[o] for o in ops),
                sum(s.end(p, 2 * j + 1) - p.jobs[j].release for j in group),
                tou + demand,
                end,
            )
        )
    return output


def _master(
    run: ExactRun, columns: list[_Column], weight: float, scale: tuple[float, float]
) -> list[_Column] | None:
    n = len(run.problem.jobs)
    m = len(run.problem.regions)
    cover = np.zeros((n + m, len(columns)))
    scores = []
    for i, column in enumerate(columns):
        cover[list(column.jobs), i] = 1.0
        cover[n + column.region, i] = 1.0
        scores.append(weight * column.flow / scale[0] + (1 - weight) * column.cost / scale[1])
    run.ensure_time()
    remaining = run.deadline - run.clock()
    if remaining <= 0.002:
        return None
    run.stats["master_solves"] += 1
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected", category=RuntimeWarning
        )
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected", category=OptimizeWarning
        )
        fit = milp(
            scores,
            integrality=np.ones(len(columns)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(cover, np.ones(n + m), np.ones(n + m)),
            options={"time_limit": min(0.2, remaining - 0.001), "threads": 1, "mip_rel_gap": 0.0},
        )
    run.ensure_time()
    if fit.x is None:
        return None
    chosen = np.asarray(fit.x) > 0.5
    if not np.all(cover @ chosen == 1.0):
        return None
    run.stats["integer_incumbents"] += 1
    run.stats["optimal_masters"] += int(fit.status == 0)
    return [column for column, keep in zip(columns, chosen, strict=True) if keep]


def _combine(run: ExactRun, columns: list[_Column]) -> Candidate:
    n = len(run.problem.jobs)
    ms = [0] * (2 * n)
    starts = [0.0] * (2 * n)
    for column in columns:
        for i, j in enumerate(column.jobs):
            ms[2 * j : 2 * j + 2] = column.ms[2 * i : 2 * i + 2]
            starts[2 * j : 2 * j + 2] = column.starts[2 * i : 2 * i + 2]
    g = Genotype(tuple(ms), tuple(j for column in columns for j in column.order))
    return run.evaluate_timing(g, Schedule(tuple(starts)), "mlsm_master")


def _neighbor(run: ExactRun, candidate: Candidate, transfer: bool) -> Genome:
    g = candidate.genotype
    ms, order = list(g.ms), list(g.os)
    rng = run.random
    n = len(run.legal)
    if transfer:
        first = rng.randrange(n)
        jobs = [first]
        second = next((j for j in order[order.index(first) + 1 :] if j != first), first)
        if second != first and rng.random() < 0.5:
            jobs.append(second)
        pairs = [rng.choice(run.legal[first])]
        region = run.problem.instances[pairs[0][0]].region
        if len(jobs) == 2:
            choices = [
                pair
                for pair in run.legal[second]
                if run.problem.instances[pair[0]].region == region
            ]
            if choices:
                pairs.append(rng.choice(choices))
        for j, pair in zip(jobs, pairs):
            ms[2 * j : 2 * j + 2] = pair
        run.stats["route_transfer"] += 1
    else:
        first, second = sorted(rng.sample(range(2 * n), 2))
        order[first], order[second] = order[second], order[first]
        run.stats["route_resequence"] += 1
    waits = [0.0] * n
    waits[rng.randrange(n)] = rng.choice((0.0, 0.5, 1.0))
    return Genome(Genotype(tuple(ms), tuple(order)), tuple(waits))


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Refresh selected region columns with route transfers and local order changes."""
    root = run.initial[0] if run.initial else run.evaluate(run.random_genome(), "mlsm_restart")
    run.init_seconds = run.clock() - run.started
    f0, b0 = root.evaluation.objectives
    scale = max(f0, 1e-9), max(b0, 1e-9)
    weight = float(run.rng.random())

    def score(c: Candidate) -> float:
        f, b = c.evaluation.objectives
        return weight * f / scale[0] + (1 - weight) * b / scale[1]

    run.stats["restarts"] = 1
    retained = [root]
    while run.running():
        neighbors = [
            run.evaluate(_neighbor(run, root, bool(i % 2)), "mlsm_neighbor") for i in range(8)
        ]
        horizon = root.schedule.horizon(run.problem)
        if run.steps % 2:
            horizon = max(c.schedule.horizon(run.problem) for c in [root, *neighbors])
        columns = list(
            dict.fromkeys(
                column for c in [*retained, *neighbors] for column in _columns(run, c, horizon)
            )
        )
        chosen = _master(run, columns, weight, scale)
        run.steps += 1
        if chosen is not None:
            child = _combine(run, chosen)
            if score(child) < score(root) - 1e-12:
                root = child
                retained = [root, min(neighbors, key=score)]
                run.stats["master_improvements"] += 1
                continue
        root = run.evaluate(run.random_genome(), "mlsm_restart")
        retained = [root]
        weight = float(run.rng.random())
        run.stats["restarts"] += 1
    diagnostics["column_model"] = "binary region partition at a common accounting horizon"
