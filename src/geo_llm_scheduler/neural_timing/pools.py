"""Deterministic independent skeleton sources for preparation and Dev evaluation."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.initial_bill_benchmark import traced_original
from geo_llm_scheduler.experiments.initial_bill_mixture import retain_original
from geo_llm_scheduler.moead.variation import paths
from geo_llm_scheduler.neural_timing.actions import FLOW_WEIGHTS
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.rule_curve import rule_curve
from geo_llm_scheduler.scheduling.ssgs import decode

MS = tuple[int, ...]


@dataclass(frozen=True)
class PoolEntry:
    """One immutable MS and its preparation-only provenance."""

    ms: MS
    source: str
    step: int | None = None


def legal_paths(problem: ProblemInstance) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Enumerate all eligible same-region machine routes once per problem."""
    return tuple(tuple(paths(problem, i)) for i in range(len(problem.jobs)))


def random_ms(
    problem: ProblemInstance,
    routes: tuple[tuple[tuple[int, int], ...], ...],
    rng: random.Random,
    *,
    by_region: bool,
) -> MS:
    """Draw a uniform route or choose a region uniformly before a route."""
    out: list[int] = []
    for options in routes:
        if by_region:
            grouped: dict[int, list[tuple[int, int]]] = {}
            for pair in options:
                grouped.setdefault(problem.instances[pair[0]].region, []).append(pair)
            options = tuple(rng.choice(list(grouped.values())))
        out.extend(rng.choice(options))
    return tuple(out)


def _bill4_ms(
    problem: ProblemInstance,
    engine: BatchEngine,
    rng: random.Random,
    slot: int,
    *,
    before_trial: Callable[[], None] | None = None,
    on_exact: Callable[[], None] | None = None,
) -> MS:
    weight = (0.0, 0.1, 0.25, 0.5)[slot % 4]
    pool = []
    seen = set()
    for _ in range(100):
        if before_trial is not None:
            before_trial()
        genotype = engine.guide_bill(rng, weight)
        if genotype in seen:
            continue
        seen.add(genotype)
        result = evaluate(problem, genotype, decode(problem, genotype))
        if on_exact is not None:
            on_exact()
        if not result.feasible:
            raise AssertionError("BILL4 trial failed exact feasibility")
        pool.append((result.flow, result.bill, genotype))
        if len(pool) == 4:
            break
    if len(pool) != 4:
        raise RuntimeError("Could not form an exact four-trial BILL4 tournament")
    fs, bs = tuple(x[0] for x in pool), tuple(x[1] for x in pool)

    def key(row):
        flow, bill, g = row
        return (
            (1 - weight) * (bill - min(bs)) / (max(bs) - min(bs) or 1)
            + weight * (flow - min(fs)) / (max(fs) - min(fs) or 1),
            g.ms,
            g.os,
        )

    return min(pool, key=key)[2].ms


def skeleton_pool(
    problem: ProblemInstance,
    seed: int,
    *,
    dev: bool = False,
) -> list[PoolEntry]:
    """Build declared distinct random, four-trial BILL4, and rule-search snapshots."""
    rng = random.Random(seed)
    routes = legal_paths(problem)
    engine = BatchEngine(problem)
    pool: list[PoolEntry] = []
    seen: set[MS] = set()

    def add(ms: MS, source: str, stage: int | None = None) -> None:
        if ms in seen:
            raise ValueError("Duplicate exported MS")
        group = engine.build_witnesses(ms)
        best = group.fastest
        if best is None:
            raise RuntimeError("Legal MS has no native feasibility witness")
        pool.append(PoolEntry(ms, source, stage))
        seen.add(ms)

    for slot in range(16 if dev else 2):
        for attempt in range(100):
            trial = random_ms(problem, routes, rng, by_region=bool(slot % 2))
            if trial not in seen:
                add(trial, "random_region" if slot % 2 else "random_pair")
                break
        else:
            raise RuntimeError("Random MS pool exhausted")
    retained: list[MS] = []
    for slot in range(8 if dev else 2):
        for attempt in range(2):
            trial = _bill4_ms(problem, engine, rng, slot)
            if trial not in seen:
                add(trial, "bill4")
                break
        else:
            if not retained:
                config = Config(seed=rng.getrandbits(32))
                retained = [
                    c.genotype.ms for c in retain_original(traced_original(problem, config), 10)
                ]
            spare = next((ms for ms in retained if ms not in seen), None)
            if spare is None:
                raise RuntimeError("BILL4 initializer exhausted all unique MS")
            add(spare, "bill4_retained")
    return rule_snapshots(problem, seed, pool, dev=dev)


def rule_snapshots(
    problem: ProblemInstance,
    seed: int,
    prefix: list[PoolEntry],
    *,
    dev: bool = False,
) -> list[PoolEntry]:
    """Extend already frozen random/BILL4 skeletons using a dedicated rule-evolution stream."""
    rng = random.Random(seed ^ 0x12907EB05C97)
    routes = legal_paths(problem)
    engine = BatchEngine(problem)
    pool = list(prefix)
    seen = {p.ms for p in pool}
    # Select by predeclared directions over complete rule curves, then perturb
    # parent MS. Log predeclared proposal snapshots, independently of wins.
    bank: list[tuple[MS, np.ndarray]] = []
    explored = set(seen)

    def points(ms: MS) -> np.ndarray:
        group = engine.extract_est_features(ms)
        res = rule_curve(engine, group)
        return np.column_stack((res["flows"], res["bills"]))

    for i in (0, len(pool) - 1):
        bank.append((pool[i].ms, points(pool[i].ms)))
    steps = 10 if dev else 6
    snapshots = set(range(2, 10)) if dev else {2, 5}
    active = [i for i, v in enumerate(routes) if len(v) > 1]
    for step in range(1, steps + 1):
        weight = float(FLOW_WEIGHTS[(step * 7) % len(FLOW_WEIGHTS)])
        stack = np.concatenate([vals for _, vals in bank])
        lo = stack.min(axis=0)
        span = np.maximum(1e-12, stack.max(axis=0) - lo)
        metric = np.array([weight, 1 - weight])
        parent = min(bank, key=lambda item: float((((item[1] - lo) / span) @ metric).min()))[0]
        for _ in range(100):
            edited = list(parent)
            i = rng.choice(active)
            edited[2 * i : 2 * i + 2] = rng.choice(routes[i])
            trial = tuple(edited)
            if trial not in explored:
                break
        else:
            raise RuntimeError("Rule search neighborhood exhausted")
        explored.add(trial)
        bank.append((trial, points(trial)))
        if len(bank) > 5:
            bank.sort(key=lambda item: float((((item[1] - lo) / span) @ metric).min()))
            bank.pop()
        if step in snapshots:
            pool.append(PoolEntry(trial, "rule_mid", step))
    return pool
