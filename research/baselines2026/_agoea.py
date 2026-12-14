"""Dual-granularity sparse-mask evolution adapted from Wang et al. (TEVC 2026)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geo_llm_scheduler.experiments.trans_common import Array, Individual, ga
from research.baselines2026._baseline_common import ExactRun, GuardedKeys, select_indices

BoolArray = NDArray[np.bool_]
_SIZE = 100
_MONITOR = 10


@dataclass
class _Member:
    code: Array
    mask: BoolArray
    exact: Individual


@dataclass
class _Group:
    members: list[_Member]
    guide: Array
    core: BoolArray
    profitable: BoolArray


def _eval(keys: GuardedKeys, anchor: Array, code: Array, mask: BoolArray) -> _Member:
    return _Member(code, mask, keys.evaluate(np.where(mask, code, anchor)))


def _native_keep(group: _Group, pool: list[_Member], locked: BoolArray) -> None:
    raw = np.asarray([m.exact.candidate.evaluation.objectives for m in pool])
    adjusted = raw * (1 + np.asarray([np.count_nonzero(m.mask & locked) for m in pool])[:, None])
    _, unique = np.unique(adjusted, axis=0, return_index=True)
    keep, ranks, _ = select_indices(adjusted[unique], min(_SIZE, len(unique)))
    group.members = [pool[int(unique[i])] for i in keep]
    masks = np.asarray([m.mask for i, m in zip(keep, group.members, strict=True) if ranks[i] == 0])
    strengths = masks.sum(axis=1)
    scores = (masks * strengths[:, None]).mean(axis=0) / max(1, int(strengths.max(initial=0)))
    group.guide = 0.5 * group.guide + 0.5 * (1 - scores)


def _two_way(run: ExactRun, weights: Array, options: NDArray[np.int64]) -> int:
    left, right = run.rng.choice(options, size=2, replace=True)
    return int(left if weights[left] <= weights[right] else right)


def _new_group(
    run: ExactRun,
    keys: GuardedKeys,
    anchor: Array,
    locked: BoolArray,
    guide: Array,
) -> _Group:
    population = []
    options = np.flatnonzero(~locked)
    count = np.zeros(len(anchor))
    for code in run.rng.random((_SIZE, len(anchor))):
        mask = np.zeros(len(anchor), dtype=bool)
        if len(options):
            locus = _two_way(run, guide + count, options)
            mask[locus] = True
            count[locus] += 1
        population.append(_eval(keys, anchor, code, mask))
    return _Group(population, count * 0, locked & False, locked & False)


def _fine(
    run: ExactRun,
    keys: GuardedKeys,
    anchor: Array,
    group: _Group,
) -> None:
    tally = np.zeros_like(anchor)
    tried = np.zeros_like(anchor)
    distance = np.asarray([np.count_nonzero(m.mask != group.core) for m in group.members])
    low, high = float(distance.min()), float(distance.max())
    for _ in range(8):
        cut = 0.5 * (low + high)
        first, second = distance[distance <= cut], distance[distance > cut]
        if first.size and second.size:
            low, high = float(first.mean()), float(second.mean())
    for member, label in zip(group.members, distance, strict=True):
        enabled = member.mask & (group.core if label <= (low + high) / 2 else ~group.core)
        candidates = np.flatnonzero(enabled)
        if not len(candidates):
            continue
        locus = _two_way(run, tried, candidates)
        altered = member.mask.copy()
        altered[locus] = False
        test = _eval(keys, anchor, member.code, altered)
        old = np.asarray(member.exact.candidate.evaluation.objectives)
        new = np.asarray(test.exact.candidate.evaluation.objectives)
        loss = bool(np.all(old <= new) and np.any(old < new))
        gain = bool(np.all(new <= old) and np.any(new < old))
        tally[locus] += 1.0 if loss else -1.0 if gain else 0.5
        tried[locus] += 1
        run.stats["mask_probes"] += 1
    group.core = group.core & (tally >= 0)
    group.profitable = (~group.core) & (tally > 0)
    run.stats["fine_group_updates"] += 1


def _breed(
    run: ExactRun,
    keys: GuardedKeys,
    anchor: Array,
    group: _Group,
    locked: BoolArray,
) -> None:
    pool = group.members
    exact = np.asarray([m.exact.candidate.evaluation.objectives for m in pool])
    _, ranks, crowd = select_indices(exact, len(pool))

    def choose() -> _Member:
        a, b = run.rng.integers(0, len(pool), size=2)
        return pool[min((int(a), int(b)), key=lambda j: (ranks[j], -crowd[j]))]

    children = []
    active = ~(group.core | locked)
    for i in range(_SIZE):
        a, b = choose(), choose()
        mask = a.mask.copy()
        remove = run.random.random() < 0.5
        difference = (a.mask & ~b.mask) if remove else (~a.mask & b.mask)
        subset = np.flatnonzero(active & difference)
        if len(subset):
            index = _two_way(run, -group.guide if remove else group.guide, subset)
            mask[index] = not remove
        if i >= _SIZE // 2 and np.any(group.profitable & active & ~mask):
            locus = _two_way(run, group.guide, np.flatnonzero(group.profitable & active & ~mask))
            mask[locus] = True
        else:
            remove = run.random.random() < 0.5
            candidates = np.flatnonzero(active & (mask if remove else ~mask))
            if len(candidates):
                locus = _two_way(run, -group.guide if remove else group.guide, candidates)
                mask[locus] = not remove
        mask |= group.core
        code = ga(np.asarray([a.code, b.code]), run.rng)[0]
        # Equal-count ranks form four mutation groups; one group shares a polynomial draw.
        ranked = np.argsort(code, kind="stable")
        selected = np.array_split(ranked, 4)[run.random.randrange(4)]
        if len(selected):
            draw = run.random.random()
            block = code[selected]
            if draw <= 0.5:
                delta = (2 * draw + (1 - 2 * draw) * (1 - block) ** 21) ** (1 / 21) - 1
            else:
                delta = 1 - (2 * (1 - draw) + 2 * (draw - 0.5) * block**21) ** (1 / 21)
            code[selected] = np.clip(block + delta, 0, 1)
        children.append(_eval(keys, anchor, code, mask))
    _native_keep(group, [*pool, *children], locked)
    run.stats["mask_generations"] += 1


def search(run: ExactRun, seed: int, diagnostics: dict[str, Any]) -> None:
    """Monitor sparse mask stability, split competing subpopulations and refine groups."""
    keys = GuardedKeys(run, seed)
    locked = np.zeros(keys.dimensions, dtype=bool)
    if run.initial:
        shared = keys._initial_keys(_SIZE)
        anchor = shared[0].genes.copy()
        members = [_Member(ind.genes, ind.genes != anchor, ind) for ind in shared]
        groups = [_Group(members, np.zeros_like(anchor), locked.copy(), locked.copy())]
    else:
        anchor = run.rng.random(keys.dimensions)
        groups = [_new_group(run, keys, anchor, locked, np.zeros_like(anchor))]
    run.init_seconds = run.clock() - run.started
    history: deque[BoolArray] = deque(maxlen=5)
    age = 0
    free = True
    try:
        while run.running():
            if free:
                group = groups[-1]
                _breed(run, keys, anchor, group, locked)
                age += 1
                if age % _MONITOR == 0 and age >= max(10, int(0.1 * keys.dimensions)):
                    history.append(np.asarray([m.mask for m in group.members]).mean(axis=0) >= 0.5)
                    run.stats["monitor_checks"] += 1
                    if len(history) >= 2:
                        group.core = history[-1] & history[-2] & ~locked
                    if len(history) >= 3 and all(
                        np.array_equal(r, history[-1]) for r in list(history)[-3:]
                    ):
                        _fine(run, keys, anchor, group)
                    stable = len(history) == 5 and all(
                        np.array_equal(r, history[-1]) for r in history
                    )
                    if age >= int(0.9 * keys.dimensions) or (
                        stable and age >= int(0.45 * keys.dimensions)
                    ):
                        distinct = np.count_nonzero(group.core & ~locked) > 0
                        if len(groups) >= 2 and not distinct:
                            groups.pop()
                            free = False
                        elif distinct and np.count_nonzero(~(locked | group.core)) > 0:
                            locked |= group.core
                            counts = sum((1 - g.guide for g in groups), start=np.zeros_like(anchor))
                            groups.append(_new_group(run, keys, anchor, locked, counts))
                            run.stats["subpopulations_created"] += 1
                            age = 0
                            history.clear()
                        else:
                            free = False
            else:
                for group in groups:
                    _breed(run, keys, anchor, group, locked & ~group.core)
                    if run.steps % (3 * _MONITOR) == 0:
                        _fine(run, keys, anchor, group)
            run.steps += 1
    finally:
        diagnostics.update(
            native_populations=len(groups),
            population_size=_SIZE,
            locked_dimensions=int(np.count_nonzero(locked)),
        )
