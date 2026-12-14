"""Online Gaussian-process many-to-few decomposition adapted from Zhao et al."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import solve_triangular  # type: ignore[import-untyped]
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]
from scipy.special import ndtr  # type: ignore[import-untyped]
from scipy.stats import qmc  # type: ignore[import-untyped]

from geo_llm_scheduler.experiments.trans_common import Array, Individual, de, decisions, objectives
from research.baselines2026._baseline_common import ExactRun, GuardedKeys

_RAYS = 200
_BATCH = 5
_INITIAL = 32
_TRAIN_LIMIT = 128
_INNER_GENERATIONS = 50


def _kernel(a: Array, b: Array, length: float) -> Array:
    """Squared exponential kernel in 4N key space with dimension-adjusted distance."""
    return np.asarray(np.exp(-cdist(a, b, "sqeuclidean") / (2.0 * length**2 * a.shape[1])))


def _fit(inputs: Array, y: Array) -> tuple[Array, Array, Array]:
    length = 0.25
    factor = np.linalg.cholesky(_kernel(inputs, inputs, length) + 1e-6 * np.eye(len(inputs)))
    shift = y.mean(axis=0)
    centered = y - shift
    coef = solve_triangular(factor.T, solve_triangular(factor, centered, lower=True))
    return factor.astype(np.float64), coef, shift


def _predict(inputs: Array, model: tuple[Array, Array, Array], query: Array) -> tuple[Array, Array]:
    factor, coef, shift = model
    cross = _kernel(inputs, query, 0.25)
    variance = 1.0 - np.sum(solve_triangular(factor, cross, lower=True) ** 2, axis=0)
    return cross.T @ coef + shift, np.sqrt(np.maximum(variance, 1e-12))


def _normal_pdf(x: Array) -> Array:
    return np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)


def _ei(mean: Array, sigma: Array, weights: Array, target: Array) -> Array:
    """Use moment matching of a maximum of two independent normals for ETI."""
    a, b = (mean[:, None, :] * weights[None, :, :]).transpose(2, 0, 1)
    s1, s2 = (sigma[:, None, None] * weights[None, :, :]).transpose(2, 0, 1)
    spread = np.maximum(np.hypot(s1, s2), 1e-12)
    alpha = (a - b) / spread
    left, right, density = ndtr(alpha), ndtr(-alpha), _normal_pdf(alpha)
    exp_max = a * left + b * right + spread * density
    second = (a**2 + s1**2) * left + (b**2 + s2**2) * right + (a + b) * spread * density
    approx_sd = np.sqrt(np.maximum(second - exp_max**2, 1e-24))
    gap = target - exp_max
    z = gap / approx_sd
    return np.asarray(np.maximum(0.0, gap * ndtr(z) + approx_sd * _normal_pdf(z)))


def _acquisition(
    run: ExactRun, x: Array, y: Array, points: Array, weights: Array
) -> tuple[Array, Array]:
    model = _fit(x, y)
    mean, sigma = _predict(x, model, points)
    ideal = np.minimum(mean.min(axis=0), y.min(axis=0))
    target = np.max((y - ideal)[:, None, :] * weights[None, :, :], axis=2).min(axis=0)
    neighbors = np.argsort(cdist(weights, weights), axis=1)[:, : max(2, len(weights) // 10)]
    values = _ei(mean - ideal, sigma, weights, target).diagonal().copy()
    count = len(points)
    for _ in range(_INNER_GENERATIONS):
        run.ensure_time()
        a = run.rng.integers(0, count, count)
        b = (a + run.rng.integers(1, count, count)) % count
        # Neighborhood mating or global mating, then global ray replacement.
        local = run.rng.random(count) < 0.8
        slots = run.rng.integers(0, neighbors.shape[1], count)
        a[local] = neighbors[np.flatnonzero(local), slots[local]]
        b[local] = neighbors[np.flatnonzero(local), (slots[local] + 1) % neighbors.shape[1]]
        offspring = de(points, points[a], points[b], run.rng)
        pred, err = _predict(x, model, offspring)
        improvements = _ei(pred - ideal, err, weights, target)
        best_rays = np.argmax(improvements, axis=1)
        for i, ray in enumerate(best_rays):
            group = neighbors[ray]
            chosen = group[values[group] < improvements[i, group]]
            values[chosen] = improvements[i, chosen]
            points[chosen] = offspring[i]
        run.stats["acquisition_generations"] += 1
    points = np.unique(points, axis=0)
    mean, sigma = _predict(x, model, points)
    return points, _ei(mean - ideal, sigma, weights, target)


def _many_to_few(ei: Array, batch: int) -> list[int]:
    """Greedily maximize the ray-average lower bound of batch R2 improvement."""
    available = list(range(len(ei)))
    best = np.zeros(ei.shape[1])
    group: list[int] = []
    while available and len(group) < batch:
        index = max(available, key=lambda i: float(np.maximum(ei[i] - best, 0.0).sum()))
        best = np.maximum(best, ei[index])
        group.append(index)
        available.remove(index)
    return group


def search(run: ExactRun, seed: int, diagnostics: dict[str, Any]) -> None:
    """Fit within-instance GPs and confirm only batch-selected proposals with Exact."""
    keys = GuardedKeys(run, seed)

    data: list[Individual] = []
    rng = run.rng
    w = np.linspace(0.001, 0.999, _RAYS)
    weights = np.c_[w, 1 - w]
    if run.initial:
        data = keys._initial_keys(_INITIAL)
    else:
        for point in qmc.LatinHypercube(d=keys.dimensions, seed=run.rng).random(_INITIAL):
            data.append(keys.evaluate(point))
    run.init_seconds = run.clock() - run.started
    while run.running():
        run.ensure_time()
        values = objectives(data)
        y_min = np.minimum(values.min(axis=0), values.min(axis=0) - 0.01 * np.ptp(values, axis=0))
        y = (values - y_min) / np.maximum(np.ptp(values, axis=0), 1e-9)
        sc = np.max(y[:, None, :] * weights[None, :, :], axis=2)
        parents = decisions(data)[np.argmin(sc, axis=0)]
        options = rng.random((len(weights), keys.dimensions))
        options[::2] = parents[::2]
        options, ei = _acquisition(run, decisions(data), y, options, weights)
        run.stats["gp_refits"] += 2
        selected = _many_to_few(ei, _BATCH)
        run.stats["proxy_candidates"] += len(options)
        for i in selected:
            data.append(keys.evaluate(options[i]))
            run.stats["exact_infill"] += 1
        if len(data) > _TRAIN_LIMIT:
            # Keep directional incumbents and recent model observations.
            v = objectives(data)
            norm = (v - v.min(axis=0)) / np.maximum(np.ptp(v, axis=0), 1e-9)
            rays = np.argmin(np.max(norm[:, None, :] * weights[None, :, :], axis=2), axis=0)
            keep = list(dict.fromkeys([*map(int, rays), *range(len(data) - 1, -1, -1)]))
            data = [data[j] for j in sorted(keep[:_TRAIN_LIMIT])]
        run.steps += 1
    diagnostics.update(batch_size=_BATCH, directions=_RAYS, training_records=len(data))
