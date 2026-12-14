"""Relation-surrogate search following the SAS multiobjective experiment of Hao et al."""

from __future__ import annotations

from typing import Any

import numpy as np

from geo_llm_scheduler.experiments.trans_common import Array, Individual, decisions, ga, objectives
from research.baselines2026._baseline_common import ExactRun, GuardedKeys, select_indices

_SIZE = 50
_EPOCHS = 12


def _labels(points: Array) -> Array:
    _, ranks, _ = select_indices(points, len(points))
    # Preserve a usable positive and negative set when most observations are nondominated.
    for target in (len(points) // 3, len(points) // 2):
        order, _, _ = select_indices(points, target)
        threshold = ranks[order[-1]]
        positive = ranks <= threshold
        if 0 < int(positive.sum()) < len(points):
            return positive.astype(float)
    positive = np.zeros(len(points))
    positive[order] = 1
    return positive


def _features(a: Array, b: Array) -> Array:
    return np.concatenate((a, b), axis=-1)


class _Relation:
    def __init__(self, run: ExactRun, dimensions: int) -> None:
        self.rng = run.rng
        self.w = self.rng.normal(0, 1 / (2 * dimensions) ** 0.5, (2 * dimensions, 24))
        self.v = self.rng.normal(0, 1 / 24**0.5, (24, 3))
        self.initial = self.v.copy()

    def _predict(self, x: Array) -> tuple[Array, Array]:
        h = np.tanh(x @ self.w)
        z = h @ self.v
        probs = np.exp(z - z.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return h, probs

    def train(self, run: ExactRun, keys: Array, category: Array) -> None:
        """Fit candidate-pair categories using exact observations from this run."""
        indices = np.arange(len(keys))
        a = np.repeat(indices, len(indices))
        b = np.tile(indices, len(indices))
        learning_set = np.column_stack((a, b))
        label = (category[a] - category[b] + 1).astype(np.int64)
        for _ in range(_EPOCHS):
            run.ensure_time()
            chosen = self.rng.choice(len(label), size=min(128, len(label)), replace=False)
            rows = learning_set[chosen]
            training = _features(keys[rows[:, 0]], keys[rows[:, 1]])
            hidden, probs = self._predict(training)
            probs[np.arange(len(chosen)), label[chosen]] -= 1
            probs /= len(chosen)
            dw = training.T @ ((probs @ self.v.T) * (1 - hidden**2))
            self.v -= 0.025 * hidden.T @ probs
            self.w -= 0.025 * dw
            run.stats["pair_gradient_updates"] += 1

    def vote(self, query: Array, references: Array) -> Array:
        """Aggregate directional pair outcomes, correcting order bias by a reverse vote."""
        a = np.repeat(query, len(references), axis=0)
        b = np.tile(references, (len(query), 1))
        _, forward = self._predict(_features(a, b))
        _, reverse = self._predict(_features(b, a))
        vote = forward[:, 2] - forward[:, 0] + reverse[:, 0] - reverse[:, 2]
        return vote.reshape(len(query), len(references)).mean(axis=1)


def search(run: ExactRun, seed: int, diagnostics: dict[str, Any]) -> None:
    """Select predicted winners through SAS, and admit only exact evaluations."""
    keys = GuardedKeys(run, seed)
    data = (
        keys._initial_keys(_SIZE)
        if run.initial
        else [keys.evaluate(v) for v in run.rng.random((_SIZE, keys.dimensions))]
    )
    run.init_seconds = run.clock() - run.started
    model = _Relation(run, keys.dimensions)
    try:
        while run.running():
            features = decisions(data)
            labels = _labels(objectives(data))
            model.train(run, features, labels)
            chosen = features.copy()
            # Optimize the learned relation score before sending the winners to Exact.
            for _ in range(3):
                run.ensure_time()
                x = np.vstack((chosen, chosen[run.rng.permutation(len(chosen))]))
                options = np.vstack((chosen, ga(x, run.rng)))
                references = features[run.rng.choice(len(features), size=12, replace=False)]
                votes = model.vote(options, references)
                keep = np.argsort(-votes, kind="stable")[:_SIZE]
                chosen = options[keep]
                run.stats["relation_votes"] += len(options) * len(references)
            offspring: list[Individual] = []
            known = {tuple(x) for x in features}
            for x in chosen:
                if tuple(x) not in known:
                    offspring.append(keys.evaluate(x))
                    known.add(tuple(x))
                if len(offspring) >= _SIZE // 2:
                    break
            if not offspring:
                offspring.append(keys.evaluate(run.rng.random(keys.dimensions)))
            merged = [*data, *offspring]
            survivors, _, _ = select_indices(objectives(merged), _SIZE)
            data = [merged[i] for i in survivors]
            run.stats["exact_infill"] += len(offspring)
            run.steps += 1
    finally:
        diagnostics.update(
            population_size=_SIZE,
            relation_weight_displacement=float(np.linalg.norm(model.v - model.initial)),
        )
