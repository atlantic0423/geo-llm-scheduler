"""Temporal constraint handling and operator selection adapted from Peng et al."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from geo_llm_scheduler.experiments.trans_common import Array, Individual, ga, polynomial_mutation
from research.baselines2026._baseline_common import ExactRun, GuardedKeys, select_indices

_SIZE = 100
_REPLAY = 50
_BATCH = 32


@dataclass(frozen=True)
class _Observation:
    individual: Individual
    cv: float


@dataclass(frozen=True)
class _Transition:
    state: Array
    action: int
    reward: float
    next_state: Array
    terminal: bool


class _Q:
    def __init__(self, rng: np.random.Generator) -> None:
        widths = (7, 8, 16, 32, 16, 8, 9)
        self.w = [
            rng.normal(0, (2 / a) ** 0.5, (a, b))
            for a, b in zip(widths[:-1], widths[1:], strict=True)
        ]
        self.b: list[Array] = [np.zeros(b) for b in widths[1:]]
        self.target = [w.copy() for w in self.w], [b.copy() for b in self.b]
        self.initial = self.w[-1].copy()

    @staticmethod
    def _layers(x: Array, ws: list[Array], bs: list[Array]) -> list[Array]:
        values = [x]
        for i, (w, b) in enumerate(zip(ws, bs, strict=True)):
            z = values[-1] @ w + b
            values.append(z if i == len(ws) - 1 else np.where(z > 0, z, np.expm1(np.minimum(z, 0))))
        return values

    def action(self, run: ExactRun, x: Array) -> int:
        """Use the paper's 0.1 epsilon-greedy action rule."""
        if run.random.random() < 0.1:
            return run.random.randrange(9)
        return int(np.argmax(self._layers(x[None, :], self.w, self.b)[-1][0]))

    def learn(self, run: ExactRun, buffer: deque[_Transition]) -> None:
        """Train five ELU hidden layers on replay with a frozen bootstrap network."""
        if len(buffer) < _BATCH:
            return
        chosen = run.random.sample(list(buffer), _BATCH)
        x = np.asarray([t.state for t in chosen])
        y = np.asarray([t.next_state for t in chosen])
        a = [t.action for t in chosen]
        q_next = self._layers(y, *self.target)[-1].max(axis=1)
        td = (
            np.asarray([t.reward for t in chosen])
            + 0.1 * np.asarray([not t.terminal for t in chosen]) * q_next
        )
        rows = np.arange(_BATCH)
        for _ in range(10):
            run.ensure_time()
            activations = self._layers(x, self.w, self.b)
            q = activations[-1]
            error = np.zeros_like(q)
            error[rows, a] = 2 * (q[rows, a] - td) / len(rows)
            for layer in range(len(self.w) - 1, -1, -1):
                previous = activations[layer]
                back = error @ self.w[layer].T
                self.w[layer] -= 0.001 * (previous.T @ error)
                self.b[layer] -= 0.001 * error.sum(axis=0)
                error = back * np.where(previous > 0, 1, 1 + previous)
            run.stats["q_gradient_updates"] += 1


def _scores(items: list[_Observation]) -> Array:
    return np.asarray([p.individual.candidate.evaluation.objectives for p in items])


def _keep(pop: list[_Observation], mechanism: int, epsilon: float) -> list[_Observation]:
    v = np.asarray([p.cv for p in pop])
    cv = None if mechanism == 0 else np.where(v <= epsilon, 0.0, v) if mechanism == 1 else v
    order, _, _ = select_indices(_scores(pop), _SIZE, cv)
    return [pop[i] for i in order]


def _state(pop: list[_Observation], values: Array, progress: float, refine: bool) -> Array:
    violations = np.asarray([p.cv for p in pop])
    center = values.mean(axis=0)
    distance = np.linalg.norm(values - center, axis=1)
    return np.asarray(
        [
            progress,
            np.mean(violations == 0),
            violations.mean(),
            float(np.std(violations)),
            float(distance.mean()),
            float(distance.std()),
            float(refine),
        ]
    )


def _igd(values: Array, reference: Array) -> float:
    return float(np.min(cdist(reference, values), axis=1).mean())


def search(run: ExactRun, seed: int, diagnostics: dict[str, Any]) -> None:
    """Jointly select ICV, epsilon or CDP and SBX or DE using online DQN credit."""
    keys = GuardedKeys(run, seed)
    learner = _Q(run.rng)
    counts = [0] * 9
    replay: deque[_Transition] = deque(maxlen=_REPLAY)
    updates: deque[float] = deque(maxlen=10)

    def exact(x: Array) -> _Observation:
        c = keys.evaluate(x)
        return _Observation(c, run.wait_rejections / len(run.legal))

    pop = (
        [_Observation(ind, 0.0) for ind in keys._initial_keys(_SIZE)]
        if run.initial
        else [exact(x) for x in run.rng.random((_SIZE, keys.dimensions))]
    )
    fp, ta = pop.copy(), pop.copy()
    run.init_seconds = run.clock() - run.started
    start = _scores(pop)
    lo, span = start.min(axis=0), np.maximum(np.ptp(start, axis=0), 1e-9)
    critical = float(np.quantile([c.cv for c in pop], 0.8))
    refine = False
    try:
        while run.running():
            # Generation fraction is also deterministic under a work cap used for testing.
            progress = min(1.0, run.steps / max(1, run.max_steps or 1000))
            values = np.clip((_scores(pop) - lo) / span, -10, 10)
            state = _state(pop, values, progress, refine)
            action = learner.action(run, state)
            counts[action] += 1
            method, operator = divmod(action, 3)
            eps = critical * (1 - progress) ** 2
            all_items = [*pop, *fp]
            all_values = np.maximum((_scores(all_items) - lo) / span, 0.0)
            angles = np.arctan2(all_values[:, 1], all_values[:, 0])
            _, ranks, crowd = select_indices(_scores(all_items), len(all_items))
            old_ta = {id(c) for c in ta}
            old_fp = {id(c) for c in fp}
            children = []
            for i in range(len(pop)):
                run.ensure_time()
                neighbors = np.flatnonzero(np.abs(angles - angles[i]) <= np.pi / 20)
                if len(neighbors) < 5 or run.random.random() >= 0.9:
                    neighbors = np.arange(len(all_items))
                picks = run.rng.choice(neighbors, size=(5, 2), replace=True)
                parents = np.asarray(
                    [
                        all_items[
                            min(map(int, pair), key=lambda j: (ranks[j], -crowd[j]))
                        ].individual.genes
                        for pair in picks
                    ]
                )
                if operator == 0:
                    x = ga(parents[:2], run.rng)[0]
                elif operator == 1:
                    a, b, c = parents[:3]
                    x = polynomial_mutation((a + 0.5 * (b - c))[None, :], run.rng)[0]
                else:
                    a, b, c, d, e = parents
                    x = polynomial_mutation((a + 0.1 * (b - c + d - e))[None, :], run.rng)[0]
                children.append(exact(x))
            pop = _keep([*pop, *children], method, eps)
            fp = _keep([*fp, *children], 2, 0)
            ta = _keep([*ta, *children], 0, 0)
            updates.append(sum(id(c) not in old_ta for c in ta) / _SIZE)
            source = np.clip((_scores(ta) - lo) / span, -10, 10)
            revised = np.clip((_scores(pop) - lo) / span, -10, 10)
            if refine:
                feasibility = np.mean([c.cv == 0 for c in pop])
                if feasibility < 1.0:
                    cv_drop = state[2] - float(np.mean([c.cv for c in pop]))
                    reward = float(np.clip(20 * cv_drop, -20, 20))
                else:
                    reward = 0.8 * sum(id(p) not in old_fp for p in fp) / _SIZE
            else:
                reward = float(
                    np.clip(1000 * (_igd(values, source) - _igd(revised, source)), -20, 20)
                )
            refine = refine or (len(updates) == 10 and max(updates) < 0.1)
            run.steps += 1
            next_state = _state(pop, revised, progress, refine)
            replay.append(_Transition(state, action, reward, next_state, not run.running()))
            learner.learn(run, replay)
            if run.steps % 10 == 0:
                learner.target = [w.copy() for w in learner.w], [b.copy() for b in learner.b]
                run.stats["target_updates"] += 1
    finally:
        diagnostics.update(
            actions=counts,
            replay_size=len(replay),
            native_ta_size=len(ta),
            native_fp_size=len(fp),
            phase_refine=refine,
            q_parameter_displacement=float(np.linalg.norm(learner.w[-1] - learner.initial)),
        )
