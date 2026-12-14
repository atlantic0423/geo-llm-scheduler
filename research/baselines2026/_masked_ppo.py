"""Masked constructive PPO adapted from Stappert et al. (EJOR 2026)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geo_llm_scheduler.domain.models import Genotype
from geo_llm_scheduler.experiments.trans_common import Array
from research.baselines2026._baseline_common import ExactRun, Genome

_FEATURES = 10
_WIDTH = 32
_ROLLOUT = 2048
_MINIBATCH = 64
_EPOCHS = 10
_DISCOUNT = 0.99
_GAE = 0.95
_CLIP = 0.2
_RATE = 3e-4


@dataclass(frozen=True)
class _Decision:
    choices: Array
    action: int
    probability: float
    value: float


class _PPO:
    """A shared action scorer, value head, and Adam state, reset for every run."""

    def __init__(self, rng: np.random.Generator, *, entropy: float = 0.0) -> None:
        self.rng = rng
        self.entropy = entropy
        self.parameters = [
            rng.normal(0, 1 / _FEATURES**0.5, (_FEATURES, _WIDTH)),
            rng.normal(0, 0.01, _WIDTH),
            rng.normal(0, 1 / _WIDTH**0.5, _WIDTH),
        ]
        self.initial = [p.copy() for p in self.parameters]
        self.first = [np.zeros_like(p) for p in self.parameters]
        self.second = [np.zeros_like(p) for p in self.parameters]
        self.updates = 0
        self.clipped = 0

    def _predict(self, choices: Array) -> tuple[Array, Array, float]:
        encoder, policy, critic = self.parameters
        hidden = np.tanh(choices @ encoder)
        logits = hidden @ policy
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        return hidden, probs, float(hidden.mean(axis=0) @ critic)

    def choose(self, choices: Array) -> _Decision:
        """Sample only from the supplied legal actions, retaining the old probability."""
        _, probabilities, value = self._predict(choices)
        action = int(self.rng.choice(len(choices), p=probabilities))
        return _Decision(choices, action, float(probabilities[action]), value)

    def learn(self, rows: list[_Decision], advantage: Array, returns: Array, run: ExactRun) -> None:
        """Fit clipped likelihood ratios and the value baseline with shuffled minibatches."""
        for _ in range(_EPOCHS):
            order = self.rng.permutation(len(rows))
            for start in range(0, len(rows), _MINIBATCH):
                run.ensure_time()
                ids = order[start : start + _MINIBATCH]
                normalized = advantage[ids]
                normalized = (normalized - normalized.mean()) / max(float(normalized.std()), 1e-8)
                gradients = [np.zeros_like(p) for p in self.parameters]
                for i, adj in zip(ids, normalized, strict=True):
                    row = rows[int(i)]
                    hidden, probs, value = self._predict(row.choices)
                    ratio = float(probs[row.action] / row.probability)
                    critic_error = float(returns[i] - value)
                    delta = -probs
                    delta[row.action] += 1.0
                    clipped = (adj > 0 and ratio > 1 + _CLIP) or (adj < 0 and ratio < 1 - _CLIP)
                    if clipped:
                        self.clipped += 1
                        delta *= 0.0
                    else:
                        delta *= adj * ratio
                    if self.entropy:
                        logp = np.log(np.maximum(probs, 1e-30))
                        delta -= self.entropy * probs * (logp - float(probs @ logp))
                    _, policy, critic = self.parameters
                    gradients[1] += hidden.T @ delta
                    gradients[2] += critic_error * hidden.mean(axis=0)
                    back = delta[:, None] * policy + critic_error * critic / len(hidden)
                    gradients[0] += row.choices.T @ (back * (1 - hidden**2))
                self._adam(gradients, len(ids))

    def _adam(self, totals: list[Array], n: int) -> None:
        self.updates += 1
        norm = max(1.0, sum(float(np.sum(g**2)) for g in totals) ** 0.5 / (n * 0.5))
        for p, first, second, g in zip(
            self.parameters, self.first, self.second, totals, strict=True
        ):
            g = g / (n * norm)
            first *= 0.9
            first += 0.1 * g
            second *= 0.999
            second += 0.001 * g**2
            p += (
                _RATE
                * (first / (1 - 0.9**self.updates))
                / (np.sqrt(second / (1 - 0.999**self.updates)) + 1e-8)
            )

    def change(self) -> float:
        """Return the total fitted weight displacement from pristine initialization."""
        return sum(float(np.linalg.norm(a - b)) for a, b in zip(self.initial, self.parameters))


def _construct(run: ExactRun, policy: _PPO, weight: float) -> tuple[Genome, list[_Decision]]:
    problem = run.problem
    jobs = problem.jobs
    n = len(jobs)
    load = np.zeros(len(problem.instances))
    durations = np.asarray([j.prefill.duration + j.decode.duration for j in jobs])
    release = np.asarray([j.release for j in jobs])
    duration_scale = max(1.0, float(durations.max()))
    stage = np.zeros(n, dtype=np.int64)
    ms = [0] * (2 * n)
    order: list[int] = []
    waits = [0.0] * n
    trajectory: list[_Decision] = []
    base = np.c_[release / max(1.0, float(release.max())), durations / duration_scale]

    for k in range(2 * n):
        run.ensure_time()
        enabled = np.flatnonzero(stage < 2)
        features = np.zeros((len(enabled), _FEATURES))
        features[:, :2] = base[enabled]
        features[:, 2] = stage[enabled]
        features[:, 3:5] = (k / (2 * n), weight)
        features[:, 6] = 1.0
        decision = policy.choose(features)
        trajectory.append(decision)
        j = int(enabled[decision.action])
        if stage[j] == 0:
            pairs = run.legal[j]
            routes = np.zeros((len(pairs), _FEATURES))
            routes[:, :2] = base[j]
            routes[:, 3:5] = (k / (2 * n), weight)
            routes[:, 5] = 1.0
            for i, (prefill, decode) in enumerate(pairs):
                server = problem.instances[prefill]
                routes[i, 6:] = (
                    1.0,
                    float(prefill != decode),
                    (load[prefill] + load[decode]) / (duration_scale * n),
                    (server.active_kw + problem.instances[decode].active_kw) / 100.0,
                )
            decision = policy.choose(routes)
            trajectory.append(decision)
            p, d = pairs[decision.action]
            ms[2 * j : 2 * j + 2] = [p, d]
            load[p] += jobs[j].prefill.duration
            load[d] += jobs[j].decode.duration
            waiting = np.zeros((3, _FEATURES))
            waiting[:, :5] = routes[decision.action, :5]
            waiting[:, 8] = 1.0
            waiting[:, 9] = (0.0, 0.5, 1.0)
            decision = policy.choose(waiting)
            trajectory.append(decision)
            waits[j] = decision.action * 0.5
        order.append(j)
        stage[j] += 1
    return Genome(Genotype(tuple(ms), tuple(order)), tuple(waits)), trajectory


def _advantages(trajectory: list[_Decision], rewards: Array) -> tuple[Array, Array]:
    values = np.asarray([row.value for row in trajectory])
    advantage = np.empty(len(values))
    next_value = 0.0
    accum = 0.0
    for i in range(len(values) - 1, -1, -1):
        delta = rewards[i] + _DISCOUNT * next_value - values[i]
        accum = delta + _DISCOUNT * _GAE * accum
        advantage[i] = accum
        next_value = float(values[i])
    return advantage, values + advantage


def search(run: ExactRun, diagnostics: dict[str, float | int]) -> None:
    """Train a feasibility-masked PPO constructor online on exact schedule rewards."""
    policy = _PPO(run.rng)
    batch: list[_Decision] = []
    advantages: list[Array] = []
    returns: list[Array] = []
    uses = 0
    scale = None
    if run.initial:
        # Constructor has no incumbent. Seed the exact archive and reward normalization only.
        scale = np.maximum(np.asarray(run.initial[0].evaluation.objectives), 1e-9)
        run.init_seconds = run.clock() - run.started
    try:
        while run.running():
            weight = float(run.rng.random())
            genome, trajectory = _construct(run, policy, weight)
            c = run.evaluate(genome, "masked_ppo")
            objectives = np.asarray(c.evaluation.objectives)
            if scale is None:
                scale = np.maximum(objectives, 1e-9)
                run.init_seconds = run.clock() - run.started
            f, b = objectives / scale
            reward = np.zeros(len(trajectory))
            reward[-1] = -float(weight * f + (1 - weight) * b)
            a, r = _advantages(trajectory, reward)
            batch.extend(trajectory)
            advantages.append(a)
            returns.append(r)
            run.steps += 1
            if len(batch) >= _ROLLOUT:
                policy.learn(batch, np.concatenate(advantages), np.concatenate(returns), run)
                uses += 1
                batch.clear()
                advantages.clear()
                returns.clear()
    finally:
        diagnostics.update(
            gradient_updates=policy.updates,
            parameter_displacement=policy.change(),
            clipped_decisions=policy.clipped,
            completed_rollouts=uses,
        )
