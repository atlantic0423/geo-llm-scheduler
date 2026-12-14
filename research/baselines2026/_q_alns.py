"""Q-ALNS scheduler adaptation, following Li et al. (EJOR 2026), algorithms 1–3."""

from __future__ import annotations

from math import exp, log
from typing import Any

import numpy as np

from geo_llm_scheduler.archive.pareto import dominates
from geo_llm_scheduler.domain.models import Candidate, Genotype
from research.baselines2026._baseline_common import ExactRun, Genome

_EPSILON_DECAY = 0.99
_ALPHA = 0.5
_GAMMA = 0.7
_GLOBAL_WEIGHT = 0.8
_STALL = 20
_WARMUP = 200
_COOL = 0.2


def _local_search(run: ExactRun, root: Candidate, action: int) -> Candidate:
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    count = min(n, max(2, round(0.1 * n)))
    if action == 0:
        jobs = rng.sample(range(n), count)
    elif action == 1:
        pivot = rng.randrange(n)
        timestamp = p.jobs[pivot].release
        jobs = sorted(range(n), key=lambda j: (abs(p.jobs[j].release - timestamp), j))[:count]
    else:
        jobs = sorted(
            range(n), key=lambda j: (p.jobs[j].release - root.schedule.end(p, 2 * j + 1), j)
        )[:count]
    removed = set(jobs)
    ms = list(root.genotype.ms)
    order = [j for j in root.genotype.os if j not in removed]
    waits = [0.0] * n
    workload = [0.0] * len(p.instances)
    for j, job in enumerate(p.jobs):
        if j not in removed:
            workload[ms[2 * j]] += job.prefill.duration
            workload[ms[2 * j + 1]] += job.decode.duration
    rng.shuffle(jobs)
    for j in jobs:
        run.ensure_time()
        job = p.jobs[j]
        pairs = run.legal[j]
        if action == 0:
            pair = rng.choice(pairs)
        elif action == 1:
            pair = min(
                pairs,
                key=lambda pd: (
                    workload[pd[0]] + workload[pd[1]] + job.kv_delay * (pd[0] != pd[1]),
                    rng.random(),
                ),
            )
        else:
            pair = min(
                pairs,
                key=lambda pd: (
                    p.instances[pd[0]].active_kw * job.prefill.duration
                    + p.instances[pd[1]].active_kw * job.decode.duration,
                    workload[pd[0]] + workload[pd[1]],
                ),
            )
            waits[j] = rng.choice((0.0, 0.5, 1.0))
        ms[2 * j : 2 * j + 2] = pair
        workload[pair[0]] += job.prefill.duration
        workload[pair[1]] += job.decode.duration
        first = rng.randrange(len(order) + 1)
        order.insert(first, j)
        order.insert(rng.randrange(first + 1, len(order) + 1), j)
    return run.evaluate(Genome(Genotype(tuple(ms), tuple(order)), tuple(waits)), "q_alns:repair")


def _perturb(run: ExactRun, root: Candidate) -> Candidate:
    p = run.problem
    g = root.genotype
    n = len(p.jobs)
    ms = list(g.ms)
    mode = run.random.randrange(3)
    for job in run.random.sample(range(n), min(n, max(1, n // 10))):
        old = tuple(ms[2 * job : 2 * job + 2])
        if mode == 0:
            legal = [pair for pair in run.legal[job] if pair[0] == old[0] and pair != old]
        elif mode == 1:
            legal = [pair for pair in run.legal[job] if pair[1] == old[1] and pair != old]
        else:
            legal = [
                pair
                for pair in run.legal[job]
                if p.instances[pair[0]].region != p.instances[old[0]].region
            ]
        if legal:
            ms[2 * job : 2 * job + 2] = run.random.choice(legal)
    run.stats[f"perturb_{mode}"] += 1
    return run.evaluate(Genome(Genotype(tuple(ms), g.os), (0.0,) * n), "q_alns:perturb")


def _update(
    q: np.ndarray,
    prior: np.ndarray,
    state: int,
    action: int,
    next_state: int,
    global_gain: float,
    local_gain: float,
    episode: int,
    *,
    terminal: bool,
) -> float:
    improvement = _GLOBAL_WEIGHT * global_gain + (1 - _GLOBAL_WEIGHT) * local_gain
    opportunity = max(float(prior[i]) for i in range(len(prior)) if i != action)
    reward = (improvement if improvement > 0 else -opportunity) * (episode + 1) / 400
    prior[action] = max(float(prior[action]), improvement)
    bootstrap = 0.0 if terminal else _GAMMA * float(q[next_state].max())
    q[state, action] += _ALPHA * (reward + bootstrap - q[state, action])
    return reward


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Alternate mode perturbation and annealed destroy/repair controlled by within-run TD."""
    q = np.zeros((2, 3))
    prior = np.zeros(3)
    history = [0, 0, 0]
    state, epsilon = 0, 1.0
    start = run.initial[0] if run.initial else run.evaluate(run.random_genome(), "q_alns:initial")
    run.init_seconds = run.clock() - run.started
    incumbents = run.initial[:5] or [start] * 5
    f0, b0 = (max(x, 1e-9) for x in start.evaluation.objectives)
    best = incumbents[0]
    weight = 0.0

    def score(c: Candidate) -> float:
        f, b = c.evaluation.objectives
        return weight * f / f0 + (1 - weight) * b / b0

    try:
        while run.running():
            ray = run.steps % len(incumbents)
            weight = ray / (len(incumbents) - 1)
            best = incumbents[ray]
            current = _perturb(run, best)
            old_best, old_local = score(best), score(current)
            if run.steps < _WARMUP or run.random.random() < epsilon:
                action = run.random.randrange(len(history))
            else:
                options = np.flatnonzero(q[state] == q[state].max())
                action = int(run.rng.choice(options))
            history[action] += 1
            temperature = max(score(current) / -log(0.5), 1e-12)
            stalled = 0
            best_local = old_local
            while stalled < _STALL:
                trial = _local_search(run, current, action)
                delta = score(trial) - score(current)
                improvement = dominates(trial, current) or delta < -1e-12
                if improvement or run.random.random() < exp(-max(0.0, delta) / temperature):
                    current = trial
                if score(trial) < score(best):
                    best = trial
                # The episode tracks strict improvement of its best directional score.
                # Accepted chains of score ties can alternate Pareto dominance.
                snapshot = score(current)
                if snapshot < best_local - 1e-12:
                    best_local = snapshot
                    stalled = 0
                else:
                    stalled += 1
                temperature = max(temperature * _COOL, 1e-12)
            next_best, next_local = score(best), best_local
            next_state = int(next_best < old_best)
            global_gain = max(old_best - next_best, 0.0) / max(old_best, 1e-12)
            local_gain = max(old_local - next_local, 0.0) / max(old_local, 1e-12)
            incumbents[ray] = best
            if run.steps >= _WARMUP:
                terminal = run.max_steps == run.steps + 1 or run.clock() >= run.deadline
                _update(
                    q,
                    prior,
                    state,
                    action,
                    next_state,
                    global_gain,
                    local_gain,
                    run.steps,
                    terminal=terminal,
                )
                epsilon *= _EPSILON_DECAY
                run.stats["td_updates"] += 1
            elif global_gain or local_gain:
                prior[action] = max(
                    prior[action], _GLOBAL_WEIGHT * global_gain + (1 - _GLOBAL_WEIGHT) * local_gain
                )
            state = next_state
            run.steps += 1
    finally:
        diagnostics.update(
            q=q.tolist(),
            q_norm=float(np.linalg.norm(q)),
            actions=history,
            warmup_episodes=_WARMUP,
            epsilon=epsilon,
        )
