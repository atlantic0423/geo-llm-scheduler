"""DRL-LSH adaptation from Nguyen et al. (EJOR 2025), with native route actions."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from geo_llm_scheduler.domain.models import Candidate, Genotype
from research.baselines2026._baseline_common import ExactRun, Genome
from research.baselines2026._masked_ppo import _PPO, _advantages, _Decision

_ROLLOUT = 128
_ELITE_MARGIN = 0.05
_ACTION_COUNT = 13


def _route_neighbors(run: ExactRun, current: Candidate, action: int) -> list[Genome]:
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    g = current.genotype
    jobs = list(g.os)
    region = [p.instances[g.ms[2 * j]].region for j in range(n)]
    if n == 1:
        return [run.random_genome()]
    a = rng.randrange(n)
    others = [
        j for j in range(n) if j != a and (region[j] == region[a]) == (action in (1, 3, 5, 8))
    ]
    b = rng.choice(others) if others else (a + 1) % n
    i, j = sorted((jobs.index(a), jobs.index(b)))
    waits = [0.0] * n
    ms = list(g.ms)

    def route(job: int, target: int, *, may_fallback: bool = False) -> None:
        choices = [pair for pair in run.legal[job] if p.instances[pair[0]].region == target]
        if not choices and may_fallback:
            choices = list(run.legal[job])
        if choices:
            ms[2 * job : 2 * job + 2] = rng.choice(choices)

    variants = []
    if action in (1, 2):
        jobs.pop(i)
        jobs.insert(j, a if g.os[i] == a else b)
        if action == 2:
            route(a, region[b])
    elif action in (3, 4):
        jobs[i], jobs[j] = jobs[j], jobs[i]
        if action == 4:
            route(a, region[b])
            route(b, region[a])
    elif action == 5:
        jobs[i : j + 1] = reversed(jobs[i : j + 1])
    elif action in (6, 7):
        positions = [k for k in range(i, j + 1) if region[jobs[k]] == region[a]]
        for job in dict.fromkeys(jobs[k] for k in positions):
            route(job, region[b])
        if action == 6:
            for job in dict.fromkeys(v for v in jobs[i : j + 1] if region[v] == region[b]):
                route(job, region[a])
            variants.append(Genome(Genotype(tuple(ms), tuple(jobs)), tuple(waits)))
        jobs[i : j + 1] = reversed(jobs[i : j + 1])
    elif action == 8:
        k = rng.randrange(i, j + 1)
        left, right = jobs[i:k], jobs[k : j + 1]
        for t in (left + right[::-1], left[::-1] + right, right + left, right[::-1] + left[::-1]):
            order = jobs[:i] + t + jobs[j + 1 :]
            variants.append(Genome(Genotype(g.ms, tuple(order)), tuple(waits)))
    else:
        size = 1 if action == 9 else 2
        target = rng.randrange(len(p.regions)) if action != 11 else region[b]
        for u in [a] if size == 1 else [a, b]:
            route(u, target, may_fallback=True)
            waits[u] = rng.choice((0.0, 0.5, 1.0))
    variants.append(Genome(Genotype(tuple(ms), tuple(jobs)), tuple(waits)))
    return variants


def _relink(
    run: ExactRun, current: Candidate, elite: Candidate, score: Callable[[Candidate], float]
) -> Candidate:
    a, b = current.genotype, elite.genotype
    ms, order = list(a.ms), list(a.os)
    n = len(run.legal)
    changes = [j for j in range(n) if a.ms[2 * j : 2 * j + 2] != b.ms[2 * j : 2 * j + 2]]
    run.random.shuffle(changes)
    if order != list(b.os):
        changes.insert(0, -1)
    best = current
    for j in changes:
        if j < 0:
            order = list(b.os)
        else:
            ms[2 * j : 2 * j + 2] = b.ms[2 * j : 2 * j + 2]
        trial = run.evaluate(
            Genome(Genotype(tuple(ms), tuple(order)), (0.0,) * n), "drl_lsh:relink"
        )
        if score(trial) < score(best):
            best = trial
    run.stats["paths_relinked"] += 1
    return best


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Fit PPO on in-run operator rewards and use an independently owned elite pool."""
    policy = _PPO(run.rng, entropy=0.01)
    start = run.initial[0] if run.initial else run.evaluate(run.random_genome(), "drl_lsh:initial")
    run.init_seconds = run.clock() - run.started
    f0, b0 = (max(v, 1e-9) for v in start.evaluation.objectives)
    first = True
    counts = [0] * _ACTION_COUNT
    try:
        while run.running():
            current = best = (
                start
                if first and run.initial
                else run.evaluate(run.random_genome(), "drl_lsh:episode")
            )
            first = False
            weight = float(run.rng.random())
            elite = deque([best], maxlen=48)
            previous = no_improve = since_restart = 0
            local = global_improved = added = False
            trajectory: list[_Decision] = []
            rewards: list[float] = []

            def score(c: Candidate) -> float:
                f, b = c.evaluation.objectives
                return weight * f / f0 + (1 - weight) * b / b0

            for i in range(_ROLLOUT):
                if not run.running():
                    break
                state = np.zeros((_ACTION_COUNT, 10))
                state[:, :8] = (
                    previous / 12,
                    local,
                    global_improved,
                    i / _ROLLOUT,
                    since_restart / _ROLLOUT,
                    (score(current) - score(best)) / max(score(best), 1e-9),
                    no_improve / _ROLLOUT,
                    added,
                )
                actions = np.linspace(0, 1, _ACTION_COUNT)
                state[:, 8] = actions
                state[:, 9] = actions**2
                decision = policy.choose(state)
                action = decision.action
                counts[action] += 1
                if action == 0:
                    trial = run.evaluate(run.random_genome(), "drl_lsh:restart")
                    since_restart = 0
                elif action == 12:
                    trial = _relink(run, current, run.random.choice(elite), score)
                else:
                    trial = min(
                        (
                            run.evaluate(g, f"drl_lsh:action_{action}")
                            for g in _route_neighbors(run, current, action)
                        ),
                        key=score,
                    )
                local, global_improved = score(trial) < score(current), score(trial) < score(best)
                if local or action == 0:
                    current = trial
                if global_improved:
                    best = trial
                added = score(trial) <= (1 + _ELITE_MARGIN) * score(best) and trial not in elite
                if added:
                    elite.append(trial)
                previous = action
                since_restart += 1
                no_improve = 0 if global_improved else no_improve + 1
                run.steps += 1
                trajectory.append(decision)
                rewards.append(5.0 if global_improved else 0.0)
            if len(trajectory) > 1:
                advantage, returns = _advantages(trajectory, np.asarray(rewards))
                policy.learn(trajectory, advantage, returns, run)
    finally:
        diagnostics.update(
            action_calls=counts,
            gradient_updates=policy.updates,
            parameter_displacement=policy.change(),
            clipped_decisions=policy.clipped,
        )
