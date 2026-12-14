"""Native edge-assembly kernels and two independently owned memetic searches."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from geo_llm_scheduler.domain.models import Candidate, Genotype
from research.baselines2026._baseline_common import ExactRun, Genome

Score = Callable[[Candidate], float]


def _successors(order: tuple[int, ...]) -> list[int]:
    n = len(order)
    visit = [n]
    parity = [0] * (n // 2)
    for job in order:
        visit.append(2 * job + parity[job])
        parity[job] = 1
    edges = [0] * (n + 1)
    for a, b in zip(visit, visit[1:] + visit[:1], strict=True):
        edges[a] = b
    return edges


def _component(edges: list[int], node: int) -> list[int]:
    nodes = [node]
    cursor = edges[node]
    while cursor != node:
        nodes.append(cursor)
        cursor = edges[cursor]
    return nodes


def _assemble(run: ExactRun, a: Genotype, b: Genotype) -> Genome:
    pa, pb = _successors(a.os), _successors(b.os)
    sentinel = len(a.os)
    predecessor = [0] * len(pb)
    for node, successor in enumerate(pb):
        predecessor[successor] = node
    pending = {v for v in range(len(pa)) if pa[v] != pb[v]}
    cycles: list[tuple[list[int], set[int]]] = []
    alternating = [predecessor[x] for x in pa]
    while pending:
        nodes = _component(alternating, min(pending))
        pending.difference_update(nodes)
        cycles.append((nodes, set(nodes) | {pa[x] for x in nodes}))
    donor: set[int] = set()
    if cycles:
        _, pivot = run.random.choice(cycles)
        donor = {v for nodes, vertices in cycles if pivot & vertices for v in nodes}
        run.stats["ab_cycles"] += len(cycles)
    successors = [pb[v] if v in donor else pa[v] for v in range(len(pa))]
    p = run.problem
    scale = max(1.0, max(j.prefill.duration + j.decode.duration for j in p.jobs))

    def cost(a0: int, b0: int) -> float:
        if a0 == sentinel or b0 == sentinel:
            return 0.0
        return (
            abs(p.jobs[a0 // 2].release - p.jobs[b0 // 2].release) / scale
            + (a.ms[a0] != a.ms[b0])
            + 2 * (a0 // 2 == b0 // 2 and a0 % 2 == 1)
        )

    core = _component(successors, sentinel)
    visited = set(core)
    while len(core) < len(successors):
        run.ensure_time()
        outside = _component(
            successors, next(v for v in range(len(successors)) if v not in visited)
        )

        # A directed 2-opt-star merge reconnects both tours without reversing edges.
        def loss(u: int, v: int) -> float:
            x, y = successors[u], successors[v]
            return cost(u, y) + cost(v, x) - cost(u, x) - cost(v, y)

        u, v = min(((u, v) for u in core for v in outside), key=lambda uv: loss(*uv))
        successors[u], successors[v] = successors[v], successors[u]
        core = _component(successors, sentinel)
        visited = set(core)
        run.stats["subtour_merges"] += 1
    ms = tuple(
        machine
        for j in range(len(run.legal))
        for machine in (b if 2 * j in donor else a).ms[2 * j : 2 * j + 2]
    )
    return Genome(Genotype(ms, tuple(op // 2 for op in core[1:])), (0.0,) * len(run.legal))


def _distance(a: Candidate, b: Candidate) -> float:
    route = sum(x != y for x, y in zip(a.genotype.ms, b.genotype.ms, strict=True))
    edges = sum(
        x != y for x, y in zip(_successors(a.genotype.os), _successors(b.genotype.os), strict=True)
    )
    return (route + edges) / (2 * len(a.genotype.ms) + 1)


def _move(run: ExactRun, root: Candidate, kind: int, *, cluster: bool) -> Genome:
    g = root.genotype
    order, ms = list(g.os), list(g.ms)
    rng = run.random
    n = len(run.legal)
    i, j = sorted(rng.sample(range(len(order)), 2))
    a, b = order[i], order[j]
    waits = [0.0] * n
    if cluster:
        p = run.problem
        region = p.instances[g.ms[2 * b]].region
        for u in [a] if kind != 1 else [a, b]:
            choices = [pair for pair in run.legal[u] if p.instances[pair[0]].region == region]
            if choices:
                ms[2 * u : 2 * u + 2] = rng.choice(choices)
        if kind == 2:
            for u in dict.fromkeys(order[i : j + 1]):
                choices = [pair for pair in run.legal[u] if p.instances[pair[0]].region == region]
                if choices:
                    ms[2 * u : 2 * u + 2] = rng.choice(choices)
    elif kind == 0:
        order.insert(j, order.pop(i))
    elif kind == 1:
        order[i], order[j] = order[j], order[i]
    elif kind == 2:
        order[i : j + 1] = reversed(order[i : j + 1])
    else:
        waits[a] = rng.choice((0.5, 1.0))
    return Genome(Genotype(tuple(ms), tuple(order)), tuple(waits))


def _descent(
    run: ExactRun,
    root: Candidate,
    score: Score,
    prefix: str,
    *,
    cluster: bool,
    trials: int,
) -> Candidate:
    kinds = list(range(3 if cluster else 4))
    run.random.shuffle(kinds)
    for _ in range(trials):
        changed = False
        for kind in kinds:
            candidate = run.evaluate(_move(run, root, kind, cluster=cluster), f"{prefix}:vnd")
            if score(candidate) + 1e-12 < score(root):
                root = candidate
                changed = True
                run.stats["descent_improvements"] += 1
                break
        if not changed:
            break
    return root


def _score(scale: tuple[float, float], weight: float) -> Score:
    def evaluate(c: Candidate) -> float:
        f, b = c.evaluation.objectives
        return weight * f / scale[0] + (1 - weight) * b / scale[1]

    return evaluate


def _scale(c: Candidate) -> tuple[float, float]:
    f, b = c.evaluation.objectives
    return max(1e-9, f), max(1e-9, b)


def _balanced(run: ExactRun, index: int) -> Genome:
    p = run.problem
    loads = [0.0] * len(p.instances)
    rng = run.random
    order = sorted(
        range(len(p.jobs)),
        key=lambda j: (
            p.jobs[j].release
            + rng.random() * (p.jobs[j].decode.duration + p.jobs[j].prefill.duration),
            j,
        ),
    )
    ms = [0] * (2 * len(order))
    for j in order:
        job = p.jobs[j]
        if index % 2:
            pair = min(
                run.legal[j],
                key=lambda v: (
                    loads[v[0]] + loads[v[1]] + job.kv_delay * (v[0] != v[1]),
                    rng.random(),
                ),
            )
        else:
            pair = rng.choice(run.legal[j])
        ms[2 * j : 2 * j + 2] = pair
        loads[pair[0]] += job.prefill.duration
        loads[pair[1]] += job.decode.duration
    return Genome(Genotype(tuple(ms), tuple(order + order)), (0.0,) * len(order))


def tiea(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Use TIEA's two individuals, dEAX, variable neighborhoods and FIFO memory."""
    parents = run.initial[:2] or [run.evaluate(_balanced(run, i), "tiea:init") for i in range(2)]
    scale = _scale(parents[0])
    score = _score(scale, 0.5)
    parents = [_descent(run, c, score, "tiea", cluster=False, trials=20) for c in parents]
    run.init_seconds = run.clock() - run.started
    best = min(parents, key=score)
    memory: deque[Candidate] = deque(parents, maxlen=5000)
    stale = 0
    while run.running():
        score = _score(scale, (run.steps % 5) / 4.0)
        initial = _assemble(run, parents[0].genotype, parents[1].genotype)
        child = run.evaluate(initial, "tiea:deax")
        if run.random.random() < 0.3:
            for _ in range(2):
                child = run.evaluate(_move(run, child, 1, cluster=False), "tiea:mutation")
            run.stats["mutations"] += 1
        child = _descent(run, child, score, "tiea", cluster=True, trials=20)
        child = _descent(run, child, score, "tiea", cluster=False, trials=20)
        memory.append(child)
        if score(child) < score(best):
            best = child
            stale = 0
        else:
            stale += 1
        nearest = min(_distance(child, c) for c in parents)
        if nearest > 0.1:
            pool = [*parents, child]
            cost = np.asarray([score(c) for c in pool])
            crowd = np.asarray(
                [
                    min(_distance(c, u) for j, u in enumerate(pool) if i != j)
                    for i, c in enumerate(pool)
                ]
            )
            utility = 0.55 * (cost.max() - cost) / max(float(np.ptp(cost)), 1e-12)
            utility += 0.45 * (crowd - crowd.min()) / max(float(np.ptp(crowd)), 1e-12)
            drop = int(np.argmin(utility))
            parents = [c for j, c in enumerate(pool) if j != drop]
            run.stats["population_updates"] += int(drop != 2)
        elif score(child) < score(min(parents, key=lambda c: _distance(c, child))):
            parents[min(range(2), key=lambda i: _distance(parents[i], child))] = child
            run.stats["population_updates"] += 1
        if stale >= 150:
            worse = max(range(2), key=lambda i: score(parents[i]))
            parents[worse] = run.random.choice(memory)
            stale = 0
            run.stats["memory_renewals"] += 1
        run.steps += 1
    diagnostics.update(population_size=len(parents), memory_size=len(memory), diversity_weight=0.45)


def _match(run: ExactRun, a: Genotype, b: Genotype) -> Genome:
    regions = len(run.problem.regions)
    ra = [run.problem.instances[ms].region for ms in a.ms[::2]]
    rb = [run.problem.instances[ms].region for ms in b.ms[::2]]
    overlap = np.zeros((regions, regions))
    np.add.at(overlap, (ra, rb), 1)
    left, right = linear_sum_assignment(overlap, maximize=True)
    # A match preserves the largest shared job groups. Retain a randomly sized
    # prefix of the best overlap matches, with the rest inherited from parent A.
    pairs = sorted(
        zip(left, right, strict=True),
        key=lambda pair: (-overlap[pair[0], pair[1]], int(pair[0]), int(pair[1])),
    )
    selected = {int(j) for _, j in pairs[: run.random.randint(1, len(pairs))]}
    donor = {j for j, r in enumerate(rb) if r in selected}
    ms = tuple(m for j in range(len(ra)) for m in (b if j in donor else a).ms[2 * j : 2 * j + 2])
    local_b = iter(j for j in b.os if j in donor)
    os = tuple(next(local_b) if j in donor else j for j in a.os)
    return Genome(Genotype(ms, os), (0.0,) * len(ra))


def _cooperate(pool: list[Candidate], score: Score, size: int) -> list[Candidate]:
    n = len(pool)
    diversity = [1.0] * n
    for i, j in combinations(range(n), 2):
        t = _distance(pool[i], pool[j])
        diversity[i] = min(t, diversity[i])
        diversity[j] = min(t, diversity[j])
    cost_order = sorted(range(n), key=lambda i: score(pool[i]))
    index_order = sorted(range(n), key=lambda i: -diversity[i])
    rank = {i: r for r, i in enumerate(index_order)}
    combined = sorted(range(1, n), key=lambda k: k + rank[cost_order[k]])
    return [pool[cost_order[0]], *(pool[cost_order[k]] for k in combined[: size - 1])]


def _cluster_initial(run: ExactRun) -> Genome:
    p = run.problem
    n = len(p.jobs)
    groups = min(n, len(p.regions))
    x = np.asarray(
        [
            (
                job.release,
                job.prefill.duration,
                job.decode.duration,
                job.prefill.vram,
                job.decode.vram,
            )
            for job in p.jobs
        ]
    )
    x = (x - x.mean(axis=0)) / np.maximum(np.ptp(x, axis=0), 1e-9)
    centers = x[run.rng.choice(n, size=groups, replace=False)].copy()
    for _ in range(8):
        labels = np.argmin(np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        for k in range(groups):
            if np.any(labels == k):
                centers[k] = x[labels == k].mean(axis=0)
    regions = run.rng.permutation(len(p.regions))
    workload = [0.0] * len(p.instances)
    order = sorted(range(n), key=lambda j: (labels[j], p.jobs[j].release, run.random.random()))
    paths = [0] * (2 * n)
    for j in order:
        run.ensure_time()
        r = int(regions[labels[j]])
        pairs = [pair for pair in run.legal[j] if p.instances[pair[0]].region == r]
        a, b = min(
            pairs or run.legal[j],
            key=lambda pair: (workload[pair[0]] + workload[pair[1]], run.random.random()),
        )
        paths[2 * j : 2 * j + 2] = [a, b]
        workload[a] += p.jobs[j].prefill.duration
        workload[b] += p.jobs[j].decode.duration
    run.stats["cluster_initializations"] += 1
    return Genome(Genotype(tuple(paths), tuple(order + order)), (0.0,) * n)


def bcms(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Evolve separate edge-assembly and group-matching populations with two-level VND."""
    size = 10
    seed = run.initial[0] if run.initial else run.evaluate(_cluster_initial(run), "bcms:init")
    scale = _scale(seed)
    score = _score(scale, 0.5)
    parents = run.initial[:size] or [
        seed,
        *(run.evaluate(_cluster_initial(run), "bcms:init") for _ in range(1, size)),
    ]
    run.init_seconds = run.clock() - run.started
    while run.running():
        score = _score(scale, (run.steps % 5) / 4.0)
        edge: list[Candidate] = []
        groups: list[Candidate] = []
        seen = {c.genotype for c in parents}
        for offspring, builder, name in ((edge, _assemble, "edges"), (groups, _match, "matching")):
            for _ in range(2 * size):
                a, b = run.random.sample(parents, 2)
                child = run.evaluate(builder(run, a.genotype, b.genotype), f"bcms:{name}")
                run.stats[f"{name}_crossovers"] += 1
                if child.genotype in seen:
                    continue
                child = _descent(run, child, score, "bcms", cluster=True, trials=6)
                child = _descent(run, child, score, "bcms", cluster=False, trials=6)
                seen.add(child.genotype)
                offspring.append(child)
                if len(offspring) == size:
                    break
        renewed = _cooperate([*parents, *edge, *groups], score, size)
        overlap = sum(min(_distance(c, p) for p in parents) <= 0.1 for c in renewed) / size
        if overlap > 0.7:
            for i in range(1, size):
                if run.random.random() < 0.5:
                    renewed[i] = run.evaluate(_cluster_initial(run), "bcms:reconstruction")
                    run.stats["reconstructions"] += 1
        parents = renewed
        run.steps += 1
        run.stats["cooperative_updates"] += 1
    diagnostics.update(population_size=size, cooperative_alpha=0.5, reconstruction_similarity=0.7)
