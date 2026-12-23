"""HRRA-inspired hierarchical route reconstruction matheuristic variant (Chen et al., IEEE TCYB 2026).

Adaptation boundary (disclosed transparently):
Original HRRA relies on electric-robot battery depletion and battery-swap interruptions
(CRRM + MILP2). Because geo-distributed LLM Prefill-Decode scheduling has no battery-swap
reset events, this variant retains HRRA's two-level hierarchical representation, variable
capacity-limit initialization (VLDIM) + MILP1, intra-unit DRRM, charging-independent TRRM
with NSGA-II selection, and final-iteration SRRM + MILP1 (fixing published Alg. 1 line 13's
sign flip), while mapping CRRM + MILP2 to a regional 900 s peak-demand / high-tariff boundary
prefix-suffix reconstruction with binary continuation penalty w_r.
"""

from __future__ import annotations

import warnings
from bisect import bisect_right
from typing import Any

import numpy as np
from scipy.optimize import (  # type: ignore[import-untyped]
    Bounds,
    LinearConstraint,
    OptimizeWarning,
    milp,
)

from geo_llm_scheduler.archive.pareto import dominates
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from research.baselines2026._baseline_common import ExactRun, Genome, select_indices

_POP_SIZE = 30
_THETA = 0.8736
_MILP_TIME_LIMIT = 0.12
_DRRM_2OPT_CAP = 6
_CRRM_SOL_CAP = 5
_SRRM_SOL_CAP = 5


def _by_region(run: ExactRun) -> tuple[dict[int, tuple[tuple[int, int], ...]], ...]:
    p = run.problem
    grouped: list[dict[int, tuple[tuple[int, int], ...]]] = []
    for pairs in run.legal:
        buckets: dict[int, list[tuple[int, int]]] = {}
        for pair in pairs:
            buckets.setdefault(p.instances[pair[0]].region, []).append(pair)
        grouped.append({r: tuple(v) for r, v in buckets.items()})
    return tuple(grouped)


def _job_energy(p: ProblemInstance, job_idx: int, pair: tuple[int, int]) -> float:
    j = p.jobs[job_idx]
    return (
        (p.floor_kw(pair[0]) + p.load_kw(2 * job_idx, pair[0])) * j.prefill.duration
        + (p.floor_kw(pair[1]) + p.load_kw(2 * job_idx + 1, pair[1])) * j.decode.duration
    ) / 3600.0


def _tariff_at(p: ProblemInstance, r: int, t: float) -> float:
    tariffs = p.regions[r].tariffs
    starts = [seg.start for seg in tariffs]
    idx = max(0, min(len(tariffs) - 1, bisect_right(starts, t) - 1))
    return tariffs[idx].price


def _block_cost_matrix(
    run: ExactRun,
    blocks: list[list[int]],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    flow_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build heterogeneous block-region feasibility mask and cost matrix T[b, r]."""
    p = run.problem
    n_b = len(blocks)
    n_r = len(p.regions)
    mach_cnt = [max(1, sum(1 for m in p.instances if m.region == r)) for r in range(n_r)]
    feasible = np.zeros((n_b, n_r), dtype=bool)
    costs = np.full((n_b, n_r), 1e6, dtype=float)

    for bi, blk in enumerate(blocks):
        for r in range(n_r):
            if all(r in by_region[j] for j in blk):
                feasible[bi, r] = True
                t_sum = 0.0
                e_sum = 0.0
                for j in blk:
                    job = p.jobs[j]
                    best_pd = min(
                        by_region[j][r],
                        key=lambda pd: (
                            job.prefill.duration + job.decode.duration + (job.kv_delay if pd[0] != pd[1] else 0.0)
                        ),
                    )
                    t_sum += (
                        job.prefill.duration
                        + job.decode.duration
                        + (job.kv_delay if best_pd[0] != best_pd[1] else 0.0)
                    ) / mach_cnt[r]
                    e_sum += _job_energy(p, j, best_pd) * _tariff_at(p, r, job.release)
                costs[bi, r] = flow_weight * t_sum + (1.0 - flow_weight) * (
                    e_sum * 100.0 + 0.05 * p.regions[r].demand_rate * len(blk)
                )
    return feasible, costs


def _solve_milp1(
    run: ExactRun,
    feasible: np.ndarray,
    costs: np.ndarray,
) -> list[int] | None:
    """Heterogeneous MILP1 (Main Eq. 2a-2d): assign blocks to legal regions minimizing max weighted load."""
    n_b, n_r = feasible.shape
    if n_b == 0:
        return []
    if not np.all(feasible.any(axis=1)):
        return None
    run.ensure_time()
    rem = run.deadline - run.clock()
    if rem <= 0.005:
        return None

    n_vars = n_b * n_r + 1
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[-1] = 1.0  # min C_max

    integrality = np.ones(n_vars, dtype=int)
    integrality[-1] = 0
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    ub[-1] = np.inf
    for b in range(n_b):
        for r in range(n_r):
            if not feasible[b, r]:
                ub[b * n_r + r] = 0.0

    # Constraints: (2b) sum_r z_{b,r} == 1; (2c-2d) sum_b T_{b,r} z_{b,r} - C_max <= 0.
    a_mat = np.zeros((n_b + n_r, n_vars), dtype=float)
    c_lo = np.full(n_b + n_r, -np.inf, dtype=float)
    c_hi = np.zeros(n_b + n_r, dtype=float)
    for b in range(n_b):
        a_mat[b, b * n_r : (b + 1) * n_r] = 1.0
        c_lo[b] = 1.0
        c_hi[b] = 1.0
    for r in range(n_r):
        for b in range(n_b):
            if feasible[b, r]:
                a_mat[n_b + r, b * n_r + r] = costs[b, r]
        a_mat[n_b + r, -1] = -1.0
        c_hi[n_b + r] = 0.0

    run.stats["milp1_solves"] += 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=OptimizeWarning)
        res = milp(
            c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, c_lo, c_hi),
            options={"time_limit": min(_MILP_TIME_LIMIT, rem - 0.002), "threads": 1, "mip_rel_gap": 0.01},
        )
    run.ensure_time()
    if res.x is None:
        return None
    z = np.asarray(res.x[: n_b * n_r]).reshape(n_b, n_r)
    assign: list[int] = []
    for b in range(n_b):
        r = int(np.argmax(z[b]))
        if not feasible[b, r]:
            return None
        assign.append(r)
    run.stats["milp1_feasible"] += 1
    return assign


def _solve_milp2(
    run: ExactRun,
    feasible: np.ndarray,
    costs: np.ndarray,
    t_init: np.ndarray,
    peak_penalty: np.ndarray,
) -> list[int] | None:
    """HRRA-V MILP2 (Main Eq. 3a-3d): reassign post-boundary blocks with binary continuation penalty w_r."""
    n_b, n_r = feasible.shape
    if n_b == 0:
        return []
    if not np.all(feasible.any(axis=1)):
        return None
    run.ensure_time()
    rem = run.deadline - run.clock()
    if rem <= 0.005:
        return None

    # Variables: z_{b,r} (n_b * n_r), w_r (n_r), C_max (1).
    z_cnt = n_b * n_r
    n_vars = z_cnt + n_r + 1
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[-1] = 1.0  # min C_max

    integrality = np.ones(n_vars, dtype=int)
    integrality[-1] = 0
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    ub[-1] = np.inf
    for b in range(n_b):
        for r in range(n_r):
            if not feasible[b, r]:
                ub[b * n_r + r] = 0.0

    # Constraints:
    # (3b) sum_r z_{b,r} == 1
    # (3c) sum_b z_{b,r} - n_b * w_r <= 0
    # (3d) sum_b T_{b,r} z_{b,r} + peak_penalty_r * w_r - C_max <= -t_init_r
    rows = n_b + 2 * n_r
    a_mat = np.zeros((rows, n_vars), dtype=float)
    c_lo = np.full(rows, -np.inf, dtype=float)
    c_hi = np.zeros(rows, dtype=float)
    for b in range(n_b):
        a_mat[b, b * n_r : (b + 1) * n_r] = 1.0
        c_lo[b] = 1.0
        c_hi[b] = 1.0
    for r in range(n_r):
        row_c = n_b + r
        for b in range(n_b):
            if feasible[b, r]:
                a_mat[row_c, b * n_r + r] = 1.0
        a_mat[row_c, z_cnt + r] = -float(n_b)
        c_hi[row_c] = 0.0

        row_d = n_b + n_r + r
        for b in range(n_b):
            if feasible[b, r]:
                a_mat[row_d, b * n_r + r] = costs[b, r]
        a_mat[row_d, z_cnt + r] = float(peak_penalty[r])
        a_mat[row_d, -1] = -1.0
        c_hi[row_d] = -float(t_init[r])

    run.stats["milp2_solves"] += 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=OptimizeWarning)
        res = milp(
            c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, c_lo, c_hi),
            options={"time_limit": min(_MILP_TIME_LIMIT, rem - 0.002), "threads": 1, "mip_rel_gap": 0.01},
        )
    run.ensure_time()
    if res.x is None:
        return None
    z = np.asarray(res.x[:z_cnt]).reshape(n_b, n_r)
    assign: list[int] = []
    for b in range(n_b):
        r = int(np.argmax(z[b]))
        if not feasible[b, r]:
            return None
        assign.append(r)
    run.stats["milp2_feasible"] += 1
    return assign


def _build_genome_from_region_seqs(
    run: ExactRun,
    reg_seqs: list[list[int]],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    flow_weight: float,
    existing_ms: tuple[int, ...] | None = None,
) -> Genome:
    """Materialize a legal Genotype(ms, os) from per-region ordered job lists."""
    p = run.problem
    n = len(p.jobs)
    ms = [0] * (2 * n)
    m_load = [0.0] * len(p.instances)
    events: list[tuple[float, int, int]] = []

    for r, seq in enumerate(reg_seqs):
        for idx, j in enumerate(seq):
            job = p.jobs[j]
            pairs = by_region[j][r]
            if existing_ms is not None and (existing_ms[2 * j], existing_ms[2 * j + 1]) in pairs:
                pair = (existing_ms[2 * j], existing_ms[2 * j + 1])
            else:
                pair = min(
                    pairs,
                    key=lambda pd: (
                        flow_weight
                        * (m_load[pd[0]] + m_load[pd[1]] + (job.kv_delay if pd[0] != pd[1] else 0.0))
                        + (1.0 - flow_weight) * _job_energy(p, j, pd) * 100.0,
                        run.random.random(),
                    ),
                )
            ms[2 * j] = pair[0]
            ms[2 * j + 1] = pair[1]
            st_p = max(m_load[pair[0]], job.release)
            en_p = st_p + job.prefill.duration
            m_load[pair[0]] = en_p
            st_d = max(m_load[pair[1]], en_p + (job.kv_delay if pair[0] != pair[1] else 0.0))
            m_load[pair[1]] = st_d + job.decode.duration
            events.append((st_p + idx * 1e-6, 0, j))
            events.append((st_d + idx * 1e-6, 1, j))

    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return Genome(Genotype(tuple(ms), tuple(j for _, _, j in events)), (0.0,) * n)


def _extract_region_seqs(p: ProblemInstance, cand: Candidate) -> list[list[int]]:
    seqs: list[list[int]] = [[] for _ in p.regions]
    seen: set[int] = set()
    for j in cand.genotype.os:
        if j not in seen:
            seen.add(j)
            r = p.instances[cand.genotype.ms[2 * j]].region
            seqs[r].append(j)
    return seqs


def _vldim(
    run: ExactRun, by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...]
) -> list[Candidate]:
    """Algorithm 2 (VLDIM) variant: linearly varying block-capacity limits Q_p + heterogeneous MILP1."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    n_reg = len(p.regions)
    durs = [j.prefill.duration + j.decode.duration for j in p.jobs]
    q_base = max(sum(durs) / max(n_reg, 1), max(durs))
    pop: list[Candidate] = []

    for idx in range(1, _POP_SIZE + 1):
        run.ensure_time()
        q_p = q_base * (1.0 - (1.0 - _THETA) * idx / _POP_SIZE)
        flow_w = (idx - 1) / max(1, _POP_SIZE - 1)
        unvisited = set(range(n))
        blocks: list[list[int]] = []

        while unvisited:
            seed_j = min(unvisited, key=lambda j: (p.jobs[j].release, rng.random()))
            unvisited.remove(seed_j)
            blk = [seed_j]
            common_rs = set(by_region[seed_j].keys())
            load = durs[seed_j]
            cur_rel = p.jobs[seed_j].release
            while unvisited:
                compat = [
                    j
                    for j in unvisited
                    if (common_rs & set(by_region[j].keys())) and load + durs[j] <= q_p
                ]
                if not compat:
                    break
                nxt = min(compat, key=lambda j: (abs(p.jobs[j].release - cur_rel), rng.random()))
                unvisited.remove(nxt)
                blk.append(nxt)
                common_rs &= set(by_region[nxt].keys())
                load += durs[nxt]
                cur_rel = p.jobs[nxt].release
            blocks.append(blk)

        # Ensure at least n_reg blocks by splitting longest block (Algorithm 2 lines 22-27).
        while len(blocks) < n_reg:
            splittable = [i for i, b in enumerate(blocks) if len(b) >= 2]
            if not splittable:
                break
            bi = max(splittable, key=lambda i: sum(durs[j] for j in blocks[i]))
            blk = blocks.pop(bi)
            mid = len(blk) // 2
            blocks.append(blk[:mid])
            blocks.append(blk[mid:])

        feasible, costs = _block_cost_matrix(run, blocks, by_region, flow_w)
        assign = _solve_milp1(run, feasible, costs)
        reg_seqs: list[list[int]] = [[] for _ in range(n_reg)]
        if assign is not None:
            for blk, r in zip(blocks, assign, strict=True):
                reg_seqs[r].extend(blk)
        else:
            for blk in blocks:
                for j in blk:
                    reg_seqs[rng.choice(tuple(by_region[j].keys()))].append(j)
        genome = _build_genome_from_region_seqs(run, reg_seqs, by_region, flow_w)
        pop.append(run.evaluate(genome, "hrra:vldim"))
    return pop


def _drrm(
    run: ExactRun,
    cand: Candidate,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Candidate:
    """Algorithm 3 (DRRM) variant: energy/duration descending reorder + 2-opt with OR acceptance."""
    p = run.problem
    rng = run.random
    reg_seqs = _extract_region_seqs(p, cand)
    non_empty = [r for r, seq in enumerate(reg_seqs) if len(seq) >= 2]
    if not non_empty:
        return cand
    best = cand
    r_pick = rng.choice(non_empty)

    # Step 1: Descending energy/duration reordering inside chosen region.
    reordered = [list(s) for s in reg_seqs]
    reordered[r_pick].sort(
        key=lambda j: (
            _job_energy(p, j, (cand.genotype.ms[2 * j], cand.genotype.ms[2 * j + 1])),
            p.jobs[j].prefill.duration + p.jobs[j].decode.duration,
        ),
        reverse=True,
    )
    if reordered[r_pick] != reg_seqs[r_pick]:
        run.ensure_time()
        g1 = _build_genome_from_region_seqs(run, reordered, by_region, 0.5, cand.genotype.ms)
        t1 = run.evaluate(g1, "hrra:drrm_reorder")
        run.stats["drrm_calls"] += 1
        if (
            t1.evaluation.flow < best.evaluation.flow - 1e-9
            or t1.evaluation.bill < best.evaluation.bill - 1e-9
        ):
            best = t1
            reg_seqs = reordered
            run.stats["drrm_improvements"] += 1

    # Step 2: Bounded 2-opt sub-sequence reversal inside chosen region.
    seq = reg_seqs[r_pick]
    if len(seq) >= 2:
        for _ in range(min(_DRRM_2OPT_CAP, len(seq))):
            run.ensure_time()
            i, k = sorted(rng.sample(range(len(seq)), 2))
            if i == k:
                continue
            cand_seqs = [list(s) for s in reg_seqs]
            cand_seqs[r_pick][i : k + 1] = reversed(cand_seqs[r_pick][i : k + 1])
            g2 = _build_genome_from_region_seqs(run, cand_seqs, by_region, 0.5, best.genotype.ms)
            t2 = run.evaluate(g2, "hrra:drrm_2opt")
            run.stats["drrm_calls"] += 1
            if (
                t2.evaluation.flow < best.evaluation.flow - 1e-9
                or t2.evaluation.bill < best.evaluation.bill - 1e-9
            ):
                best = t2
                reg_seqs = cand_seqs
                seq = reg_seqs[r_pick]
                run.stats["drrm_improvements"] += 1
    return best


def _front1(pop: list[Candidate]) -> list[Candidate]:
    return [c for i, c in enumerate(pop) if not any(i != j and dominates(o, c) for j, o in enumerate(pop))]


def _env_select(pool: list[Candidate], size: int) -> list[Candidate]:
    unique: list[Candidate] = []
    seen: set[Genotype] = set()
    for c in pool:
        if c.genotype not in seen:
            seen.add(c.genotype)
            unique.append(c)
    if len(unique) <= size:
        return unique
    vals = np.asarray([c.evaluation.objectives for c in unique], dtype=float)
    chosen, _, _ = select_indices(vals, size)
    return [unique[i] for i in chosen]


def _trrm(
    run: ExactRun,
    pop: list[Candidate],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> list[Candidate]:
    """Algorithm 4 (TRRM, charging-independent): 50% TaskExchange / 50% TaskReallocation on F1 + NSGA-II select."""
    p = run.problem
    rng = run.random
    n_reg = len(p.regions)
    if n_reg < 2:
        return pop
    f1 = _front1(pop)
    offspring: list[Candidate] = []
    for sol in f1:
        run.ensure_time()
        reg_seqs = _extract_region_seqs(p, sol)
        non_empty = [r for r in range(n_reg) if reg_seqs[r]]
        if not non_empty:
            continue
        if rng.random() <= 0.5 and len(non_empty) >= 2:
            # TaskExchange between two distinct regions.
            rx, ry = rng.sample(non_empty, 2)
            cand_x = [j for j in reg_seqs[rx] if ry in by_region[j]]
            cand_y = [j for j in reg_seqs[ry] if rx in by_region[j]]
            if cand_x and cand_y:
                jx = rng.choice(cand_x)
                jy = rng.choice(cand_y)
                ix = reg_seqs[rx].index(jx)
                iy = reg_seqs[ry].index(jy)
                reg_seqs[rx][ix] = jy
                reg_seqs[ry][iy] = jx
                g = _build_genome_from_region_seqs(run, reg_seqs, by_region, 0.5, sol.genotype.ms)
                offspring.append(run.evaluate(g, "hrra:trrm_exch"))
                run.stats["trrm_exchanges"] += 1
        else:
            # TaskReallocation from higher-completion/load region to shorter one.
            reg_end = [
                max((sol.schedule.end(p, 2 * j + 1) for j in reg_seqs[r]), default=0.0)
                for r in range(n_reg)
            ]
            r_hi = max(non_empty, key=lambda r: reg_end[r])
            r_lo = min((r for r in range(n_reg) if r != r_hi), key=lambda r: reg_end[r])
            movable = [j for j in reg_seqs[r_hi] if r_lo in by_region[j]]
            if movable:
                jm = rng.choice(movable)
                reg_seqs[r_hi].remove(jm)
                reg_seqs[r_lo].insert(rng.randrange(len(reg_seqs[r_lo]) + 1), jm)
                g = _build_genome_from_region_seqs(run, reg_seqs, by_region, 0.5, sol.genotype.ms)
                offspring.append(run.evaluate(g, "hrra:trrm_realloc"))
                run.stats["trrm_reallocs"] += 1
    return _env_select([*pop, *offspring], _POP_SIZE)


def _crrm_peak_variant(
    run: ExactRun,
    f1: list[Candidate],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> list[Candidate]:
    """Algorithm 5 + MILP2 (H1-b variant): split at peak 900s window boundary, reassign tail blocks via MILP2."""
    p = run.problem
    rng = run.random
    n_reg = len(p.regions)
    durs = [j.prefill.duration + j.decode.duration for j in p.jobs]
    targets = f1 if len(f1) <= _CRRM_SOL_CAP else rng.sample(f1, _CRRM_SOL_CAP)
    results: list[Candidate] = []

    for sol in targets:
        run.ensure_time()
        reg_seqs = _extract_region_seqs(p, sol)
        pre_seqs: list[list[int]] = [[] for _ in range(n_reg)]
        post_pool: list[int] = []
        t_init = np.zeros(n_reg, dtype=float)
        peak_pen = np.zeros(n_reg, dtype=float)

        for r in range(n_reg):
            wins = sol.evaluation.windows[r]
            if not wins or not reg_seqs[r]:
                continue
            peak_w = int(np.argmax(wins))
            split_t = float(peak_w * 900.0)
            peak_pen[r] = float(p.regions[r].demand_rate * wins[peak_w]) * 0.15
            for j in reg_seqs[r]:
                if sol.schedule.starts[2 * j] < split_t:
                    pre_seqs[r].append(j)
                else:
                    post_pool.append(j)
            t_init[r] = max(
                (sol.schedule.end(p, 2 * j + 1) for j in pre_seqs[r]), default=0.0
            ) * 0.5

        if len(post_pool) < 2:
            continue

        # Partition extracted tail pool into compatibility-safe blocks sorted by release time.
        post_pool.sort(key=lambda j: (p.jobs[j].release, j))
        blk_cap = max(2, len(post_pool) // max(2 * n_reg, 2))
        blocks: list[list[int]] = []
        cur_blk: list[int] = []
        cur_rs: set[int] = set()
        for j in post_pool:
            j_rs = set(by_region[j].keys())
            if cur_blk and (len(cur_blk) >= blk_cap or not (cur_rs & j_rs)):
                blocks.append(cur_blk)
                cur_blk = [j]
                cur_rs = set(j_rs)
            else:
                cur_blk.append(j)
                cur_rs = j_rs if not cur_rs else (cur_rs & j_rs)
        if cur_blk:
            blocks.append(cur_blk)

        flow_w = rng.choice((0.25, 0.5, 0.75))
        feasible, costs = _block_cost_matrix(run, blocks, by_region, flow_w)
        assign = _solve_milp2(run, feasible, costs, t_init, peak_pen)
        if assign is None:
            continue
        new_seqs = [list(s) for s in pre_seqs]
        for blk, r in zip(blocks, assign, strict=True):
            # Sort tail block descending by duration (DRRM step inside CRRM) before appending.
            blk_sorted = sorted(blk, key=lambda j: durs[j], reverse=True)
            new_seqs[r].extend(blk_sorted)
        g = _build_genome_from_region_seqs(run, new_seqs, by_region, flow_w, sol.genotype.ms)
        trial = run.evaluate(g, "hrra:crrm_milp2")
        run.stats["crrm_evals"] += 1
        results.append(trial)
    return results


def _srrm(
    run: ExactRun,
    f1: list[Candidate],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> list[Candidate]:
    """Algorithm 6 (SRRM): split longest regional block into two balanced parts and reallocate via MILP1."""
    p = run.problem
    rng = run.random
    n_reg = len(p.regions)
    durs = [j.prefill.duration + j.decode.duration for j in p.jobs]
    targets = f1 if len(f1) <= _SRRM_SOL_CAP else rng.sample(f1, _SRRM_SOL_CAP)
    results: list[Candidate] = []

    for sol in targets:
        run.ensure_time()
        reg_seqs = _extract_region_seqs(p, sol)
        # Decompose each region's sequence into contiguous legal-compatible sub-blocks.
        blocks: list[list[int]] = []
        for seq in reg_seqs:
            if not seq:
                continue
            chunk = max(2, len(seq) // 2)
            for i in range(0, len(seq), chunk):
                blocks.append(seq[i : i + chunk])
        splittable = [i for i, b in enumerate(blocks) if len(b) >= 2]
        if not splittable:
            continue

        # Identify longest block and greedily peel from tail to minimize |T1 - T2| (Alg. 6 lines 18-31).
        longest_i = max(splittable, key=lambda i: sum(durs[j] for j in blocks[i]))
        longest = blocks.pop(longest_i)
        total_d = sum(durs[j] for j in longest)
        best_cut = 1
        best_diff = float("inf")
        acc = 0.0
        for cut in range(1, len(longest)):
            acc += durs[longest[cut - 1]]
            diff = abs(acc - (total_d - acc))
            if diff < best_diff:
                best_diff = diff
                best_cut = cut
        blocks.append(longest[:best_cut])
        blocks.append(longest[best_cut:])

        feasible, costs = _block_cost_matrix(run, blocks, by_region, 0.5)
        assign = _solve_milp1(run, feasible, costs)
        if assign is None:
            continue
        new_seqs: list[list[int]] = [[] for _ in range(n_reg)]
        for blk, r in zip(blocks, assign, strict=True):
            new_seqs[r].extend(blk)
        g = _build_genome_from_region_seqs(run, new_seqs, by_region, 0.5, sol.genotype.ms)
        trial = run.evaluate(g, "hrra:srrm_milp1")
        run.stats["srrm_evals"] += 1
        results.append(trial)
    return results


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Run HRRA-inspired hierarchical reconstruction matheuristic (Algorithm 1 with fixed SRRM trigger)."""
    by_region = _by_region(run)
    pop: list[Candidate] = []
    srrm_triggered = 0

    try:
        # Algorithm 1 Lines 1-4: VLDIM + MILP1 initialization + initial DRRM pass.
        pop = _vldim(run, by_region)
        run.init_seconds = run.clock() - run.started
        pop = [_drrm(run, c, by_region) for c in pop[: min(len(pop), 8)]] + pop[min(len(pop), 8) :]

        loop_start = run.clock()
        iters = 0
        while run.running():
            # Line 7: Layer-2 DRRM on population subset.
            drrm_picks = run.random.sample(range(len(pop)), min(len(pop), 6))
            for idx in drrm_picks:
                run.ensure_time()
                pop[idx] = _drrm(run, pop[idx], by_region)

            # Line 8: TRRM (charging-independent TaskExchange / TaskReallocation + NSGA-II selection).
            pop = _trrm(run, pop, by_region)

            # Lines 9-10: Peak-boundary CRRM + MILP2 variant on F1.
            f1 = _front1(pop)
            crrm_out = _crrm_peak_variant(run, f1, by_region)

            iters += 1
            now = run.clock()
            iter_time = max(1e-6, (now - loop_start) / iters)
            remaining = run.deadline - now

            # Lines 13-15 (fixed sign flip vs published Alg. 1 line 13): run SRRM on final iteration.
            final_wall = remaining <= 1.2 * iter_time
            final_step = run.max_steps is not None and run.steps + 1 >= run.max_steps
            srrm_out: list[Candidate] = []
            if final_wall or final_step:
                srrm_out = _srrm(run, _front1([*pop, *crrm_out]), by_region)
                srrm_triggered += 1

            # Line 16: NSGA-II environmental selection.
            pop = _env_select([*pop, *crrm_out, *srrm_out], _POP_SIZE)
            run.steps += 1
    finally:
        diagnostics.update(
            variant="hrra_inspired_peak_boundary_crrm",
            pop_size=_POP_SIZE,
            theta=_THETA,
            srrm_triggered=srrm_triggered,
        )
