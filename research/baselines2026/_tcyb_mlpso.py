"""Matrix-learning particle swarm optimization adapted from Qian et al. (IEEE TCYB 2026)."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

import numpy as np

from geo_llm_scheduler.archive.pareto import dominates
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from research.baselines2026._baseline_common import ExactRun, Genome

_SWARM_SIZE = 40
_C = 1.49
_W_MAX = 0.9
_W_MIN = 0.4
_DSLS_I = 10
_M = 2
_RELOC_ITERS_CAP = 6


@dataclass(frozen=True)
class _MatrixRep:
    """Sparse representation mathematically identical to binary matrices (X^c, X^{ta})."""

    seq: tuple[int, ...]
    edges: frozenset[tuple[int, int]]
    adj: tuple[tuple[int, ...], ...]
    alloc: tuple[int, ...]


def _encode_matrix(
    genotype: Genotype, n: int, path_to_idx: dict[tuple[int, int], int]
) -> _MatrixRep:
    """Convert Genotype(ms, os) into MLPSO's (X^c, X^{ta}) representation."""
    seen = [0] * n
    seq_list = [0]
    for j in genotype.os:
        if seen[j] == 0:
            seq_list.append(j + 1)
            seen[j] = 1
        else:
            seq_list.append(n + 1 + j)
    seq = tuple(seq_list)
    edge_set: set[tuple[int, int]] = set()
    adj_lists: list[list[int]] = [[] for _ in range(2 * n + 1)]
    for u, v in zip(seq, seq[1:], strict=False):
        a, b = (u, v) if u < v else (v, u)
        edge_set.add((a, b))
        adj_lists[u].append(v)
        adj_lists[v].append(u)
    alloc = tuple(path_to_idx[(genotype.ms[2 * j], genotype.ms[2 * j + 1])] for j in range(n))
    return _MatrixRep(
        seq=seq,
        edges=frozenset(edge_set),
        adj=tuple(tuple(nbrs) for nbrs in adj_lists),
        alloc=alloc,
    )


def hamming_distance(a: _MatrixRep, b: _MatrixRep) -> int:
    """Compute exact MLPSO Hamming distance Eqs. (13)-(15) in O(n) via symmetric difference."""
    d_c = 2 * len(a.edges ^ b.edges)
    d_ta = 2 * sum(x != y for x, y in zip(a.alloc, b.alloc, strict=True))
    return d_c + d_ta


def _by_region(run: ExactRun) -> tuple[dict[int, tuple[tuple[int, int], ...]], ...]:
    p = run.problem
    grouped: list[dict[int, tuple[tuple[int, int], ...]]] = []
    for pairs in run.legal:
        buckets: dict[int, list[tuple[int, int]]] = {}
        for pair in pairs:
            buckets.setdefault(p.instances[pair[0]].region, []).append(pair)
        grouped.append({r: tuple(v) for r, v in buckets.items()})
    return tuple(grouped)


def _tariff_price(problem: ProblemInstance, region: int, at: float) -> float:
    tariffs = problem.regions[region].tariffs
    starts = [t.start for t in tariffs]
    idx = max(0, min(len(tariffs) - 1, bisect_right(starts, at) - 1))
    return tariffs[idx].price


def _update_archive(
    archive: list[tuple[Candidate, _MatrixRep]], cand: Candidate, rep: _MatrixRep
) -> bool:
    for existing, _ in archive:
        if existing.genotype == cand.genotype and existing.schedule.starts == cand.schedule.starts:
            return False
        if dominates(existing, cand):
            return False
    archive[:] = [(c, r) for c, r in archive if not dominates(cand, c)]
    archive.append((cand, rep))
    return True


def _select_sbest(
    run: ExactRun, rep: _MatrixRep, archive: list[tuple[Candidate, _MatrixRep]]
) -> _MatrixRep:
    """Section III-C.1: select random exemplar among floor(|A| / (2M)) nearest archive members."""
    pool_size = max(len(archive) // (2 * _M), 1)
    ranked = sorted(range(len(archive)), key=lambda i: hamming_distance(rep, archive[i][1]))
    chosen = run.random.choice(ranked[:pool_size])
    return archive[chosen][1]


def _construct_position(
    run: ExactRun,
    rep: _MatrixRep,
    v_c: np.ndarray,
    v_ta: np.ndarray,
    all_paths: tuple[tuple[int, int], ...],
    legal_idx: tuple[tuple[int, ...], ...],
) -> Genome:
    """Section III-C.2 Eqs. (21)-(37): 3-tier velocity/position/feasible constructive update."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    obj_b = rng.randrange(2)

    avail_set: set[int] = set(range(1, n + 1))
    avail_list: list[int] = list(range(1, n + 1))
    last = 0
    m_load = [0.0] * len(p.instances)
    p_end = [0.0] * n
    chosen_path = [-1] * n
    os_out: list[int] = []

    for _ in range(2 * n):
        run.ensure_time()
        alpha = rng.random()
        row_vc = v_c[last]
        u_v = [u for u in avail_list if row_vc[u] >= alpha]
        if u_v:
            u_c = u_v
            run.stats["construct_c_vel"] += 1
        else:
            u_x = [u for u in rep.adj[last] if u in avail_set]
            if u_x:
                u_c = u_x
                run.stats["construct_c_pos"] += 1
            else:
                u_c = avail_list
                run.stats["construct_c_all"] += 1

        # Heuristic h^1 (Eqs. 26-27 analog): prioritize highest urgency / earliest readiness.
        def h1_key(u: int) -> tuple[float, int]:
            if u <= n:
                j = u - 1
                job = p.jobs[j]
                return (job.release + job.prefill.duration + job.decode.duration, u)
            j = u - 1 - n
            job = p.jobs[j]
            return (p_end[j] + job.decode.duration, u)

        u_sel = min(u_c, key=h1_key)
        avail_set.remove(u_sel)
        avail_list.remove(u_sel)

        if u_sel <= n:
            j = u_sel - 1
            job = p.jobs[j]
            beta = rng.random()
            row_vta = v_ta[j]
            leg = legal_idx[j]
            u_va = [k for k in leg if row_vta[k] >= beta]
            if u_va:
                u_a = u_va
                run.stats["construct_a_vel"] += 1
            else:
                cur_k = rep.alloc[j]
                if cur_k in leg:
                    u_a = [cur_k]
                    run.stats["construct_a_pos"] += 1
                else:
                    u_a = list(leg)
                    run.stats["construct_a_all"] += 1

            # Heuristic h^{2,b} (Eqs. 28-29 analog): minimize estimated Flow (b=0) or Bill (b=1) increment.
            def h2_key(k: int) -> tuple[float, int]:
                pm, dm = all_paths[k]
                st_p = max(m_load[pm], job.release)
                en_p = st_p + job.prefill.duration
                kv = job.kv_delay if pm != dm else 0.0
                st_d = max(m_load[dm], en_p + kv)
                en_d = st_d + job.decode.duration
                if obj_b == 0:
                    return (en_d - job.release, k)
                r = p.instances[pm].region
                price_p = _tariff_price(p, r, st_p)
                price_d = _tariff_price(p, r, st_d)
                ep = (p.floor_kw(pm) + p.load_kw(2 * j, pm)) * job.prefill.duration * price_p / 3600.0
                ed = (p.floor_kw(dm) + p.load_kw(2 * j + 1, dm)) * job.decode.duration * price_d / 3600.0
                return (ep + ed + 1e-4 * p.regions[r].demand_rate, k)

            k_sel = min(u_a, key=h2_key)
            chosen_path[j] = k_sel
            pm, _ = all_paths[k_sel]
            en_p = max(m_load[pm], job.release) + job.prefill.duration
            m_load[pm] = en_p
            p_end[j] = en_p
            avail_set.add(n + 1 + j)
            avail_list.append(n + 1 + j)
            os_out.append(j)
        else:
            j = u_sel - 1 - n
            job = p.jobs[j]
            pm, dm = all_paths[chosen_path[j]]
            kv = job.kv_delay if pm != dm else 0.0
            m_load[dm] = max(m_load[dm], p_end[j] + kv) + job.decode.duration
            os_out.append(j)
        last = u_sel

    ms = [0] * (2 * n)
    for j in range(n):
        pm, dm = all_paths[chosen_path[j]]
        ms[2 * j] = pm
        ms[2 * j + 1] = dm
    return Genome(Genotype(tuple(ms), tuple(os_out)), (0.0,) * n)


def _task_relocate(
    run: ExactRun,
    cand: Candidate,
    obj_b: int,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Candidate:
    """DSLS Objective-space operator (Fig. 4): Case 1 intra-region Decode move, Case 2 inter-region PD transfer."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    n_reg = len(p.regions)
    iters = min(max(1, (2 * n) // max(n_reg, 1)), _RELOC_ITERS_CAP)
    cur = cand
    for _ in range(iters):
        run.ensure_time()
        g, s = cur.genotype, cur.schedule
        reg_jobs: list[list[int]] = [[] for _ in range(n_reg)]
        reg_val = [0.0] * n_reg
        for j, job in enumerate(p.jobs):
            r = p.instances[g.ms[2 * j]].region
            reg_jobs[r].append(j)
            if obj_b == 0:
                reg_val[r] += s.end(p, 2 * j + 1) - job.release
        if obj_b == 1:
            for r in range(n_reg):
                reg_val[r] = cur.evaluation.demand[r] + sum(
                    (p.floor_kw(g.ms[2 * j]) + p.load_kw(2 * j, g.ms[2 * j])) * p.jobs[j].prefill.duration
                    + (p.floor_kw(g.ms[2 * j + 1]) + p.load_kw(2 * j + 1, g.ms[2 * j + 1])) * p.jobs[j].decode.duration
                    for j in reg_jobs[r]
                ) / 3600.0
        non_empty = [r for r in range(n_reg) if reg_jobs[r]]
        if not non_empty:
            break
        r_max = max(non_empty, key=lambda r: reg_val[r])
        r_min = min(range(n_reg), key=lambda r: reg_val[r])

        best_trial = cur
        # Case 1: Move a Decode op inside r_max after its Prefill.
        j1 = rng.choice(reg_jobs[r_max])
        idxs = [i for i, v in enumerate(g.os) if v == j1]
        p_idx, d_idx = idxs[0], idxs[1]
        if p_idx + 1 < len(g.os):
            os1 = list(g.os)
            os1.pop(d_idx)
            new_d = rng.randrange(p_idx + 1, len(os1) + 1)
            os1.insert(new_d, j1)
            t1 = run.evaluate(Genome(Genotype(g.ms, tuple(os1)), (0.0,) * n), "mlpso:reloc_c1")
            run.stats["dsls_relocate_c1"] += 1
            if t1.evaluation.objectives[obj_b] < best_trial.evaluation.objectives[obj_b] - 1e-9:
                best_trial = t1

        # Case 2: Transfer a PD job from r_max to r_min (if legal in r_min).
        if r_min != r_max:
            movable = [j for j in reg_jobs[r_max] if r_min in by_region[j]]
            if movable:
                j2 = rng.choice(movable)
                ms2 = list(g.ms)
                ms2[2 * j2 : 2 * j2 + 2] = rng.choice(by_region[j2][r_min])
                os2 = [v for v in g.os if v != j2]
                p_ins = rng.randrange(len(os2) + 1)
                os2.insert(p_ins, j2)
                d_ins = rng.randrange(p_ins + 1, len(os2) + 1)
                os2.insert(d_ins, j2)
                t2 = run.evaluate(Genome(Genotype(tuple(ms2), tuple(os2)), (0.0,) * n), "mlpso:reloc_c2")
                run.stats["dsls_relocate_c2"] += 1
                if t2.evaluation.objectives[obj_b] < best_trial.evaluation.objectives[obj_b] - 1e-9:
                    best_trial = t2

        if best_trial is cur:
            break
        cur = best_trial
    return cur


def _route_crossover(
    run: ExactRun,
    cand: Candidate,
    rep: _MatrixRep,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Candidate | None:
    """DSLS Decision-space operator (Fig. 5): intra-solution two-region suffix exchange with orphan-Decode repair."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    n_reg = len(p.regions)
    g = cand.genotype
    reg_seq: list[list[int]] = [[] for _ in range(n_reg)]
    reg_slots: list[list[int]] = [[] for _ in range(n_reg)]
    for pos, u in enumerate(rep.seq[1:]):
        j = (u - 1) if u <= n else (u - 1 - n)
        r = p.instances[g.ms[2 * j]].region
        reg_seq[r].append(u)
        reg_slots[r].append(pos)

    non_empty = [r for r in range(n_reg) if len(reg_seq[r]) >= 2]
    if len(non_empty) < 2:
        return None
    rx, ry = rng.sample(non_empty, 2)
    seq_x, seq_y = reg_seq[rx], reg_seq[ry]
    r1 = rng.randrange(1, len(seq_x))
    r2 = rng.randrange(1, len(seq_y))

    def split_preserve(seq_r: list[int], cut: int) -> tuple[list[int], list[int], list[int]]:
        r_pre = seq_r[:cut]
        r_suf = seq_r[cut:]
        pre_pickups = {u for u in r_pre if u <= n}
        r_mid: list[int] = []
        r_tail: list[int] = []
        for u in r_suf:
            if u > n and (u - n) in pre_pickups:
                r_mid.append(u)
            else:
                r_tail.append(u)
        return r_pre, r_mid, r_tail

    rx1, rx2, rx3 = split_preserve(seq_x, r1)
    ry1, ry2, ry3 = split_preserve(seq_y, r2)

    # Repair capacity/region legality (Step 6): only transfer jobs that have legal pairs in destination region.
    ms_new = list(g.ms)
    rx3_keep: list[int] = []
    rx3_send: list[int] = []
    for u in rx3:
        j = (u - 1) if u <= n else (u - 1 - n)
        if ry in by_region[j]:
            rx3_send.append(u)
        else:
            rx3_keep.append(u)
    ry3_keep: list[int] = []
    ry3_send: list[int] = []
    for u in ry3:
        j = (u - 1) if u <= n else (u - 1 - n)
        if rx in by_region[j]:
            ry3_send.append(u)
        else:
            ry3_keep.append(u)

    new_rx = rx1 + rx2 + rx3_keep + ry3_send
    new_ry = ry1 + ry2 + ry3_keep + rx3_send

    for u in ry3_send:
        if u <= n:
            j = u - 1
            ms_new[2 * j : 2 * j + 2] = rng.choice(by_region[j][rx])
    for u in rx3_send:
        if u <= n:
            j = u - 1
            ms_new[2 * j : 2 * j + 2] = rng.choice(by_region[j][ry])

    # Re-interleave new_rx and new_ry back into the union of rx/ry global OS slots.
    combined_slots = sorted(reg_slots[rx] + reg_slots[ry])
    merged_ops = new_rx + new_ry
    new_os = list(g.os)
    for slot, u in zip(combined_slots, merged_ops, strict=True):
        new_os[slot] = (u - 1) if u <= n else (u - 1 - n)
    run.stats["dsls_route_crossover"] += 1
    return run.evaluate(Genome(Genotype(tuple(ms_new), tuple(new_os)), (0.0,) * n), "mlpso:rcx")


def _dsls(
    run: ExactRun,
    archive: list[tuple[Candidate, _MatrixRep]],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    path_to_idx: dict[tuple[int, int], int],
) -> None:
    """Section III-D: Dual-space local search (objective-space Task-Relocate + decision-space Route-Crossover)."""
    n = len(run.problem.jobs)
    for obj_b in range(_M):
        run.ensure_time()
        elites = sorted(archive, key=lambda item: item[0].evaluation.objectives[obj_b])[:_DSLS_I]
        for cand, _ in elites:
            run.ensure_time()
            improved = _task_relocate(run, cand, obj_b, by_region)
            if improved is not cand:
                _update_archive(archive, improved, _encode_matrix(improved.genotype, n, path_to_idx))

        # Sparsest I solutions in decision space (average Hamming distance to M nearest neighbors).
        if len(archive) >= 2:
            k_nbr = min(_M, len(archive) - 1)
            sparsity: list[tuple[float, int]] = []
            # Take an explicit snapshot copy so in-place archive pruning never invalidates indices.
            snap = list(archive) if len(archive) <= 80 else run.random.sample(archive, 80)
            for i in range(len(snap)):
                dists = sorted(
                    hamming_distance(snap[i][1], snap[j][1]) for j in range(len(snap)) if i != j
                )
                sparsity.append((sum(dists[:k_nbr]) / k_nbr, i))
            sparsity.sort(reverse=True)
            for _, idx in sparsity[:_DSLS_I]:
                run.ensure_time()
                cand, rep = snap[idx]
                trial = _route_crossover(run, cand, rep, by_region)
                if trial is not None:
                    _update_archive(archive, trial, _encode_matrix(trial.genotype, n, path_to_idx))


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Run Matrix-Learning PSO (Algorithm 1) with MDL velocity/position updates and DSLS."""
    p = run.problem
    n = len(p.jobs)
    all_paths = tuple(sorted({pd for pairs in run.legal for pd in pairs}))
    path_to_idx = {pd: k for k, pd in enumerate(all_paths)}
    legal_idx = tuple(tuple(path_to_idx[pd] for pd in pairs) for pairs in run.legal)
    by_region = _by_region(run)

    n_nodes = 2 * n + 1
    n_paths = len(all_paths)
    base_vc = np.ones((n_nodes, n_nodes), dtype=np.float32)
    np.fill_diagonal(base_vc, 0.0)
    base_vta = np.zeros((n, n_paths), dtype=np.float32)
    for j, leg in enumerate(legal_idx):
        for k in leg:
            base_vta[j, k] = 1.0

    swarm_rep: list[_MatrixRep] = []
    swarm_vc: list[np.ndarray] = []
    swarm_vta: list[np.ndarray] = []
    archive: list[tuple[Candidate, _MatrixRep]] = []

    try:
        # Algorithm 1 Lines 1-9: Random particle initialization + velocity init + archive update.
        for _ in range(_SWARM_SIZE):
            run.ensure_time()
            cand = run.evaluate(run.random_genome(), "mlpso:init")
            rep = _encode_matrix(cand.genotype, n, path_to_idx)
            swarm_rep.append(rep)
            swarm_vc.append(base_vc.copy())
            swarm_vta.append(base_vta.copy())
            _update_archive(archive, cand, rep)
        run.init_seconds = run.clock() - run.started

        # Algorithm 1 Lines 10-17: Main loop.
        while run.running():
            elapsed = run.clock() - run.started
            progress = min(1.0, max(0.0, elapsed / run.seconds))
            w = _W_MAX - (_W_MAX - _W_MIN) * progress

            for i in range(len(swarm_rep)):
                run.ensure_time()
                rep = swarm_rep[i]
                sbest = _select_sbest(run, rep, archive)
                vc = swarm_vc[i]
                vta = swarm_vta[i]

                # Exact Eqs. (16)-(20): inertia decay + sparse learning on (sbest - X_i)_+.
                vc *= w
                np.minimum(vc, 1.0, out=vc)
                for u, v in sbest.edges - rep.edges:
                    r1 = min(1.0, _C * run.random.random())
                    r2 = min(1.0, _C * run.random.random())
                    if r1 > vc[u, v]:
                        vc[u, v] = r1
                    if r2 > vc[v, u]:
                        vc[v, u] = r2

                vta *= w
                np.minimum(vta, 1.0, out=vta)
                for j in range(n):
                    sk = sbest.alloc[j]
                    if sk != rep.alloc[j]:
                        r_ta = min(1.0, _C * run.random.random())
                        if r_ta > vta[j, sk]:
                            vta[j, sk] = r_ta

                genome = _construct_position(run, rep, vc, vta, all_paths, legal_idx)
                cand = run.evaluate(genome, "mlpso:update")
                new_rep = _encode_matrix(cand.genotype, n, path_to_idx)
                swarm_rep[i] = new_rep
                _update_archive(archive, cand, new_rep)
                run.stats["particle_updates"] += 1

            _dsls(run, archive, by_region, path_to_idx)
            run.steps += 1
    finally:
        diagnostics.update(
            swarm_size=_SWARM_SIZE,
            c=_C,
            dsls_i=_DSLS_I,
            path_count=n_paths,
            active_archive_size=len(archive),
        )
