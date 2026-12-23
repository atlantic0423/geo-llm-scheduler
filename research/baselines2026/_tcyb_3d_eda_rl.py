"""Reinforcement-learning-based 3-D EDA adapted from Deng, Di, and Wang (IEEE TCYB 2024)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from geo_llm_scheduler.archive.pareto import dominates
from geo_llm_scheduler.domain.models import Candidate, Genotype
from research.baselines2026._baseline_common import ExactRun, Genome, select_indices

_POP_SIZE = 45
_BETA = 0.85
_ALPHA = 0.1
_GAMMA = 0.9
_EPSILON = 0.95
_DW = 0.1
_LI_ELITE_CAP = 10
_LI_POS_CAP = 8


@dataclass(frozen=True)
class _Chrom:
    """Section III-A permutation encoding: per-region stage-1 job sequences (pi_0, ..., pi_{R-1})."""

    seqs: tuple[tuple[int, ...], ...]


def _by_region(run: ExactRun) -> tuple[dict[int, tuple[tuple[int, int], ...]], ...]:
    p = run.problem
    grouped: list[dict[int, tuple[tuple[int, int], ...]]] = []
    for pairs in run.legal:
        buckets: dict[int, list[tuple[int, int]]] = {}
        for pair in pairs:
            buckets.setdefault(p.instances[pair[0]].region, []).append(pair)
        grouped.append({r: tuple(v) for r, v in buckets.items()})
    return tuple(grouped)


def _biased_decode(
    run: ExactRun,
    chrom: _Chrom,
    w1: float,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    origin: str,
) -> Candidate:
    """Algorithm 3: RL-weighted biased decoding (stage-1 order -> stage-2 completion-time reranking)."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    ms = [0] * (2 * n)
    m_avail = [0.0] * len(p.instances)
    events: list[tuple[float, int, int]] = []

    for r, seq in enumerate(chrom.seqs):
        if not seq:
            continue
        p_done: dict[int, float] = {}
        p_mach: dict[int, int] = {}
        # Stage 1 (Prefill): follow encoded sequence pi_r.
        for j in seq:
            job = p.jobs[j]
            pairs = by_region[j][r]
            p_opts = sorted({pm for pm, _ in pairs})
            if rng.random() <= w1:
                pm = min(
                    p_opts,
                    key=lambda m: (max(m_avail[m], job.release) + job.prefill.duration, rng.random()),
                )
            else:
                pm = min(
                    p_opts,
                    key=lambda m: (
                        (p.floor_kw(m) + p.load_kw(2 * j, m)) * job.prefill.duration,
                        max(m_avail[m], job.release),
                    ),
                )
            st_p = max(m_avail[pm], job.release)
            en_p = st_p + job.prefill.duration
            m_avail[pm] = en_p
            p_done[j] = en_p
            p_mach[j] = pm
            ms[2 * j] = pm
            events.append((st_p, 0, j))

        # Algorithm 3 Line 13: rerank jobs in ascending order of stage-1 completion time for stage 2.
        stage2_order = sorted(seq, key=lambda j: (p_done[j], j))
        for j in stage2_order:
            job = p.jobs[j]
            pm = p_mach[j]
            d_opts = [dm for p0, dm in by_region[j][r] if p0 == pm]
            if rng.random() <= w1:
                dm = min(
                    d_opts,
                    key=lambda m: (
                        max(m_avail[m], p_done[j] + (job.kv_delay if pm != m else 0.0))
                        + job.decode.duration,
                        rng.random(),
                    ),
                )
            else:
                dm = min(
                    d_opts,
                    key=lambda m: (
                        (p.floor_kw(m) + p.load_kw(2 * j + 1, m)) * job.decode.duration,
                        max(m_avail[m], p_done[j] + (job.kv_delay if pm != m else 0.0)),
                    ),
                )
            kv = job.kv_delay if pm != dm else 0.0
            st_d = max(m_avail[dm], p_done[j] + kv)
            m_avail[dm] = st_d + job.decode.duration
            ms[2 * j + 1] = dm
            events.append((st_d, 1, j))

    events.sort(key=lambda e: (e[0], e[1], e[2]))
    os_vec = tuple(j for _, _, j in events)
    return run.evaluate(Genome(Genotype(tuple(ms), os_vec), (0.0,) * n), origin)


def _init_chrom(
    run: ExactRun,
    kind: int,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    w1: float,
) -> _Chrom:
    """Section III-B: 1/3 NEHBO, 1/3 NEHLB, 1/3 Random."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    n_reg = len(p.regions)
    mach_per_reg = [max(1, sum(1 for m in p.instances if m.region == r)) for r in range(n_reg)]
    reg_energy_rate = [
        sum(m.active_kw for m in p.instances if m.region == r) / mach_per_reg[r]
        for r in range(n_reg)
    ]

    if kind == 2:
        # Random initialization (1/3).
        buckets: list[list[int]] = [[] for _ in range(n_reg)]
        for j in range(n):
            r = rng.choice(tuple(by_region[j].keys()))
            buckets[r].append(j)
        for b in buckets:
            rng.shuffle(b)
        return _Chrom(tuple(tuple(b) for b in buckets))

    order = list(range(n))
    rng.shuffle(order)
    buckets = [[] for _ in range(n_reg)]
    reg_load = [0.0] * n_reg

    if kind == 1:
        # NEHLB (1/3): assign each job to legal region with smallest current lower bound, random pos.
        for j in order:
            job = p.jobs[j]
            dur = job.prefill.duration + job.decode.duration
            best_r = min(by_region[j].keys(), key=lambda r: (reg_load[r] / mach_per_reg[r], rng.random()))
            pos = rng.randrange(len(buckets[best_r]) + 1)
            buckets[best_r].insert(pos, j)
            reg_load[best_r] += dur
        return _Chrom(tuple(tuple(b) for b in buckets))

    # NEHBO (1/3): sequential insertion across legal regions & positions using fast biased proxy.
    for j in order:
        job = p.jobs[j]
        dur = job.prefill.duration + job.decode.duration
        best_r = min(
            by_region[j].keys(),
            key=lambda r: (
                w1 * ((reg_load[r] + dur) / mach_per_reg[r])
                + (1.0 - w1) * (dur * reg_energy_rate[r] * 0.01),
                rng.random(),
            ),
        )
        # Choose insertion position minimizing release-inversion proxy inside best_r.
        seq_r = buckets[best_r]
        if not seq_r:
            best_pos = 0
        else:
            best_pos = min(
                range(len(seq_r) + 1),
                key=lambda pos: (
                    sum(1 for x in seq_r[:pos] if p.jobs[x].release > job.release)
                    + sum(1 for x in seq_r[pos:] if p.jobs[x].release < job.release),
                    rng.random(),
                ),
            )
        seq_r.insert(best_pos, j)
        reg_load[best_r] += dur
    return _Chrom(tuple(tuple(b) for b in buckets))


def init_3d_pm(
    n: int, n_reg: int, by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...]
) -> np.ndarray:
    """Equation (17): initialize n x n x R 3-D probability matrix (1 on legal diag, 0.5 off-diag)."""
    pm = np.full((n, n, n_reg), 0.5, dtype=np.float64)
    for j in range(n):
        legal_rs = by_region[j]
        for r in range(n_reg):
            pm[j, j, r] = 1.0 if r in legal_rs else 0.0
        diag_sum = float(pm[j, j, :].sum())
        if diag_sum > 0.0:
            pm[j, j, :] /= diag_sum
    return pm


def update_3d_pm(
    pm: np.ndarray,
    elites: list[_Chrom],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    beta: float = _BETA,
) -> np.ndarray:
    """Algorithm 1 & Eqs. (18)-(19): update n x n x R probability matrix from rank-1 elites."""
    n, _, n_reg = pm.shape
    if not elites:
        return pm
    theta = np.zeros_like(pm)
    for chrom in elites:
        for r, seq in enumerate(chrom.seqs):
            for idx_a, ja in enumerate(seq):
                theta[ja, ja, r] += 1.0
                for jb in seq[idx_a + 1 :]:
                    theta[ja, jb, r] += 1.0
    theta /= float(len(elites))
    updated = beta * theta + (1.0 - beta) * pm

    # Eq. (19) top: normalize diagonal across regions (strictly masking illegal regions to 0).
    for j in range(n):
        legal_rs = by_region[j]
        for r in range(n_reg):
            if r not in legal_rs:
                updated[j, j, r] = 0.0
        s_diag = float(updated[j, j, :].sum())
        if s_diag > 0.0:
            updated[j, j, :] /= s_diag
        else:
            for r in legal_rs:
                updated[j, j, r] = 1.0 / len(legal_rs)

    # Eq. (19) bottom: normalize off-diagonal per region slice while preserving normalized diagonal.
    diag_backup = np.diagonal(updated, axis1=0, axis2=1).copy()  # shape (n_reg, n)
    for r in range(n_reg):
        sl = updated[:, :, r]
        np.fill_diagonal(sl, 0.0)
        total = float(sl.sum())
        if total > 0.0:
            sl /= total
        else:
            sl.fill(1.0 / max(1, n * (n - 1)))
            np.fill_diagonal(sl, 0.0)
        for j in range(n):
            sl[j, j] = diag_backup[r, j]
    return updated


def sample_3d_pm(
    run: ExactRun,
    pm: np.ndarray,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> _Chrom:
    """Algorithm 2 & Fig. 3: sample region assignment from diagonal and intra-region order via off-diagonal row sums."""
    n, _, n_reg = pm.shape
    rng = run.random
    buckets: list[list[int]] = [[] for _ in range(n_reg)]

    # Diagonal region assignment (roulette wheel over normalized legal diagonal entries).
    for j in range(n):
        legal_rs = tuple(by_region[j].keys())
        if len(legal_rs) == 1:
            buckets[legal_rs[0]].append(j)
            continue
        weights = [max(float(pm[j, j, r]), 1e-6) for r in legal_rs]
        total = sum(weights)
        pick = rng.random() * total
        acc = 0.0
        chosen_r = legal_rs[-1]
        for r, wt in zip(legal_rs, weights, strict=True):
            acc += wt
            if acc >= pick:
                chosen_r = r
                break
        buckets[chosen_r].append(j)

    # Fig. 3 exact off-diagonal row-sum roulette wheel for each region.
    seqs: list[tuple[int, ...]] = []
    for r in range(n_reg):
        rem = list(buckets[r])
        sl = pm[:, :, r]
        out: list[int] = []
        while len(rem) > 1:
            row_sums = [sum(float(sl[j, jp]) for jp in rem if jp != j) for j in rem]
            tot = sum(row_sums)
            if tot <= 1e-15:
                chosen = rem.pop(rng.randrange(len(rem)))
            else:
                pick = rng.random() * tot
                acc = 0.0
                chosen_i = len(rem) - 1
                for i, rs in enumerate(row_sums):
                    acc += rs
                    if acc >= pick:
                        chosen_i = i
                        break
                chosen = rem.pop(chosen_i)
            out.append(chosen)
        if rem:
            out.append(rem[0])
        seqs.append(tuple(out))
    return _Chrom(tuple(seqs))


def _online_hv(
    pop: list[tuple[_Chrom, Candidate]], ref_min: np.ndarray, ref_max: np.ndarray
) -> float:
    """Exact 2-D hypervolume of current population's nondominated points with adaptive normalization."""
    pts = np.asarray([c.evaluation.objectives for _, c in pop], dtype=float)
    span = np.maximum(ref_max - ref_min, 1e-9)
    norm = np.clip((pts - ref_min) / span, 0.0, 1.1)
    # Filter nondominated points in 2-D sorted by obj 0 ascending.
    order = np.argsort(norm[:, 0], kind="stable")
    nd: list[tuple[float, float]] = []
    best_y = 1.1
    for idx in order:
        x, y = float(norm[idx, 0]), float(norm[idx, 1])
        if y < best_y - 1e-12:
            nd.append((x, y))
            best_y = y
    hv = 0.0
    prev_y = 1.1
    for x, y in nd:
        hv += max(0.0, 1.1 - x) * max(0.0, prev_y - y)
        prev_y = y
    return hv / 1.21


def _rl_state(hv_cur: float, hv_prev: float, d_f1: float, d_f2: float) -> int:
    """Section III-E (PDF p. 7): exact 8 discrete states comparing HV and improvement rates."""
    hv_up = 4 if hv_cur > hv_prev + 1e-12 else 0
    if d_f1 <= d_f2:
        return hv_up + (0 if d_f1 < 0.0 else 1)
    return hv_up + (2 if d_f2 < 0.0 else 3)


def _nondominated_items(pop: list[tuple[_Chrom, Candidate]]) -> list[tuple[_Chrom, Candidate]]:
    front: list[tuple[_Chrom, Candidate]] = []
    for i, item_i in enumerate(pop):
        ci = item_i[1]
        if any(i != j and dominates(item_j[1], ci) for j, item_j in enumerate(pop)):
            continue
        front.append(item_i)
    return front


def _select_best(
    pool: list[tuple[_Chrom, Candidate]], size: int
) -> list[tuple[_Chrom, Candidate]]:
    unique: list[tuple[_Chrom, Candidate]] = []
    seen: set[Genotype] = set()
    for ch, c in pool:
        if c.genotype not in seen:
            seen.add(c.genotype)
            unique.append((ch, c))
    if len(unique) <= size:
        return unique
    vals = np.asarray([c.evaluation.objectives for _, c in unique], dtype=float)
    chosen, _, _ = select_indices(vals, size)
    return [unique[i] for i in chosen]


def _local_intensification(
    run: ExactRun,
    elites: list[tuple[_Chrom, Candidate]],
    w1: float,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    scale: tuple[float, float],
) -> list[tuple[_Chrom, Candidate]]:
    """Algorithm 4: critical-factory to easiest-factory job reinsertion on nondominated elites."""
    p = run.problem
    rng = run.random
    n_reg = len(p.regions)
    if n_reg < 2 or not elites:
        return []
    targets = elites if len(elites) <= _LI_ELITE_CAP else rng.sample(elites, _LI_ELITE_CAP)
    neighbors: list[tuple[_Chrom, Candidate]] = []

    def scalar(c: Candidate) -> float:
        f, b = c.evaluation.objectives
        return w1 * f / scale[0] + (1.0 - w1) * b / scale[1]

    for chrom, cand in targets:
        run.ensure_time()
        s = cand.schedule
        reg_end = [
            max((s.end(p, 2 * j + 1) for j in seq), default=0.0) for seq in chrom.seqs
        ]
        non_empty = [r for r in range(n_reg) if chrom.seqs[r]]
        if not non_empty:
            continue
        f_c = max(non_empty, key=lambda r: reg_end[r])
        others = [r for r in range(n_reg) if r != f_c]
        f_e = min(others, key=lambda r: reg_end[r])
        movable = [j for j in chrom.seqs[f_c] if f_e in by_region[j]]
        if not movable:
            continue
        j_c = rng.choice(movable)
        seq_c = tuple(j for j in chrom.seqs[f_c] if j != j_c)
        seq_e = chrom.seqs[f_e]
        L_e = len(seq_e)
        if L_e + 1 <= _LI_POS_CAP:
            positions = list(range(L_e + 1))
        else:
            pos_set = {0, L_e}
            while len(pos_set) < _LI_POS_CAP:
                pos_set.add(rng.randrange(L_e + 1))
            positions = sorted(pos_set)
        best_pair: tuple[_Chrom, Candidate] | None = None
        for pos in positions:
            run.ensure_time()
            new_seqs = list(chrom.seqs)
            new_seqs[f_c] = seq_c
            new_seqs[f_e] = seq_e[:pos] + (j_c,) + seq_e[pos:]
            new_ch = _Chrom(tuple(new_seqs))
            trial = _biased_decode(run, new_ch, w1, by_region, "eda3d:li")
            if best_pair is None or dominates(trial, best_pair[1]) or (
                not dominates(best_pair[1], trial) and scalar(trial) < scalar(best_pair[1])
            ):
                best_pair = (new_ch, trial)
        if best_pair is not None:
            neighbors.append(best_pair)
            run.stats["li_moves"] += 1
    return neighbors


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Run 3D-EDA/RL (Fig. 4 & Algorithms 1-4) with n x n x R probability tensor and Q-learning biased decoding."""
    p = run.problem
    n = len(p.jobs)
    n_reg = len(p.regions)
    by_region = _by_region(run)

    pm = init_3d_pm(n, n_reg, by_region)
    q_table = np.zeros((8, 4), dtype=float)
    w1 = 0.5
    pop: list[tuple[_Chrom, Candidate]] = []
    action_counts = [0, 0, 0, 0]

    try:
        # Hybrid initialization: 1/3 NEHBO, 1/3 NEHLB, 1/3 Random.
        for idx in range(_POP_SIZE):
            run.ensure_time()
            kind = idx % 3
            ch = _init_chrom(run, kind, by_region, w1)
            cand = _biased_decode(run, ch, w1, by_region, f"eda3d:init_{kind}")
            pop.append((ch, cand))
            run.stats[f"init_kind_{kind}"] += 1
        run.init_seconds = run.clock() - run.started

        pts0 = np.asarray([c.evaluation.objectives for _, c in pop], dtype=float)
        ref_min = pts0.min(axis=0)
        ref_max = np.maximum(pts0.max(axis=0), ref_min + 1e-6)
        scale = (max(float(ref_min[0]), 1e-9), max(float(ref_min[1]), 1e-9))

        prev_hv = _online_hv(pop, ref_min, ref_max)
        prev_s1 = float(pts0[:, 0].sum())
        prev_s2 = float(pts0[:, 1].sum())
        cur_state = 1

        while run.running():
            # 1. Update 3-D probability matrix from rank-1 elites (Algorithm 1).
            elites = _nondominated_items(pop)
            pm = update_3d_pm(pm, [ch for ch, _ in elites], by_region, _BETA)
            run.stats["pm_updates"] += 1

            # 2. Sample NP offspring and evaluate via biased decoding (Algorithms 2-3).
            offspring: list[tuple[_Chrom, Candidate]] = []
            for _ in range(_POP_SIZE):
                run.ensure_time()
                ch = sample_3d_pm(run, pm, by_region)
                cand = _biased_decode(run, ch, w1, by_region, "eda3d:sample")
                offspring.append((ch, cand))

            # 3. Select best NP individuals.
            pop = _select_best([*pop, *offspring], _POP_SIZE)

            # 4. Local intensification around rank-1 nondominated solutions (Algorithm 4).
            elites_post = _nondominated_items(pop)
            li_neighbors = _local_intensification(run, elites_post, w1, by_region, scale)
            if li_neighbors:
                pop = _select_best([*pop, *li_neighbors], _POP_SIZE)

            # 5. Update adaptive HV bounds, compute RL state/reward, and update Q-table & w1.
            pts = np.asarray([c.evaluation.objectives for _, c in pop], dtype=float)
            ref_min = np.minimum(ref_min, pts.min(axis=0))
            ref_max = np.maximum(ref_max, pts.max(axis=0))
            cur_hv = _online_hv(pop, ref_min, ref_max)
            cur_s1 = float(pts[:, 0].sum())
            cur_s2 = float(pts[:, 1].sum())
            d_f1 = (prev_s1 - cur_s1) / max(prev_s1, 1e-9)
            d_f2 = (prev_s2 - cur_s2) / max(prev_s2, 1e-9)
            next_state = _rl_state(cur_hv, prev_hv, d_f1, d_f2)

            # Select action via epsilon-greedy (Paper p. 1032: exploit prob epsilon=0.95).
            if run.random.random() <= _EPSILON:
                best_q = float(q_table[cur_state].max())
                ties = np.flatnonzero(q_table[cur_state] >= best_q - 1e-12)
                action = int(run.rng.choice(ties))
            else:
                action = run.random.randrange(4)
            action_counts[action] += 1

            reward = 5.0 if cur_hv > prev_hv + 1e-12 else 0.0
            q_table[cur_state, action] += _ALPHA * (
                reward + _GAMMA * float(q_table[next_state].max()) - q_table[cur_state, action]
            )
            if action == 0:
                w1 = min(0.9, w1 + _DW)
            elif action == 1:
                w1 = max(0.1, w1 - _DW)
            elif action == 3:
                w1 = 0.5

            cur_state = next_state
            prev_hv = cur_hv
            prev_s1 = cur_s1
            prev_s2 = cur_s2
            run.stats["rl_updates"] += 1
            run.steps += 1
    finally:
        diagnostics.update(
            pop_size=_POP_SIZE,
            beta=_BETA,
            alpha=_ALPHA,
            gamma=_GAMMA,
            epsilon=_EPSILON,
            final_w1=round(w1, 4),
            actions=action_counts,
            q_norm=float(np.linalg.norm(q_table)),
        )
