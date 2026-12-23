"""Hierarchical optimization with Dual-RL and Dual-Cache Synced Tuning adapted from Zhao et al. (IEEE TCYB 2026)."""

from __future__ import annotations

from typing import Any

import numpy as np

from geo_llm_scheduler.domain.models import Candidate, Genotype
from research.baselines2026._baseline_common import ExactRun, Genome

_POP_SIZE = 40
_EPSILON = 0.90
_GAMMA = 0.3
_ALPHA = 0.1
_STACK_LIMIT = 1000
_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
_WEIGHT_PERIOD = 8
_LS_SCAN_CAP = 10
_DSTM_EVAL_CAP = 28


def _by_region(run: ExactRun) -> tuple[dict[int, tuple[tuple[int, int], ...]], ...]:
    p = run.problem
    grouped: list[dict[int, tuple[tuple[int, int], ...]]] = []
    for pairs in run.legal:
        buckets: dict[int, list[tuple[int, int]]] = {}
        for pair in pairs:
            buckets.setdefault(p.instances[pair[0]].region, []).append(pair)
        grouped.append({r: tuple(v) for r, v in buckets.items()})
    return tuple(grouped)


def _pair_duration(run: ExactRun, job: int, pair: tuple[int, int]) -> float:
    j = run.problem.jobs[job]
    return j.prefill.duration + j.decode.duration + (j.kv_delay if pair[0] != pair[1] else 0.0)


def _fa_of(run: ExactRun, genotype: Genotype) -> list[int]:
    p = run.problem
    return [p.instances[genotype.ms[2 * j]].region for j in range(len(p.jobs))]


def _repair_region_ms(
    run: ExactRun,
    job: int,
    target_region: int,
    cur_pair: tuple[int, int],
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> tuple[int, int] | None:
    """Keep (p, d) if already legal in target_region; else pick a legal pair in target_region."""
    options = by_region[job].get(target_region)
    if not options:
        return None
    if cur_pair in options:
        return cur_pair
    return run.random.choice(options)


def _init_heuristic(
    run: ExactRun, by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...]
) -> Genome:
    """Section IV-C Part 1: FA min regional load, OS MOR (random tie-break), MA SPT."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    reg_load = [0.0] * len(p.regions)
    ms = [0] * (2 * n)
    order_jobs = list(range(n))
    rng.shuffle(order_jobs)
    for j in order_jobs:
        job = p.jobs[j]
        best_r = min(by_region[j].keys(), key=lambda r: (reg_load[r], rng.random()))
        pair = min(by_region[j][best_r], key=lambda pd: (_pair_duration(run, j, pd), rng.random()))
        ms[2 * j] = pair[0]
        ms[2 * j + 1] = pair[1]
        reg_load[best_r] += job.prefill.duration + job.decode.duration

    rem = [2] * n
    os_list: list[int] = []
    for _ in range(2 * n):
        max_rem = max(rem)
        cands = [j for j in range(n) if rem[j] == max_rem]
        pick = rng.choice(cands)
        os_list.append(pick)
        rem[pick] -= 1
    return Genome(Genotype(tuple(ms), tuple(os_list)), (0.0,) * n)


def _crossover(
    run: ExactRun,
    a: Genotype,
    b: Genotype,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> tuple[Genotype, Genotype]:
    """Section IV-D Figs. 4-6: OS-POX, FA-UX, MA-(two-point / UX) with heterogeneous region repair."""
    rng = run.random
    n = len(run.legal)

    # OS: Priority-Preserving Order-Based Crossover (POX, Fig. 4).
    cut = rng.randint(1, max(1, n - 1)) if n > 1 else 1
    j1 = set(rng.sample(range(n), cut))
    fill1 = iter(j for j in b.os if j not in j1)
    os1 = tuple(j if j in j1 else next(fill1) for j in a.os)
    fill2 = iter(j for j in a.os if j in j1)
    os2 = tuple(j if j not in j1 else next(fill2) for j in b.os)

    # FA: Mask-based Uniform Crossover (UX, Fig. 6).
    fa_a = _fa_of(run, a)
    fa_b = _fa_of(run, b)
    fa1 = list(fa_a)
    fa2 = list(fa_b)
    for j in range(n):
        if rng.random() < 0.5:
            fa1[j], fa2[j] = fa_b[j], fa_a[j]

    # MA: Combination of Two-Point Crossover and UX (Fig. 5), then repair to match FA legality.
    ms1 = list(a.ms)
    ms2 = list(b.ms)
    if rng.random() < 0.5 and 2 * n >= 2:
        c1, c2 = sorted(rng.sample(range(2 * n), 2))
        ms1[c1 : c2 + 1], ms2[c1 : c2 + 1] = ms2[c1 : c2 + 1], ms1[c1 : c2 + 1]
    else:
        for o in range(2 * n):
            if rng.random() < 0.5:
                ms1[o], ms2[o] = ms2[o], ms1[o]

    for ms, fa in ((ms1, fa1), (ms2, fa2)):
        for j in range(n):
            repaired = _repair_region_ms(run, j, fa[j], (ms[2 * j], ms[2 * j + 1]), by_region)
            if repaired is None:
                repaired = rng.choice(run.legal[j])
            ms[2 * j] = repaired[0]
            ms[2 * j + 1] = repaired[1]

    return Genotype(tuple(ms1), os1), Genotype(tuple(ms2), os2)


def _mutate(
    run: ExactRun,
    g: Genotype,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Genotype:
    """Section IV-D Fig. 7: OS swap, FA swap (+ region repair), MA random reset."""
    rng = run.random
    n = len(run.legal)
    ms = list(g.ms)
    order = list(g.os)

    # OS swap mutation.
    if len(order) >= 2:
        i, k = rng.sample(range(len(order)), 2)
        order[i], order[k] = order[k], order[i]

    # FA swap mutation with heterogeneous repair.
    if n >= 2:
        ja, jb = rng.sample(range(n), 2)
        ra = run.problem.instances[ms[2 * ja]].region
        rb = run.problem.instances[ms[2 * jb]].region
        if ra != rb:
            pa = _repair_region_ms(run, ja, rb, (ms[2 * ja], ms[2 * ja + 1]), by_region)
            pb = _repair_region_ms(run, jb, ra, (ms[2 * jb], ms[2 * jb + 1]), by_region)
            if pa is not None and pb is not None:
                ms[2 * ja : 2 * ja + 2] = pa
                ms[2 * jb : 2 * jb + 2] = pb

    # MA random reset mutation inside current legal region.
    jm = rng.randrange(n)
    rm = run.problem.instances[ms[2 * jm]].region
    op = 2 * jm + rng.randrange(2)
    alts = [m for m in run.problem.eligible(op, rm) if m != ms[op]]
    if alts:
        ms[op] = rng.choice(alts)
    else:
        pairs = [pd for pd in by_region[jm][rm] if pd != (ms[2 * jm], ms[2 * jm + 1])]
        if pairs:
            ms[2 * jm : 2 * jm + 2] = rng.choice(pairs)

    return Genotype(tuple(ms), tuple(order))


class _DualRL:
    """Section IV-E Eqs. (9)-(19): SARSA / Q-learning dynamic switching for (P_c, P_m)."""

    def __init__(self) -> None:
        self.active = "sarsa"
        self.lam = 0.0
        self.q_sarsa_pc = np.zeros((20, 10), dtype=float)
        self.q_sarsa_pm = np.zeros((20, 10), dtype=float)
        self.q_ql_pc = np.zeros((20, 10), dtype=float)
        self.q_ql_pm = np.zeros((20, 10), dtype=float)
        self.init_sum = 1.0
        self.init_div = 1.0
        self.init_min = 1.0

    def reset_reference(self, fits: np.ndarray) -> None:
        self.init_sum = max(float(fits.sum()), 1e-9)
        mean_f = float(fits.mean())
        self.init_div = max(float(np.abs(fits - mean_f).sum()), 1e-9)
        self.init_min = max(float(fits.min()), 1e-9)

    def state(self, fits: np.ndarray) -> int:
        f_nor = float(fits.sum()) / self.init_sum
        mean_f = float(fits.mean())
        d_nor = float(np.abs(fits - mean_f).sum()) / self.init_div
        m_nor = float(fits.min()) / self.init_min
        s_pop = 0.35 * f_nor + 0.35 * d_nor + 0.30 * m_nor
        return int(min(19, max(0, int(s_pop / 0.05))))

    def _select_action(self, run: ExactRun, row: np.ndarray) -> int:
        if run.random.random() <= _EPSILON:
            best_v = float(row.max())
            ties = np.flatnonzero(row >= best_v - 1e-12)
            return int(run.rng.choice(ties))
        return run.random.randrange(10)

    def act(self, run: ExactRun, s: int) -> tuple[int, int, float, float]:
        q_pc = self.q_sarsa_pc if self.active == "sarsa" else self.q_ql_pc
        q_pm = self.q_sarsa_pm if self.active == "sarsa" else self.q_ql_pm
        a_pc = self._select_action(run, q_pc[s])
        a_pm = self._select_action(run, q_pm[s])
        pc = 0.4 + (a_pc + run.random.random()) * 0.06
        pm = min(0.30, 0.01 + (a_pm + run.random.random()) * 0.03)
        return a_pc, a_pm, min(1.0, pc), pm

    def update(
        self,
        run: ExactRun,
        s: int,
        a_pc: int,
        a_pm: int,
        s_next: int,
        prev_fits: np.ndarray,
        cur_fits: np.ndarray,
    ) -> bool:
        """Minimization-corrected Eqs. (9)-(11), (17)-(19); returns True if RL algorithm switched."""
        prev_best, cur_best = float(prev_fits.min()), float(cur_fits.min())
        prev_sum, cur_sum = float(prev_fits.sum()), float(cur_fits.sum())
        r_c = (prev_best - cur_best) / max(prev_best, 1e-9)
        r_m = (prev_sum - cur_sum) / max(prev_sum, 1e-9)
        a_reward = 0.5 * (r_c + r_m)

        if self.active == "sarsa":
            next_pc = self._select_action(run, self.q_sarsa_pc[s_next])
            next_pm = self._select_action(run, self.q_sarsa_pm[s_next])
            self.q_sarsa_pc[s, a_pc] = (1.0 - _ALPHA) * self.q_sarsa_pc[s, a_pc] + _ALPHA * (
                r_c + _GAMMA * self.q_sarsa_pc[s_next, next_pc]
            )
            self.q_sarsa_pm[s, a_pm] = (1.0 - _ALPHA) * self.q_sarsa_pm[s, a_pm] + _ALPHA * (
                r_m + _GAMMA * self.q_sarsa_pm[s_next, next_pm]
            )
            e_reward = 0.5 * (float(self.q_ql_pc[s].max()) + float(self.q_ql_pm[s].max()))
        else:
            self.q_ql_pc[s, a_pc] = (1.0 - _ALPHA) * self.q_ql_pc[s, a_pc] + _ALPHA * (
                r_c + _GAMMA * float(self.q_ql_pc[s_next].max())
            )
            self.q_ql_pm[s, a_pm] = (1.0 - _ALPHA) * self.q_ql_pm[s, a_pm] + _ALPHA * (
                r_m + _GAMMA * float(self.q_ql_pm[s_next].max())
            )
            e_reward = 0.5 * (float(self.q_sarsa_pc[s].max()) + float(self.q_sarsa_pm[s].max()))

        self.lam = e_reward - a_reward
        if self.lam > 0.0:
            self.active = "qlearning" if self.active == "sarsa" else "sarsa"
            return True
        return False


def _critical_region_jobs(run: ExactRun, cand: Candidate) -> tuple[int, list[int]]:
    p = run.problem
    g, s = cand.genotype, cand.schedule
    reg_end = [0.0] * len(p.regions)
    reg_jobs: list[list[int]] = [[] for _ in p.regions]
    for j in range(len(p.jobs)):
        r = p.instances[g.ms[2 * j]].region
        reg_jobs[r].append(j)
        reg_end[r] = max(reg_end[r], s.end(p, 2 * j + 1))
    crit_r = max(range(len(p.regions)), key=lambda r: (reg_end[r], len(reg_jobs[r])))
    return crit_r, reg_jobs[crit_r]


def _local_search_one(
    run: ExactRun,
    cand: Candidate,
    op_kind: int,
    score_fn: Any,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Candidate:
    """Section IV-F Fig. 9: execute one of LS1-LS7 and keep greedy improvement."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    g = cand.genotype
    best = cand
    best_s = score_fn(cand)
    run.stats[f"ls{op_kind + 1}_calls"] += 1

    def try_genome(ms_t: tuple[int, ...], os_t: tuple[int, ...]) -> None:
        nonlocal best, best_s
        trial = run.evaluate(Genome(Genotype(ms_t, os_t), (0.0,) * n), f"hoa:ls{op_kind + 1}")
        sc = score_fn(trial)
        if sc < best_s - 1e-12:
            best = trial
            best_s = sc
            run.stats["ls_improvements"] += 1

    L = len(g.os)
    m_blocks = max(3, min(6, L // 4)) if L >= 6 else 2

    if op_kind == 0:
        # LS1: Divide OS into m blocks, swap member with head in chosen block.
        b_size = max(2, L // m_blocks)
        b_idx = rng.randrange(max(1, L // b_size))
        head = b_idx * b_size
        end = min(L, head + b_size)
        members = list(range(head + 1, end))
        rng.shuffle(members)
        for idx in members[: min(len(members), 4)]:
            run.ensure_time()
            os_l = list(g.os)
            os_l[head], os_l[idx] = os_l[idx], os_l[head]
            try_genome(g.ms, tuple(os_l))
    elif op_kind == 1:
        # LS2: Divide OS into m blocks, remove one block and reinsert at another block boundary.
        b_size = max(2, L // m_blocks)
        cuts = list(range(0, L, b_size))
        if len(cuts) >= 2:
            b_idx = rng.randrange(len(cuts))
            lo = cuts[b_idx]
            hi = cuts[b_idx + 1] if b_idx + 1 < len(cuts) else L
            block = list(g.os[lo:hi])
            rem = list(g.os[:lo]) + list(g.os[hi:])
            ins_pts = list(range(0, len(rem) + 1, max(1, b_size)))
            rng.shuffle(ins_pts)
            for pos in ins_pts[: min(len(ins_pts), 4)]:
                run.ensure_time()
                os_l = rem[:pos] + block + rem[pos:]
                try_genome(g.ms, tuple(os_l))
    elif op_kind == 2:
        # LS3: Pick one OS position and swap with sampled other positions.
        x = rng.randrange(L)
        others = [i for i in range(L) if i != x and g.os[i] != g.os[x]]
        rng.shuffle(others)
        for i in others[: min(len(others), _LS_SCAN_CAP // 2)]:
            run.ensure_time()
            os_l = list(g.os)
            os_l[x], os_l[i] = os_l[i], os_l[x]
            try_genome(g.ms, tuple(os_l))
    elif op_kind == 3:
        # LS4: Pick one OS position and insert at sampled other positions.
        x = rng.randrange(L)
        tok = g.os[x]
        rem = list(g.os[:x]) + list(g.os[x + 1 :])
        pts = [i for i in range(len(rem) + 1) if i != x]
        rng.shuffle(pts)
        for pos in pts[: min(len(pts), _LS_SCAN_CAP // 2)]:
            run.ensure_time()
            os_l = rem[:pos] + [tok] + rem[pos:]
            try_genome(g.ms, tuple(os_l))
    elif op_kind == 4:
        # LS5: Swap two critical operations in the critical region.
        _, crit_jobs = _critical_region_jobs(run, cand)
        crit_set = set(crit_jobs)
        crit_pos = [i for i, j in enumerate(g.os) if j in crit_set]
        if len(crit_pos) >= 2:
            i, k = rng.sample(crit_pos, 2)
            os_l = list(g.os)
            os_l[i], os_l[k] = os_l[k], os_l[i]
            try_genome(g.ms, tuple(os_l))
    elif op_kind == 5:
        # LS6: Transfer a job from the critical region to another legal region.
        crit_r, crit_jobs = _critical_region_jobs(run, cand)
        movable = [j for j in crit_jobs if len(by_region[j]) > 1]
        if movable:
            j = rng.choice(movable)
            other_rs = [r for r in by_region[j] if r != crit_r]
            target_r = rng.choice(other_rs)
            ms_l = list(g.ms)
            ms_l[2 * j : 2 * j + 2] = rng.choice(by_region[j][target_r])
            try_genome(tuple(ms_l), g.os)
    else:
        # LS7: Reassign a critical-region operation to another legal machine in same region.
        crit_r, crit_jobs = _critical_region_jobs(run, cand)
        if crit_jobs:
            j = rng.choice(crit_jobs)
            op = 2 * j + rng.randrange(2)
            alts = [m for m in p.eligible(op, crit_r) if m != g.ms[op]]
            ms_l = list(g.ms)
            if alts:
                ms_l[op] = rng.choice(alts)
                try_genome(tuple(ms_l), g.os)
            else:
                pairs = [pd for pd in by_region[j][crit_r] if pd != (g.ms[2 * j], g.ms[2 * j + 1])]
                if pairs:
                    ms_l[2 * j : 2 * j + 2] = rng.choice(pairs)
                    try_genome(tuple(ms_l), g.os)
    return best


def _dstm(
    run: ExactRun,
    elite: Candidate,
    score_fn: Any,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Candidate:
    """Algorithm 1 & Fig. 11: Dual-Cache Synced Tuning Mechanism with all 4 published pseudocode bugs fixed."""
    rng = run.random
    n = len(run.legal)
    s_fa: list[Candidate] = []
    s_os: list[Candidate] = [elite]
    init_flag = True
    # Fix #1: ft_flag=True on entry so s1=s_fa and s2=s_os (pops non-empty s_os first, matching Fig. 11).
    ft_flag = True
    best_ever = elite
    best_ever_score = score_fn(elite)
    evals = 0

    while (len(s_fa) + len(s_os) > 1 or init_flag or (evals == 0 and ft_flag is False)) and evals < _DSTM_EVAL_CAP:
        run.ensure_time()
        if ft_flag:
            s1, s2 = s_fa, s_os
            tune_fa = True
        else:
            s1, s2 = s_os, s_fa
            tune_fa = False
        ft_flag = not ft_flag
        if not s2:
            break
        tb = s2.pop()
        if len(s_fa) + len(s_os) < _STACK_LIMIT:
            s1.append(tb)
        # Fix #2: Always synchronize working individual `cur` with popped `tb`.
        cur = tb
        cur_score = score_fn(cur)
        run.stats["dstm_syncs"] += 1

        finish = True
        while finish and evals < _DSTM_EVAL_CAP:
            run.ensure_time()
            g = cur.genotype
            if tune_fa:
                base_g = cur.genotype
                base_fa = _fa_of(run, base_g)
                x = rng.randrange(n)
                v = base_fa[x]
                rem_fa = base_fa[:x] + base_fa[x + 1 :]
                positions = [i for i in range(n) if i != x]
                rng.shuffle(positions)
                scan = positions[: min(len(positions), 8)]
                tried_fa = 0
                for pos in scan:
                    if evals >= _DSTM_EVAL_CAP:
                        break
                    run.ensure_time()
                    # Delete base_fa[x] and insert v at pos (Fig. 11 FA delete-insert).
                    new_fa = rem_fa[:pos] + [v] + rem_fa[pos:]
                    # Fix #3: Skip no-op moves where FA did not change.
                    if new_fa == base_fa:
                        continue
                    ms_l = list(base_g.ms)
                    valid = True
                    for j in range(n):
                        if new_fa[j] != base_fa[j]:
                            rep = _repair_region_ms(
                                run, j, new_fa[j], (ms_l[2 * j], ms_l[2 * j + 1]), by_region
                            )
                            if rep is None:
                                valid = False
                                break
                            ms_l[2 * j : 2 * j + 2] = rep
                    if not valid:
                        continue
                    trial = run.evaluate(
                        Genome(Genotype(tuple(ms_l), base_g.os), (0.0,) * n), "hoa:dstm_fa"
                    )
                    evals += 1
                    tried_fa += 1
                    run.stats["dstm_fa_evals"] += 1
                    t_score = score_fn(trial)
                    if t_score <= cur_score + 1e-12:
                        if len(s_fa) + len(s_os) < _STACK_LIMIT:
                            s1.append(trial)
                        cur = trial
                        cur_score = t_score
                        s2.clear()
                        if t_score < best_ever_score - 1e-12:
                            best_ever = trial
                            best_ever_score = t_score
                            run.stats["dstm_improvements"] += 1
                # Fallback when FA is uniform (all jobs in one region): try direct region reassignment.
                if tried_fa == 0 and evals < _DSTM_EVAL_CAP:
                    other_rs = [r for r in by_region[x] if r != v]
                    if other_rs:
                        target_r = rng.choice(other_rs)
                        ms_l = list(base_g.ms)
                        ms_l[2 * x : 2 * x + 2] = rng.choice(by_region[x][target_r])
                        trial = run.evaluate(
                            Genome(Genotype(tuple(ms_l), base_g.os), (0.0,) * n), "hoa:dstm_fa"
                        )
                        evals += 1
                        run.stats["dstm_fa_evals"] += 1
                        t_score = score_fn(trial)
                        if t_score <= cur_score + 1e-12:
                            if len(s_fa) + len(s_os) < _STACK_LIMIT:
                                s1.append(trial)
                            cur = trial
                            cur_score = t_score
                            s2.clear()
                            if t_score < best_ever_score - 1e-12:
                                best_ever = trial
                                best_ever_score = t_score
                                run.stats["dstm_improvements"] += 1
            else:
                base_g = cur.genotype
                base_os = list(base_g.os)
                L = len(base_os)
                x = rng.randrange(L)
                v = base_os[x]
                rem_os = base_os[:x] + base_os[x + 1 :]
                positions = [i for i in range(L) if i != x]
                rng.shuffle(positions)
                scan = positions[: min(len(positions), 8)]
                for pos in scan:
                    if evals >= _DSTM_EVAL_CAP:
                        break
                    run.ensure_time()
                    new_os = rem_os[:pos] + [v] + rem_os[pos:]
                    # Fix #3: Skip no-op moves where OS did not change.
                    if new_os == base_os:
                        continue
                    trial = run.evaluate(
                        Genome(Genotype(base_g.ms, tuple(new_os)), (0.0,) * n), "hoa:dstm_os"
                    )
                    evals += 1
                    run.stats["dstm_os_evals"] += 1
                    t_score = score_fn(trial)
                    if t_score <= cur_score + 1e-12:
                        if len(s_fa) + len(s_os) < _STACK_LIMIT:
                            s1.append(trial)
                        cur = trial
                        cur_score = t_score
                        s2.clear()
                        if t_score < best_ever_score - 1e-12:
                            best_ever = trial
                            best_ever_score = t_score
                            run.stats["dstm_improvements"] += 1

            if not s2:
                finish = False
            else:
                s1.clear()
                tb = s2.pop()
                if len(s_fa) + len(s_os) < _STACK_LIMIT:
                    s1.append(tb)
                # Fix #2: Update cur to newly popped candidate.
                cur = tb
                cur_score = score_fn(cur)
                run.stats["dstm_backtracks"] += 1
        init_flag = False

    # Fix #4: Always return best_ever found during DSTM.
    return best_ever


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Run multi-objective scalarized HOA-DSTM with Dual-RL parameter control, LS1-LS7, and DSTM."""
    n = len(run.problem.jobs)
    by_region = _by_region(run)
    rl = _DualRL()
    pop: list[Candidate] = []
    rl_switches = 0
    sarsa_steps = 0
    ql_steps = 0

    try:
        # Section IV-C: Two-part hybrid initialization (50% heuristic + 50% random).
        half = _POP_SIZE // 2
        for i in range(_POP_SIZE):
            run.ensure_time()
            genome = _init_heuristic(run, by_region) if i < half else run.random_genome()
            pop.append(run.evaluate(genome, "hoa:init"))
        run.init_seconds = run.clock() - run.started

        f0 = max(min(c.evaluation.flow for c in pop), 1e-9)
        b0 = max(min(c.evaluation.bill for c in pop), 1e-9)

        def make_score(w: float) -> Any:
            def _sc(c: Candidate) -> float:
                f, b = c.evaluation.objectives
                return w * f / f0 + (1.0 - w) * b / b0

            return _sc

        w_idx = 0
        score_fn = make_score(_WEIGHTS[w_idx])
        fits = np.asarray([score_fn(c) for c in pop], dtype=float)
        rl.reset_reference(fits)

        while run.running():
            # Periodic single-budget weight rotation for multi-objective coverage.
            if run.steps > 0 and run.steps % _WEIGHT_PERIOD == 0:
                w_idx = (w_idx + 1) % len(_WEIGHTS)
                score_fn = make_score(_WEIGHTS[w_idx])
                fits = np.asarray([score_fn(c) for c in pop], dtype=float)
                rl.reset_reference(fits)
                run.stats["weight_rotations"] += 1

            # --- Stage 1: Evolutionary Stage + Dual-RL ---
            prev_fits = np.asarray([score_fn(c) for c in pop], dtype=float)
            s_cur = rl.state(prev_fits)
            if rl.active == "sarsa":
                sarsa_steps += 1
            else:
                ql_steps += 1
            a_pc, a_pm, pc, pm = rl.act(run, s_cur)

            elite_idx = int(np.argmin(prev_fits))
            elite = pop[elite_idx]

            # Split population evenly into P (elite learning) and Q (population learning).
            indices = list(range(len(pop)))
            run.random.shuffle(indices)
            mid = len(indices) // 2
            sub_p = [pop[i] for i in indices[:mid]]
            sub_q = [pop[i] for i in indices[mid:]]
            new_pop: list[Candidate] = []

            for ind in sub_p:
                run.ensure_time()
                if run.random.random() < pc:
                    g1, g2 = _crossover(run, ind.genotype, elite.genotype, by_region)
                    c1 = run.evaluate(Genome(g1, (0.0,) * n), "hoa:cx_p")
                    c2 = run.evaluate(Genome(g2, (0.0,) * n), "hoa:cx_p")
                    child = c1 if score_fn(c1) <= score_fn(c2) else c2
                else:
                    child = ind
                if run.random.random() < pm:
                    child = run.evaluate(
                        Genome(_mutate(run, child.genotype, by_region), (0.0,) * n), "hoa:mut"
                    )
                new_pop.append(child)

            for i in range(0, len(sub_q) - 1, 2):
                run.ensure_time()
                a_ind, b_ind = sub_q[i], sub_q[i + 1]
                if run.random.random() < pc:
                    g1, g2 = _crossover(run, a_ind.genotype, b_ind.genotype, by_region)
                    c1 = run.evaluate(Genome(g1, (0.0,) * n), "hoa:cx_q")
                    c2 = run.evaluate(Genome(g2, (0.0,) * n), "hoa:cx_q")
                else:
                    c1, c2 = a_ind, b_ind
                for ch in (c1, c2):
                    if run.random.random() < pm:
                        ch = run.evaluate(
                            Genome(_mutate(run, ch.genotype, by_region), (0.0,) * n), "hoa:mut"
                        )
                    new_pop.append(ch)
            if len(sub_q) % 2 == 1:
                new_pop.append(sub_q[-1])

            # Retain global scalar elite to prevent regression, then update Dual-RL.
            cur_fits = np.asarray([score_fn(c) for c in new_pop], dtype=float)
            if float(cur_fits.min()) > float(prev_fits[elite_idx]):
                worst_i = int(np.argmax(cur_fits))
                new_pop[worst_i] = elite
                cur_fits[worst_i] = float(prev_fits[elite_idx])

            s_next = rl.state(cur_fits)
            if rl.update(run, s_cur, a_pc, a_pm, s_next, prev_fits, cur_fits):
                rl_switches += 1

            # --- Stage 2: Optimization Stage (LS1-LS7 + DSTM on elite) ---
            for i in range(len(new_pop)):
                run.ensure_time()
                op_kind = run.random.randrange(7)
                new_pop[i] = _local_search_one(run, new_pop[i], op_kind, score_fn, by_region)

            opt_fits = np.asarray([score_fn(c) for c in new_pop], dtype=float)
            best_idx = int(np.argmin(opt_fits))
            tuned = _dstm(run, new_pop[best_idx], score_fn, by_region)
            if score_fn(tuned) <= opt_fits[best_idx]:
                new_pop[best_idx] = tuned
            pop = new_pop
            run.steps += 1
    finally:
        diagnostics.update(
            pop_size=_POP_SIZE,
            epsilon=_EPSILON,
            gamma=_GAMMA,
            alpha=_ALPHA,
            stack_limit=_STACK_LIMIT,
            rl_switches=rl_switches,
            sarsa_steps=sarsa_steps,
            ql_steps=ql_steps,
            final_rl=rl.active,
            scalar_weights=list(_WEIGHTS),
        )
