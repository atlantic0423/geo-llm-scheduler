"""Population-based iterated greedy adaptation from Zhao et al. (IEEE TCYB 2025)."""

from __future__ import annotations

from typing import Any

import numpy as np

from geo_llm_scheduler.archive.pareto import dominates
from geo_llm_scheduler.domain.models import Candidate, Genotype
from geo_llm_scheduler.scheduling.timing import critical_times, legal_bounds, move
from research.baselines2026._baseline_common import ExactRun, Genome, select_indices

_POP_SIZE = 60
_ALPHA = 0.7
_BETA = 0.7
_EPSILON = 0.15
_PC = 0.8
_PM = 0.2
_DC_POS_CAP = 4
_ESS_SOL_CAP = 8
_ESS_OP_CAP = 10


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


def _pair_energy(run: ExactRun, job: int, pair: tuple[int, int]) -> float:
    p = run.problem
    j = p.jobs[job]
    ep = (p.floor_kw(pair[0]) + p.load_kw(2 * job, pair[0])) * j.prefill.duration
    ed = (p.floor_kw(pair[1]) + p.load_kw(2 * job + 1, pair[1])) * j.decode.duration
    return ep + ed


def _init_individual(run: ExactRun, strategy: int) -> Genome:
    """Construct one initial individual following Algorithm 2 strategies I1-I5."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    if strategy == 4:
        return run.random_genome()

    if strategy == 3:
        job_order = sorted(
            range(n),
            key=lambda j: (
                len(run.legal[j]),
                p.jobs[j].prefill.duration + p.jobs[j].decode.duration,
                rng.random(),
            ),
        )
        os_list: list[int] = []
        for j in job_order:
            os_list.append(j)
            os_list.append(j)
    else:
        os_list = list(range(n)) * 2
        rng.shuffle(os_list)
        seen: set[int] = set()
        job_order = []
        for j in os_list:
            if j not in seen:
                seen.add(j)
                job_order.append(j)

    ms = [0] * (2 * n)
    workload = [0.0] * len(p.instances)
    for j in job_order:
        pairs = run.legal[j]
        if strategy == 0:
            pair = min(pairs, key=lambda pd: (_pair_duration(run, j, pd), rng.random()))
        elif strategy in (1, 3):
            pair = min(
                pairs,
                key=lambda pd: (
                    workload[pd[0]] + workload[pd[1]],
                    _pair_duration(run, j, pd),
                    rng.random(),
                ),
            )
        else:
            pair = min(
                pairs,
                key=lambda pd: (
                    _pair_energy(run, j, pd),
                    _pair_duration(run, j, pd),
                    rng.random(),
                ),
            )
        ms[2 * j] = pair[0]
        ms[2 * j + 1] = pair[1]
        workload[pair[0]] += p.jobs[j].prefill.duration
        workload[pair[1]] += p.jobs[j].decode.duration
    return Genome(Genotype(tuple(ms), tuple(os_list)), (0.0,) * n)


def _nondominated(pool: list[Candidate]) -> list[Candidate]:
    if not pool:
        return []
    unique: list[Candidate] = []
    seen: set[tuple[Genotype, tuple[float, ...]]] = set()
    for cand in pool:
        key = (cand.genotype, cand.schedule.starts)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    front: list[Candidate] = []
    for i, ci in enumerate(unique):
        if any(i != j and dominates(cj, ci) for j, cj in enumerate(unique)):
            continue
        front.append(ci)
    return front


def _rebuild_population(pool: list[Candidate], size: int) -> list[Candidate]:
    unique: list[Candidate] = []
    seen: set[tuple[Genotype, tuple[float, ...]]] = set()
    for cand in pool:
        key = (cand.genotype, cand.schedule.starts)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    if len(unique) <= size:
        return unique
    values = np.asarray([c.evaluation.objectives for c in unique], dtype=float)
    chosen, _, _ = select_indices(values, size)
    return [unique[i] for i in chosen]


def _candidate_positions(run: ExactRun, length: int, cap: int) -> list[int]:
    if length + 1 <= cap:
        return list(range(length + 1))
    picks = {0, length}
    while len(picks) < cap:
        picks.add(run.random.randrange(length + 1))
    return sorted(picks)


def _dc_one(
    run: ExactRun,
    cand: Candidate,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    d_ops: int,
    scale: tuple[float, float],
    weight: float,
) -> Candidate:
    """Execute Algorithm 3 adaptive destruction-construction covering Fig. 5 cases 1-3."""
    rng = run.random
    n = len(run.legal)
    ms = list(cand.genotype.ms)
    order = list(cand.genotype.os)
    available = list(range(n))
    rng.shuffle(available)
    rem = d_ops
    current = cand

    def score(c: Candidate) -> float:
        f, b = c.evaluation.objectives
        return weight * f / scale[0] + (1.0 - weight) * b / scale[1]

    for j in available:
        if rem <= 0:
            break
        run.ensure_time()
        if rem == 1:
            # Fig. 5 Case 1 (n_j = 2 > d_rem = 1): reinsert one op inside same region assignment.
            idxs = [idx for idx, v in enumerate(order) if v == j]
            pick_idx = rng.choice(idxs)
            order.pop(pick_idx)
            best_c: Candidate | None = None
            best_pos = pick_idx
            for pos in _candidate_positions(run, len(order), _DC_POS_CAP):
                trial_os = tuple(order[:pos] + [j] + order[pos:])
                trial = run.evaluate(Genome(Genotype(tuple(ms), trial_os), (0.0,) * n), "pbiga:dc")
                if best_c is None or score(trial) < score(best_c):
                    best_c = trial
                    best_pos = pos
            order.insert(best_pos, j)
            if best_c is not None:
                current = best_c
            rem = 0
            run.stats["dc_case1"] += 1
        else:
            # Fig. 5 Cases 2 & 3 (n_j = 2 <= d_rem): remove full job and reinsert across legal regions.
            order = [v for v in order if v != j]
            regions = list(by_region[j].keys())
            rng.shuffle(regions)
            chosen_regions = regions[: min(len(regions), _DC_POS_CAP)]
            best_c = None
            best_ms_pair = (ms[2 * j], ms[2 * j + 1])
            best_os = current.genotype.os
            positions = _candidate_positions(run, len(order), max(2, _DC_POS_CAP))
            for r in chosen_regions:
                pair = rng.choice(by_region[j][r])
                p1 = rng.choice(positions)
                p2 = rng.randrange(p1 + 1, len(order) + 2)
                trial_os_list = list(order)
                trial_os_list.insert(p1, j)
                trial_os_list.insert(p2, j)
                trial_ms = list(ms)
                trial_ms[2 * j] = pair[0]
                trial_ms[2 * j + 1] = pair[1]
                trial = run.evaluate(
                    Genome(Genotype(tuple(trial_ms), tuple(trial_os_list)), (0.0,) * n),
                    "pbiga:dc",
                )
                if best_c is None or score(trial) < score(best_c):
                    best_c = trial
                    best_ms_pair = pair
                    best_os = tuple(trial_os_list)
            ms[2 * j] = best_ms_pair[0]
            ms[2 * j + 1] = best_ms_pair[1]
            order = list(best_os)
            if best_c is not None:
                current = best_c
            rem -= 2
            run.stats["dc_case23"] += 1
    return current


def _pox_ux_mutate(
    run: ExactRun,
    a: Genotype,
    b: Genotype,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> tuple[Genotype, Genotype]:
    """Apply POX on OS, job-linked UX on MS, and randomized legal mutation."""
    rng = run.random
    n = len(run.legal)
    if rng.random() < _PC:
        cut = rng.randint(1, max(1, n - 1)) if n > 1 else 1
        j1 = set(rng.sample(range(n), cut))
        fill1 = iter(j for j in b.os if j not in j1)
        os1 = [j if j in j1 else next(fill1) for j in a.os]
        fill2 = iter(j for j in a.os if j in j1)
        os2 = [j if j not in j1 else next(fill2) for j in b.os]
        ms1 = list(a.ms)
        ms2 = list(b.ms)
        for j in range(n):
            if rng.random() < 0.5:
                ms1[2 * j : 2 * j + 2] = b.ms[2 * j : 2 * j + 2]
                ms2[2 * j : 2 * j + 2] = a.ms[2 * j : 2 * j + 2]
        run.stats["global_crossovers"] += 1
    else:
        os1, ms1 = list(a.os), list(a.ms)
        os2, ms2 = list(b.os), list(b.ms)

    children: list[Genotype] = []
    for ms, os_vec in ((ms1, os1), (ms2, os2)):
        if rng.random() < _PM:
            j = rng.randrange(n)
            region = run.problem.instances[ms[2 * j]].region
            op_phase = rng.randrange(2)
            op = 2 * j + op_phase
            alts = [m for m in run.problem.eligible(op, region) if m != ms[op]]
            if alts:
                ms[op] = rng.choice(alts)
            else:
                pairs = [pd for pd in by_region[j][region] if pd != (ms[2 * j], ms[2 * j + 1])]
                if pairs:
                    ms[2 * j : 2 * j + 2] = rng.choice(pairs)
            run.stats["global_mutations"] += 1
        children.append(Genotype(tuple(ms), tuple(os_vec)))
    return children[0], children[1]


def _critical_region_and_jobs(run: ExactRun, cand: Candidate) -> tuple[int, list[int]]:
    p = run.problem
    g, s = cand.genotype, cand.schedule
    reg_flow = [0.0] * len(p.regions)
    reg_jobs: list[list[tuple[float, int]]] = [[] for _ in p.regions]
    for j, job in enumerate(p.jobs):
        r = p.instances[g.ms[2 * j]].region
        fl = s.end(p, 2 * j + 1) - job.release
        reg_flow[r] += fl
        reg_jobs[r].append((fl, j))
    crit_r = max(range(len(p.regions)), key=lambda r: (reg_flow[r], len(reg_jobs[r])))
    ranked = sorted(reg_jobs[crit_r], reverse=True)
    top_k = max(1, len(ranked) // 4)
    return crit_r, [j for _, j in ranked[:top_k]]


def _op_positions(os_vec: tuple[int, ...], n: int) -> list[int]:
    pos = [-1] * (2 * n)
    seen = [0] * n
    for idx, j in enumerate(os_vec):
        pos[2 * j + seen[j]] = idx
        seen[j] += 1
    return pos


def _apply_ls(
    run: ExactRun,
    cand: Candidate,
    action: int,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
) -> Candidate:
    """Apply one of PBIGA's 6 local search operators (LS1-LS6)."""
    p = run.problem
    rng = run.random
    n = len(p.jobs)
    g = cand.genotype
    ms = list(g.ms)
    order = list(g.os)
    run.stats[f"ls{action + 1}_calls"] += 1

    if action == 0:
        # LS1: Random swap in OS.
        i, k = rng.sample(range(len(order)), 2)
        order[i], order[k] = order[k], order[i]
    elif action == 1:
        # LS2: Backward insertion in OS (insert latter before earlier).
        i, k = sorted(rng.sample(range(len(order)), 2))
        val = order.pop(k)
        order.insert(i, val)
    elif action == 2:
        # LS3: Subsequence inversion in OS.
        i, k = sorted(rng.sample(range(len(order)), 2))
        order[i : k + 1] = reversed(order[i : k + 1])
    elif action == 3:
        # LS4: N6 critical-block move on contiguous same-machine operations in critical region.
        crit_r, crit_jobs = _critical_region_and_jobs(run, cand)
        s = cand.schedule
        blocks: list[list[int]] = []
        for m, srv in enumerate(p.instances):
            if srv.region != crit_r:
                continue
            ops_m = sorted(
                (
                    (s.starts[o], s.end(p, o), o)
                    for o in range(2 * n)
                    if g.ms[o] == m
                ),
                key=lambda x: (x[0], x[2]),
            )
            cur_block: list[int] = []
            prev_end = -1e9
            for st, en, o in ops_m:
                if cur_block and st <= prev_end + 1e-6:
                    cur_block.append(o)
                else:
                    if len(cur_block) >= 3:
                        blocks.append(cur_block)
                    cur_block = [o]
                prev_end = max(prev_end, en)
            if len(cur_block) >= 3:
                blocks.append(cur_block)
        op_pos = _op_positions(g.os, n)
        if blocks:
            b_idx = rng.randrange(len(blocks))
            blk = blocks[b_idx]
            head_op, tail_op = blk[0], blk[-1]
            mids = blk[1:-1]
            if b_idx == 0:
                # First critical block: insert intermediate after tail.
                mid_op = rng.choice(mids)
                p_mid, p_tail = op_pos[mid_op], op_pos[tail_op]
                if p_mid != p_tail:
                    tok = order.pop(p_mid)
                    t_idx = p_tail if p_mid > p_tail else p_tail - 1
                    order.insert(min(len(order), t_idx + 1), tok)
            elif b_idx == len(blocks) - 1:
                # Last critical block: insert intermediate before head.
                mid_op = rng.choice(mids)
                p_mid, p_head = op_pos[mid_op], op_pos[head_op]
                if p_mid != p_head:
                    tok = order.pop(p_mid)
                    h_idx = p_head if p_mid > p_head else p_head - 1
                    order.insert(max(0, h_idx), tok)
            else:
                # Middle critical block: one intermediate before head, another after tail.
                mid1 = rng.choice(mids)
                p_mid1, p_head = op_pos[mid1], op_pos[head_op]
                if p_mid1 != p_head:
                    tok = order.pop(p_mid1)
                    h_idx = p_head if p_mid1 > p_head else p_head - 1
                    order.insert(max(0, h_idx), tok)
                if len(mids) >= 2:
                    mid2 = rng.choice([o for o in mids if o != mid1])
                    op_pos2 = _op_positions(tuple(order), n)
                    p_mid2, p_tail = op_pos2[mid2], op_pos2[tail_op]
                    if p_mid2 != p_tail:
                        tok = order.pop(p_mid2)
                        t_idx = p_tail if p_mid2 > p_tail else p_tail - 1
                        order.insert(min(len(order), t_idx + 1), tok)
        else:
            j = rng.choice(crit_jobs)
            pos_j = [idx for idx, v in enumerate(order) if v == j]
            p_pick = rng.choice(pos_j)
            tok = order.pop(p_pick)
            order.insert(rng.randrange(len(order) + 1), tok)
    elif action == 4:
        # LS5: Critical-path machine reselection within the same region.
        crit_r, crit_jobs = _critical_region_and_jobs(run, cand)
        j = rng.choice(crit_jobs)
        op = 2 * j + rng.randrange(2)
        alts = [m for m in p.eligible(op, crit_r) if m != ms[op]]
        if alts:
            ms[op] = rng.choice(alts)
        else:
            pairs = [pd for pd in by_region[j][crit_r] if pd != (ms[2 * j], ms[2 * j + 1])]
            if pairs:
                ms[2 * j : 2 * j + 2] = rng.choice(pairs)
    else:
        # LS6: Critical-factory job transfer (move all ops of a critical job to another region).
        crit_r, crit_jobs = _critical_region_and_jobs(run, cand)
        movable = [j for j in crit_jobs if len(by_region[j]) > 1]
        if not movable:
            movable = [j for j in range(n) if len(by_region[j]) > 1]
        if movable:
            j = rng.choice(movable)
            cur_r = p.instances[ms[2 * j]].region
            other_rs = [r for r in by_region[j] if r != cur_r]
            if other_rs:
                target_r = rng.choice(other_rs)
                ms[2 * j : 2 * j + 2] = rng.choice(by_region[j][target_r])
                order = [v for v in order if v != j]
                p1 = rng.randrange(len(order) + 1)
                order.insert(p1, j)
                p2 = rng.randrange(p1 + 1, len(order) + 1)
                order.insert(p2, j)

    return run.evaluate(Genome(Genotype(tuple(ms), tuple(order)), (0.0,) * n), f"pbiga:ls{action + 1}")


def _ess_full_active(run: ExactRun, cand: Candidate) -> Candidate:
    """Apply PBIGA Fig. 7(b) admissible right-shift without delaying any Decode or Flow."""
    p = run.problem
    g = cand.genotype
    best = cand
    n = len(p.jobs)
    slack_ops: list[tuple[float, int, float, float]] = []
    for j in range(n):
        op = 2 * j
        lo, hi = legal_bounds(p, g, best.schedule, op)
        cur = best.schedule.starts[op]
        if hi - cur > 1e-6:
            slack_ops.append((hi - cur, op, cur, hi))
    if not slack_ops:
        return best
    slack_ops.sort(reverse=True)
    for _, op, _, _ in slack_ops[:_ESS_OP_CAP]:
        run.ensure_time()
        lo, hi = legal_bounds(p, g, best.schedule, op)
        cur = best.schedule.starts[op]
        if hi - cur <= 1e-6:
            continue
        r = p.instances[g.ms[op]].region
        cands_t = {hi}
        for t in critical_times(p, g, best.schedule, op):
            if cur + 1e-6 < t <= hi + 1e-9:
                cands_t.add(min(t, hi))
        for seg in p.regions[r].tariffs:
            if cur + 1e-6 < seg.start <= hi:
                cands_t.add(seg.start)
        sorted_t = sorted(cands_t, reverse=True)[:4]
        for target in sorted_t:
            run.ensure_time()
            moved = move(p, g, best.schedule, op, target)
            if moved is None:
                continue
            run.stats["ess_attempts"] += 1
            trial = run.evaluate_timing(g, moved, "pbiga:ess")
            if trial.evaluation.bill < best.evaluation.bill - 1e-9:
                best = trial
                run.stats["ess_improvements"] += 1
                break
    return best


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Run Population-Based Iterated Greedy with Q-learning LS selection and full-active ESS."""
    p = run.problem
    n = len(p.jobs)
    by_region = _by_region(run)

    qscore = np.zeros(6, dtype=float)
    st = np.zeros(6, dtype=np.int64)
    t_cnt = np.zeros(6, dtype=np.int64)
    pop: list[Candidate] = []

    def choose_ls() -> int:
        untried = np.flatnonzero(t_cnt == 0)
        if len(untried):
            return int(untried[0])
        if run.random.random() < _EPSILON:
            return run.random.randrange(6)
        best_val = float(qscore.max())
        ties = np.flatnonzero(qscore >= best_val - 1e-12)
        return int(run.rng.choice(ties))

    def run_q_ls(front: list[Candidate]) -> list[Candidate]:
        out: list[Candidate] = list(front)
        targets = front if len(front) <= 15 else run.random.sample(front, 15)
        for sol in targets:
            run.ensure_time()
            action = choose_ls()
            trial = _apply_ls(run, sol, action, by_region)
            t_cnt[action] += 1
            improved = dominates(trial, sol) or (
                not dominates(sol, trial)
                and not any(dominates(m, trial) for m in front)
            )
            if improved:
                st[action] += 1
                eps_rate = float(st[action]) / float(t_cnt[action])
                qscore[action] = _BETA * qscore[action] + _ALPHA * eps_rate
                out.append(trial)
                run.stats["q_ls_improvements"] += 1
            else:
                qscore[action] = _BETA * qscore[action]
            run.stats["q_updates"] += 1
        return _nondominated(out)

    try:
        # Algorithm 1 Line 1: Hybrid initialization (5 strategies x 20%).
        for idx in range(_POP_SIZE):
            run.ensure_time()
            strat = idx % 5
            cand = run.evaluate(_init_individual(run, strat), f"pbiga:init_{strat + 1}")
            pop.append(cand)
            run.stats[f"init_I{strat + 1}"] += 1
        run.init_seconds = run.clock() - run.started
        f0 = max(min(c.evaluation.flow for c in pop), 1e-9)
        b0 = max(min(c.evaluation.bill for c in pop), 1e-9)
        scale = (f0, b0)

        # Algorithm 1 Lines 2-4: Initial nondominated extraction + Q-LS + rebuild Pop.
        front = _nondominated(pop)
        front = run_q_ls(front)
        pop = _rebuild_population([*pop, *front], _POP_SIZE)

        # Algorithm 1 Lines 5-12: Main loop.
        while run.running():
            # Line 6: Adaptive destruction-construction on Pop.
            max_d = max(2, min(6, round(0.05 * n)))
            d_ops = run.random.randint(1, max_d)
            dc_pop: list[Candidate] = []
            for idx, ind in enumerate(pop):
                run.ensure_time()
                w = (idx % 5) / 4.0
                dc_pop.append(_dc_one(run, ind, by_region, d_ops, scale, w))

            # Line 7: Global search (POX + job-linked UX + randomized mutation).
            perm = list(range(len(dc_pop)))
            run.random.shuffle(perm)
            gs_pop: list[Candidate] = []
            for idx in range(0, len(perm) - 1, 2):
                run.ensure_time()
                g1, g2 = _pox_ux_mutate(
                    run, dc_pop[perm[idx]].genotype, dc_pop[perm[idx + 1]].genotype, by_region
                )
                gs_pop.append(run.evaluate(Genome(g1, (0.0,) * n), "pbiga:global"))
                gs_pop.append(run.evaluate(Genome(g2, (0.0,) * n), "pbiga:global"))
            if len(perm) % 2 == 1:
                gs_pop.append(dc_pop[perm[-1]])

            # Lines 8-9: Nondominated front + Q-learning local search.
            pool = [*pop, *dc_pop, *gs_pop]
            front = _nondominated(pool)
            front = run_q_ls(front)

            # Line 10: Full-Active Energy-Saving Strategy on A.
            ess_targets = front if len(front) <= _ESS_SOL_CAP else run.random.sample(front, _ESS_SOL_CAP)
            ess_out = [_ess_full_active(run, sol) for sol in ess_targets]

            # Line 11: Rebuild population from A + pool via dominance/crowding acceptance.
            pop = _rebuild_population([*pool, *front, *ess_out], _POP_SIZE)
            run.steps += 1
    finally:
        diagnostics.update(
            pop_size=_POP_SIZE,
            alpha=_ALPHA,
            beta=_BETA,
            qscore=qscore.tolist(),
            ls_success=st.tolist(),
            ls_trials=t_cnt.tolist(),
        )
