"""Compiled scan for the bounded Stage B0.2 assignment neighborhood."""

import math

import numpy as np
from numba import njit  # type: ignore[import-untyped]

# Both limbs are stored as signed integers; normalization is unnecessary
# until conversion because the preflight bounds the entire accumulator.
_RADIX = 1 << 30


@njit(inline="always")
def _seconds(hi, lo, scale):
    return (float(hi) * _RADIX + float(lo)) * scale


@njit
def _ordered(values):
    out = np.empty_like(values)
    for i in range(len(out)):
        v = np.rint(values[i] * 1e9)
        k = i
        while k > 0 and out[k - 1] < v:
            out[k] = out[k - 1]
            k -= 1
        out[k] = v
    return out


@njit
def _compare(values, other):
    for i in range(len(values)):
        if values[i] < other[i]:
            return -1
        if values[i] > other[i]:
            return 1
    return 0


@njit
def _multiset_difference(left, right, width, left_cursor, right_cursor):
    """Compare ordered axis rankings after cancelling shared machine rows."""
    left_cursor[:] = 0
    right_cursor[:] = 0
    for _ in range(width * 7):
        biggest_l = -1.0
        biggest_r = -1.0
        left_row = right_row = 0
        for i in range(width):
            if left_cursor[i] < 7 and left[i, left_cursor[i]] > biggest_l:
                biggest_l = left[i, left_cursor[i]]
                left_row = i
            if right_cursor[i] < 7 and right[i, right_cursor[i]] > biggest_r:
                biggest_r = right[i, right_cursor[i]]
                right_row = i
        if biggest_l < biggest_r:
            return -1
        if biggest_l > biggest_r:
            return 1
        left_cursor[left_row] += 1
        right_cursor[right_row] += 1
    return 0


@njit
def _refresh(ms, duration, chain, m, first, second, largest_job):
    for axis in range(3):
        first[m, axis] = 0.0
        second[m, axis] = 0.0
        largest_job[m, axis] = -1
    for j in range(len(ms)):
        for t in range(3):
            if t < 2:
                if ms[j, t] != m:
                    continue
                v = duration[j, t]
            else:
                if ms[j, 0] != m or ms[j, 1] != m:
                    continue
                v = chain[j]
            if v >= first[m, t]:
                second[m, t] = first[m, t]
                first[m, t] = v
                largest_job[m, t] = j
            elif v > second[m, t]:
                second[m, t] = v


@njit
def _region_max(ledger, pools, scale, region, minus, plus, job, phase, ticks):
    peak = 0.0
    for a in range(5):
        hi0, lo0 = ledger[region, 0, a]
        hi1, lo1 = ledger[region, 1, a]
        if minus >= 0:
            if phase != 1:
                hi0 -= ticks[job, minus, 0, a, 0]
                lo0 -= ticks[job, minus, 0, a, 1]
            if phase != 0:
                hi1 -= ticks[job, minus, 1, a, 0]
                lo1 -= ticks[job, minus, 1, a, 1]
        if plus >= 0:
            if phase != 1:
                hi0 += ticks[job, plus, 0, a, 0]
                lo0 += ticks[job, plus, 0, a, 1]
            if phase != 0:
                hi1 += ticks[job, plus, 1, a, 0]
                lo1 += ticks[job, plus, 1, a, 1]
        if pools[region, 0]:
            peak = max(peak, _seconds(hi0 + hi1, lo0 + lo1, scale[a]) / pools[region, 0])
        if pools[region, 1]:
            peak = max(peak, _seconds(hi0, lo0, scale[a]) / pools[region, 1])
        if pools[region, 2]:
            peak = max(peak, _seconds(hi1, lo1, scale[a]) / pools[region, 2])
    return peak


@njit
def _scan(
    ms,
    ticks,
    scale,
    dur,
    chain,
    kv,
    regions,
    pools,
    candidates,
    stage,
    ledger,
    first,
    second,
    leader,
    groups,
    pool_class,
    phase_a,
    tol,
):
    machines = len(stage)
    axes = np.empty((machines, 7))
    keys = np.empty_like(axes)
    peaks = np.empty(machines)
    for m in range(machines):
        for a in range(5):
            hi = stage[m, 0, a, 0] + stage[m, 1, a, 0]
            lo = stage[m, 0, a, 1] + stage[m, 1, a, 1]
            axes[m, a] = _seconds(hi, lo, scale[a])
        axes[m, 5] = max(first[m, 0], first[m, 1])
        axes[m, 6] = first[m, 2]
        keys[m] = _ordered(axes[m])
        peaks[m] = axes[m].max()
    peak = peaks.max()
    rp = np.zeros(len(pools))
    reg_key = rp.copy()
    if phase_a:
        for r in range(len(rp)):
            rp[r] = _region_max(ledger, pools, scale, r, -1, -1, 0, 2, ticks)
        reg_key = _ordered(rp)
    candidate_reg = reg_key.copy()
    best_reg = reg_key.copy()
    best_j = best_s = best_d = best_t = -1
    best_kv = 0.0
    best_m1 = np.zeros(7)
    best_m2 = np.zeros(7)
    left = np.empty((4, 7))
    right = np.empty((4, 7))
    reg_values = rp.copy()
    m1 = np.empty(7)
    m2 = np.empty(7)
    # Equal profiles on the same source have identical A effects.
    # Candidate order is job then destination, so keep the lowest job id.
    seen = np.full((machines, len(ms)), -1, np.int64)
    region_cache = np.zeros((machines, len(rp)))
    region_job = np.full(machines, -1, np.int64)
    lc = np.empty(4, np.int64)
    rc = np.empty(4, np.int64)
    for i in range(len(candidates)):
        j, eligible_source, dst, t = candidates[i]
        src = ms[j, 0]
        if ms[j, 1] != src or src == dst:
            continue
        if phase_a:
            g = groups[j]
            representative = seen[src, g]
            if representative >= 0 and representative != j:
                continue
            seen[src, g] = j
        elif src != eligible_source or peaks[src] < peak - tol:
            continue
        relation = 0
        if phase_a:
            r1, r2 = regions[src], regions[dst]
            cls = pool_class[dst]
            if pool_class[src] == cls:
                candidate_reg = reg_key
            else:
                if region_job[cls] != j:
                    reg_values[:] = rp
                    if r1 == r2:
                        reg_values[r1] = _region_max(
                            ledger, pools, scale, r1, src, dst, j, t, ticks
                        )
                    else:
                        reg_values[r1] = _region_max(ledger, pools, scale, r1, src, -1, j, t, ticks)
                        reg_values[r2] = _region_max(ledger, pools, scale, r2, -1, dst, j, t, ticks)
                    region_cache[cls] = _ordered(reg_values)
                    region_job[cls] = j
                candidate_reg = region_cache[cls]
            relation = _compare(candidate_reg, best_reg)
            if relation > 0:
                continue
        for a in range(5):
            ah = al = dh = dl = 0
            for ph in range(2):
                ah += stage[src, ph, a, 0]
                al += stage[src, ph, a, 1]
                dh += stage[dst, ph, a, 0]
                dl += stage[dst, ph, a, 1]
                if t == 2 or t == ph:
                    ah -= ticks[j, src, ph, a, 0]
                    al -= ticks[j, src, ph, a, 1]
                    dh += ticks[j, dst, ph, a, 0]
                    dl += ticks[j, dst, ph, a, 1]
            m1[a] = _seconds(ah, al, scale[a])
            m2[a] = _seconds(dh, dl, scale[a])
        p = first[src, 0] if t == 1 or leader[src, 0] != j else second[src, 0]
        d = first[src, 1] if t == 0 or leader[src, 1] != j else second[src, 1]
        m1[5] = max(p, d)
        m1[6] = first[src, 2] if leader[src, 2] != j else second[src, 2]
        p = max(first[dst, 0], dur[j, 0]) if t != 1 else first[dst, 0]
        d = max(first[dst, 1], dur[j, 1]) if t != 0 else first[dst, 1]
        m2[5] = max(p, d)
        m2[6] = max(first[dst, 2], chain[j]) if t == 2 else first[dst, 2]
        new_peak = max(m1.max(), m2.max())
        if new_peak > peak + tol:
            continue
        if not phase_a:
            for m in range(machines):
                if m != src and m != dst:
                    new_peak = max(new_peak, peaks[m])
            if new_peak >= peak - tol:
                ties = 0
                for a in range(7):
                    ties += int(m1[a] >= peak - tol) + int(m2[a] >= peak - tol)
                    ties -= int(axes[src, a] >= peak - tol) + int(axes[dst, a] >= peak - tol)
                if ties >= 0:
                    continue
        k1 = _ordered(m1)
        k2 = _ordered(m2)
        if relation == 0:
            left[0], left[1] = k1, k2
            if best_j < 0:
                right[0], right[1] = keys[src], keys[dst]
                if _multiset_difference(left, right, 2, lc, rc) >= 0 and (
                    phase_a or new_peak >= peak - tol
                ):
                    continue
            else:
                left[2], left[3] = keys[best_s], keys[best_d]
                right[0], right[1] = best_m1, best_m2
                right[2], right[3] = keys[src], keys[dst]
                lex = _multiset_difference(left, right, 4, lc, rc)
                if lex > 0:
                    continue
                if lex == 0:
                    if phase_a:
                        if (j, dst) >= (best_j, best_d):
                            continue
                    else:
                        p1, d1 = (src, dst) if t == 1 else (dst, src)
                        bp, bd = (best_s, best_d) if best_t == 1 else (best_d, best_s)
                        if (kv[j], j, p1, d1) >= (best_kv, best_j, bp, bd):
                            continue
        if phase_a:
            best_reg[:] = candidate_reg
        best_m1, best_m2 = k1, k2
        best_j, best_s, best_d, best_t = j, src, dst, t
        best_kv = kv[j]
    return best_j, best_s, best_d, best_t, peak


@njit
def scan_repair(
    ms,
    ticks,
    scale,
    dur,
    chain,
    kv,
    regions,
    pools,
    a,
    b,
    groups,
    pool_class,
    allow_a,
    allow_b,
    a_limit,
    cap,
    tol,
):
    """Return the exact-ledger skeleton and the move counts."""
    machines = len(regions)
    stage = np.zeros((machines, 2, 5, 2), np.int64)
    ledger = np.zeros((len(pools), 2, 5, 2), np.int64)
    first = np.empty((machines, 3))
    second = np.empty_like(first)
    leader = np.empty((machines, 3), np.int64)
    for j in range(len(ms)):
        for t in range(2):
            m = ms[j, t]
            stage[m, t] += ticks[j, m, t]
            ledger[regions[m], t] += ticks[j, m, t]
    for m in range(machines):
        _refresh(ms, dur, chain, m, first, second, leader)
    a_moves = b_moves = retained = 0
    committed = ms.copy()
    committed_peak = math.inf
    for phase in range(2):
        phase_a = phase == 0
        if (phase_a and not allow_a) or (not phase_a and not allow_b):
            continue
        proposals = a if phase_a else b
        limit = a_limit if phase_a else cap
        for iteration in range(limit + int(not phase_a)):
            j, src, dst, t, peak = _scan(
                ms,
                ticks,
                scale,
                dur,
                chain,
                kv,
                regions,
                pools,
                proposals,
                stage,
                ledger,
                first,
                second,
                leader,
                groups,
                pool_class,
                phase_a,
                tol,
            )
            if not phase_a and peak < committed_peak - tol:
                committed = ms.copy()
                committed_peak = peak
                retained = b_moves
            if j < 0 or iteration == limit:
                break
            for ph in range(2):
                if t == 2 or t == ph:
                    stage[src, ph] -= ticks[j, src, ph]
                    stage[dst, ph] += ticks[j, dst, ph]
                    ledger[regions[src], ph] -= ticks[j, src, ph]
                    ledger[regions[dst], ph] += ticks[j, dst, ph]
                    ms[j, ph] = dst
            _refresh(ms, dur, chain, src, first, second, leader)
            _refresh(ms, dur, chain, dst, first, second, leader)
            if phase_a:
                a_moves += 1
            else:
                b_moves += 1
        if phase_a:
            committed = ms.copy()
    return committed, a_moves, retained, b_moves - retained
