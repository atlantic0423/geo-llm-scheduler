"""MOEA/D neighborhood structural-objective dissonance selector (MOEAD-B-DIFF).

Selects local-search starting points from the non-dominated Archive front by
anchoring on frontier hypervolume gap scores and boosting seeds with either
high structural-cliff donor leverage or high 900-second tie-peak lock (with
cone-level backoff where I05 is already productive).

Returns a structured ``LSContext`` tuple carrying the seed, its ray weight,
the best gap-spanning / structural-cliff MOEA/D neighbor donor, the job-level
assignment disagreement set, and a diagnostic regime tag.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from operator import ne
from random import Random

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.lsv2.frontier import FrozenFrame, gap_scores

REGIMES = ("CLIFF", "PEAK_LOCK", "KV_TAIL")
Point = tuple[float, float]
AssignSig = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class LSContext:
    """Structured selection context passed from MOEAD-B-DIFF to local search."""

    seed_index: int
    seed_point: Point
    seed_candidate: Candidate
    weight: tuple[float, float]
    donor_candidate: Candidate | None
    donor_diff_jobs: tuple[int, ...]
    regime: str
    cliff_score: float
    lock_score: float
    tie_saturation: float


@dataclass(frozen=True)
class BDiffConfig:
    """Explicit hyperparameters of the MOEAD-B-DIFF selector."""

    neighborhood_size: int = 6
    pool_size: int = 12
    tau0: float = 0.20
    tie_ratio: float = 0.98
    kv_tail_threshold: float = 0.08
    i05_bins: int = 10
    i05_decay: float = 0.96
    gap_floor: float = 0.08
    cliff_boost: float = 0.65
    lock_boost: float = 0.45
    gap_bridge_bonus: float = 1.35
    eps: float = 1e-4
    cache_limit: int = 4096
    shuffle_donor: bool = False
    protect_endpoints: bool = True
    visit_decay: float = 0.35
    exhaust_penalty: float = 2.0

    def __post_init__(self) -> None:
        if self.neighborhood_size < 1 or self.pool_size < 2:
            raise ValueError("Invalid neighborhood or candidate pool size")
        if not 0.0 < self.tie_ratio <= 1.0:
            raise ValueError("tie_ratio must be in (0, 1]")
        if self.tau0 <= 0.0 or self.eps <= 0.0:
            raise ValueError("tau0 and eps must be positive")
        if self.i05_bins < 2 or not 0.0 < self.i05_decay < 1.0:
            raise ValueError("Invalid I05 cone backoff parameters")
        if not 0.0 <= self.gap_floor <= 1.0:
            raise ValueError("gap_floor must lie in [0, 1]")
        if self.cliff_boost < 0.0 or self.lock_boost < 0.0 or self.gap_bridge_bonus < 1.0:
            raise ValueError("Invalid boost parameters")
        if self.visit_decay < 0.0 or self.exhaust_penalty < 0.0:
            raise ValueError("visit_decay and exhaust_penalty must be non-negative")


def assignment_signature(genotype: Genotype) -> AssignSig:
    """Extract job-indexed (Prefill machine, Decode machine) pairs from MS."""
    ms = genotype.ms
    return tuple((ms[2 * j], ms[2 * j + 1]) for j in range(len(ms) // 2))


def hamming_ms_distance(sig_a: AssignSig, sig_b: AssignSig) -> float:
    """Normalized machine-assignment Hamming distance in [0, 2]."""
    n_jobs = len(sig_a)
    if n_jobs == 0:
        return 0.0
    diff = 0
    for (pa, da), (pb, db) in zip(sig_a, sig_b):
        if pa != pb:
            diff += 1
        if da != db:
            diff += 1
    return diff / n_jobs


def _ms_hamming(ms_a: tuple[int, ...], ms_b: tuple[int, ...], n_jobs: int) -> float:
    """Fast C-speed normalized MS Hamming distance in [0, 2]."""
    if n_jobs == 0:
        return 0.0
    return sum(map(ne, ms_a, ms_b)) / n_jobs


def tie_saturation(windows: tuple[tuple[float, ...], ...], ratio: float = 0.98) -> float:
    """Average count per region of 900s windows at >= ``ratio`` of regional peak."""
    n_regions = len(windows)
    if n_regions == 0:
        return 0.0
    near_peaks = 0
    for averages in windows:
        if not averages:
            continue
        peak = max(averages)
        if peak <= 0.0:
            continue
        threshold = ratio * peak
        near_peaks += sum(1 for p in averages if p >= threshold)
    return near_peaks / n_regions


def tchebycheff_norm(norm_point: Point, weight: tuple[float, float]) -> float:
    """Normalized Tchebycheff scalarization value for a two-objective point."""
    a = weight[0] * norm_point[0]
    b = weight[1] * norm_point[1]
    return a if a >= b else b


def kv_delay_share(problem: ProblemInstance, candidate: Candidate) -> float:
    """Fraction of total Flow time attributable to cross-machine KV transfer delay."""
    flow = candidate.evaluation.flow
    if not math.isfinite(flow) or flow <= 0.0:
        return 0.0
    ms = candidate.genotype.ms
    kv_total = 0.0
    for j, job in enumerate(problem.jobs):
        kv = job.kv_delay
        if kv > 0.0 and ms[2 * j] != ms[2 * j + 1]:
            kv_total += kv
    return kv_total / flow


def donor_free_context(
    problem: ProblemInstance,
    frame: FrozenFrame,
    front: list[Point],
    seed_index: int,
    seed_candidate: Candidate,
    *,
    tie_ratio: float = 0.98,
    kv_tail_threshold: float = 0.08,
) -> LSContext:
    """Build a donor-free ``LSContext`` for B01 ablations (legacy selector + N-PGLS)."""
    seed_point = front[seed_index]
    weight = frame.weight_for(seed_point)
    sat = tie_saturation(seed_candidate.evaluation.windows, tie_ratio)
    kv_share = kv_delay_share(problem, seed_candidate)
    regime = "KV_TAIL" if kv_share >= kv_tail_threshold else "PEAK_LOCK"
    return LSContext(
        seed_index=seed_index,
        seed_point=seed_point,
        seed_candidate=seed_candidate,
        weight=weight,
        donor_candidate=None,
        donor_diff_jobs=(),
        regime=regime,
        cliff_score=0.0,
        lock_score=0.0,
        tie_saturation=sat,
    )


class BDiffSelector:
    """Incremental MOEA/D structural-objective dissonance root & donor selector."""

    def __init__(self, config: BDiffConfig | None = None) -> None:
        self.config = config or BDiffConfig()
        self._tie_cache: OrderedDict[tuple[tuple[float, ...], ...], float] = OrderedDict()
        self._kv_cache: OrderedDict[tuple[int, tuple[int, ...], float], float] = OrderedDict()
        self._root_visits: OrderedDict[Point, float] = OrderedDict()
        bins = self.config.i05_bins
        self._i05_hits = [0.0] * bins
        self._i05_calls = [0.0] * bins
        self.counts: dict[str, int] = {}

    def record_root_visit(
        self, point: Point, *, produced_entrants: bool, exhausted: bool = False
    ) -> None:
        """Update per-root saturation counter so repeatedly visited roots cool down."""
        prev = self._root_visits.get(point, 0.0)
        if exhausted:
            inc = 1.0 + self.config.exhaust_penalty
            self._inc("root_exhausted")
        elif produced_entrants:
            inc = 0.35
        else:
            inc = 1.0
        self._root_visits[point] = prev + inc
        self._root_visits.move_to_end(point)
        if len(self._root_visits) > self.config.cache_limit:
            self._root_visits.popitem(last=False)

    def _inc(self, name: str, delta: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + delta

    def _bin_of(self, weight_flow: float) -> int:
        bins = self.config.i05_bins
        clamped = min(1.0, max(0.0, weight_flow))
        return min(bins - 1, int(clamped * bins))

    def record_i05_outcome(self, weight_flow: float, admitted: bool) -> None:
        """Update exponentially decayed I05 admission rate for one weight cone."""
        b = self._bin_of(weight_flow)
        decay = self.config.i05_decay
        self._i05_calls[b] = self._i05_calls[b] * decay + 1.0
        self._i05_hits[b] = self._i05_hits[b] * decay + (1.0 if admitted else 0.0)

    def i05_rate(self, weight_flow: float) -> float:
        """Return recent I05 net admission rate in [0, 1] for this weight cone."""
        b = self._bin_of(weight_flow)
        calls = self._i05_calls[b]
        if calls <= 1e-12:
            return 0.0
        return min(1.0, max(0.0, self._i05_hits[b] / calls))

    def _tie_sat(self, candidate: Candidate) -> float:
        key = candidate.evaluation.windows
        val = self._tie_cache.get(key)
        if val is not None:
            self._tie_cache.move_to_end(key)
            return val
        val = tie_saturation(key, self.config.tie_ratio)
        self._tie_cache[key] = val
        if len(self._tie_cache) > self.config.cache_limit:
            self._tie_cache.popitem(last=False)
        return val

    def _kv_share(self, problem: ProblemInstance, candidate: Candidate) -> float:
        key = (id(problem), candidate.genotype.ms, candidate.evaluation.flow)
        val = self._kv_cache.get(key)
        if val is not None:
            self._kv_cache.move_to_end(key)
            return val
        val = kv_delay_share(problem, candidate)
        self._kv_cache[key] = val
        if len(self._kv_cache) > self.config.cache_limit:
            self._kv_cache.popitem(last=False)
        return val

    def _candidate_pool(self, front_len: int, gaps: list[float], rng: Random) -> list[int]:
        """Select up to ``pool_size`` top-gap + stratified front indices."""
        limit = self.config.pool_size
        if front_len <= limit:
            return list(range(front_len))
        chosen: set[int] = {0, front_len - 1}
        # Reserve half the pool for top frontier gaps so HV holes are never missed.
        n_gap = max(2, limit // 2)
        ranked = sorted(range(front_len), key=lambda idx: gaps[idx], reverse=True)
        for idx in ranked:
            if len(chosen) >= n_gap + 2:
                break
            chosen.add(idx)
        # Fill remaining slots with stratified coverage across the front.
        n_strat = max(2, limit - len(chosen) + 2)
        step = (front_len - 1) / max(n_strat - 1, 1)
        for k in range(n_strat):
            if len(chosen) >= limit:
                break
            base = int(round(k * step))
            jitter = rng.randint(-1, 1) if 0 < base < front_len - 1 else 0
            chosen.add(min(front_len - 1, max(0, base + jitter)))
        for idx in ranked:
            if len(chosen) >= limit:
                break
            chosen.add(idx)
        return sorted(chosen)

    def select(
        self,
        problem: ProblemInstance,
        frame: FrozenFrame,
        front: list[Point],
        by_objective: dict[Point, Candidate],
        population: list[Candidate],
        rng: Random,
        *,
        failures: dict[Point, int] | None = None,
        discount: float = 0.5,
        end_bonus: float = 1.0,
    ) -> LSContext:
        """Choose a gap-anchored seed and gap-spanning / structural-cliff MOEA/D donor."""
        if not front:
            raise ValueError("Empty front")
        n_front = len(front)
        n_jobs = len(problem.jobs)
        front_norm = [frame.normalize(p) for p in front]
        gaps = gap_scores(front_norm, end_bonus)

        if n_front == 1:
            cand = by_objective[front[0]]
            self._inc("single_front")
            return donor_free_context(
                problem,
                frame,
                front,
                0,
                cand,
                tie_ratio=self.config.tie_ratio,
                kv_tail_threshold=self.config.kv_tail_threshold,
            )

        pool = self._candidate_pool(n_front, gaps, rng)
        half_nb = max(1, self.config.neighborhood_size // 2)
        cfg = self.config

        # Precompute box areas between consecutive front points to identify gap-facing neighbors.
        boxes = [
            (front_norm[k + 1][0] - front_norm[k][0]) * (front_norm[k][1] - front_norm[k + 1][1])
            for k in range(n_front - 1)
        ]

        # Precompute weights only for touched front indices (pool + their neighborhoods).
        touched: set[int] = set()
        for idx in pool:
            lo = max(0, idx - half_nb)
            hi = min(n_front, idx + half_nb + 1)
            for j in range(lo, hi):
                touched.add(j)
        weights_by_idx: dict[int, tuple[float, float]] = {}
        cands_by_idx: dict[int, Candidate] = {}
        for j in touched:
            pj = front[j]
            zf, zb = front_norm[j]
            zf_c = zf if zf > 1e-6 else 1e-6
            zb_c = zb if zb > 1e-6 else 1e-6
            inv = 1.0 / (zf_c + zb_c)
            weights_by_idx[j] = (zb_c * inv, zf_c * inv)
            cands_by_idx[j] = by_objective[pj]

        # Only scan population for extra donors when the Archive front itself is tiny.
        pop_entries: list[tuple[float, Candidate, Point, tuple[float, float]]] = []
        pop_weights: list[float] = []
        if n_front < 6 and population:
            for member in population:
                if member.evaluation.feasible:
                    mp = member.evaluation.objectives
                    mn = frame.normalize(mp)
                    zf_c = mn[0] if mn[0] > 1e-6 else 1e-6
                    zb_c = mn[1] if mn[1] > 1e-6 else 1e-6
                    inv = 1.0 / (zf_c + zb_c)
                    mw = (zb_c * inv, zf_c * inv)
                    pop_entries.append((mw[0], member, mn, mw))
            pop_entries.sort(key=lambda item: item[0])
            pop_weights = [item[0] for item in pop_entries]
        n_pop = len(pop_entries)

        cliff_scores: list[float] = []
        lock_scores: list[float] = []
        gap_vals: list[float] = []
        decays: list[float] = []
        best_donors: list[Candidate | None] = []
        tie_vals: list[float] = []
        weights_list: list[tuple[float, float]] = []
        inv_tau0 = 1.0 / cfg.tau0

        for idx in pool:
            pt = front[idx]
            cand_i = cands_by_idx[idx]
            ms_i = cand_i.genotype.ms
            norm_i = front_norm[idx]
            lam_i = weights_by_idx[idx]
            sat_i = self._tie_sat(cand_i)
            g_ii = tchebycheff_norm(norm_i, lam_i)

            # Identify the front neighbor bounding this seed's largest empty HV box.
            if idx == 0:
                gap_nb = 1
            elif idx == n_front - 1:
                gap_nb = n_front - 2
            else:
                gap_nb = (idx + 1) if boxes[idx] >= boxes[idx - 1] else (idx - 1)

            lo = max(0, idx - half_nb)
            hi = min(n_front, idx + half_nb + 1)

            best_cliff = -1.0
            best_donor: Candidate | None = None
            min_dms = 2.0
            min_dms_obj_jump = 0.0

            for j in range(lo, hi):
                if j == idx:
                    continue
                cand_j = cands_by_idx[j]
                norm_j = front_norm[j]
                lam_j = weights_by_idx[j]
                dms = _ms_hamming(ms_i, cand_j.genotype.ms, n_jobs)
                w_dist = abs(lam_i[0] - lam_j[0]) + abs(lam_i[1] - lam_j[1])
                g_ji = tchebycheff_norm(norm_j, lam_i)
                excess = g_ji - g_ii
                comp = 1.0 / (1.0 + (excess * inv_tau0 if excess > 0.0 else 0.0))
                cliff = (comp / (1.0 + w_dist)) * math.log1p(n_jobs * dms)
                if j == gap_nb and dms > 0.0:
                    cliff *= cfg.gap_bridge_bonus
                if cliff > best_cliff:
                    best_cliff = cliff
                    best_donor = cand_j

                obj_jump = abs(
                    lam_i[0] * (norm_i[0] - norm_j[0]) + lam_i[1] * (norm_i[1] - norm_j[1])
                )
                if dms < min_dms or (dms == min_dms and obj_jump > min_dms_obj_jump):
                    min_dms = dms
                    min_dms_obj_jump = obj_jump

            if n_pop:
                w0 = lam_i[0]
                pos = bisect_left(pop_weights, w0)
                cand_idxs = [k for k in (pos - 1, pos, pos + 1) if 0 <= k < n_pop]
                cand_idxs.sort(key=lambda k: abs(pop_weights[k] - w0))
                added_pop = 0
                for k in cand_idxs:
                    _, pm, pnorm, plam = pop_entries[k]
                    if pm.genotype == cand_i.genotype:
                        continue
                    dms = _ms_hamming(ms_i, pm.genotype.ms, n_jobs)
                    w_dist = abs(lam_i[0] - plam[0]) + abs(lam_i[1] - plam[1])
                    g_ji = tchebycheff_norm(pnorm, lam_i)
                    excess = g_ji - g_ii
                    comp = 1.0 / (1.0 + (excess * inv_tau0 if excess > 0.0 else 0.0))
                    cliff = (comp / (1.0 + w_dist)) * math.log1p(n_jobs * dms)
                    if cliff > best_cliff:
                        best_cliff = cliff
                        best_donor = pm
                    added_pop += 1
                    if added_pop >= 2:
                        break

            if best_cliff < 0.0:
                best_cliff = 0.0
            backoff = 1.0 - self.i05_rate(lam_i[0])
            lock = (min_dms_obj_jump / (cfg.eps + min_dms)) * (1.0 + sat_i) * backoff

            fail_count = failures.get(pt, 0) if failures is not None else 0
            visits = self._root_visits.get(pt, 0.0)
            visit_factor = 1.0 / (1.0 + cfg.visit_decay * visits) if visits > 0.0 else 1.0
            decay = (discount**fail_count) * visit_factor
            cliff_scores.append(best_cliff)
            lock_scores.append(lock)
            gap_vals.append(gaps[idx])
            decays.append(decay)
            best_donors.append(best_donor)
            tie_vals.append(sat_i)
            weights_list.append(lam_i)

        max_c = max(cliff_scores, default=0.0) or 1.0
        max_l = max(lock_scores, default=0.0) or 1.0
        max_g = max(gap_vals, default=0.0) or 1.0
        g_floor = cfg.gap_floor
        g_span = 1.0 - g_floor
        combined = [
            (g_floor + g_span * (g / max_g))
            * (1.0 + cfg.cliff_boost * (c / max_c) + cfg.lock_boost * (lk / max_l))
            * dec
            + 1e-12
            for c, lk, g, dec in zip(cliff_scores, lock_scores, gap_vals, decays)
        ]

        pick_pos = rng.choices(range(len(pool)), weights=combined)[0]
        seed_idx = pool[pick_pos]
        seed_pt = front[seed_idx]
        seed_cand = cands_by_idx[seed_idx]
        lam_star = weights_list[pick_pos]
        cliff_star = cliff_scores[pick_pos]
        lock_star = lock_scores[pick_pos]
        sat_star = tie_vals[pick_pos]
        donor = best_donors[pick_pos]
        if cfg.protect_endpoints and n_front >= 3 and (seed_idx == 0 or seed_idx == n_front - 1):
            donor = None
            self._inc("endpoint_donor_protected")
        elif cfg.shuffle_donor and len(pool) > 1:
            others = [pool[k] for k in range(len(pool)) if k != pick_pos]
            donor = cands_by_idx[rng.choice(others)]
            self._inc("shuffled_donor")

        diff_jobs: tuple[int, ...] = ()
        if donor is not None:
            ms_s = seed_cand.genotype.ms
            ms_d = donor.genotype.ms
            diff_jobs = tuple(
                u
                for u in range(n_jobs)
                if ms_s[2 * u] != ms_d[2 * u] or ms_s[2 * u + 1] != ms_d[2 * u + 1]
            )

        kv_share = self._kv_share(problem, seed_cand)
        if kv_share >= cfg.kv_tail_threshold:
            regime = "KV_TAIL"
        elif cliff_star >= lock_star and diff_jobs:
            regime = "CLIFF"
        else:
            regime = "PEAK_LOCK"

        self._inc("selected")
        self._inc("regime:" + regime)
        return LSContext(
            seed_index=seed_idx,
            seed_point=seed_pt,
            seed_candidate=seed_cand,
            weight=lam_star,
            donor_candidate=donor,
            donor_diff_jobs=diff_jobs,
            regime=regime,
            cliff_score=cliff_star,
            lock_score=lock_star,
            tie_saturation=sat_star,
        )


__all__ = [
    "AssignSig",
    "BDiffConfig",
    "BDiffSelector",
    "LSContext",
    "REGIMES",
    "assignment_signature",
    "donor_free_context",
    "hamming_ms_distance",
    "kv_delay_share",
    "tchebycheff_norm",
    "tie_saturation",
]
