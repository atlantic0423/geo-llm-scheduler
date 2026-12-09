"""MOEA/D neighborhood structural-objective dissonance selector (MOEAD-B-DIFF).

Selects local-search starting points from the non-dominated Archive front by
comparing adjacent MOEA/D weight neighbors across both decision structure
(Prefill/Decode machine-assignment Hamming distance) and normalized objectives,
while accounting for 900-second tie-peak saturation and recent I05 cone yield.

Instead of returning only an integer index, this module returns a structured
``LSContext`` tuple carrying the seed, its ray weight, the best heterogeneous
MOEA/D neighbor donor, the job-level assignment disagreement set, and a
diagnostic regime tag for downstream local search.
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


@dataclass(frozen=True)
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

    neighborhood_size: int = 8
    pool_size: int = 24
    tau0: float = 0.08
    tie_ratio: float = 0.98
    kv_tail_threshold: float = 0.08
    i05_bins: int = 10
    i05_decay: float = 0.96
    mix_cliff: float = 0.45
    mix_lock: float = 0.35
    mix_gap: float = 0.20
    eps: float = 1e-4
    cache_limit: int = 4096
    shuffle_donor: bool = False

    def __post_init__(self) -> None:
        if self.neighborhood_size < 1 or self.pool_size < 2:
            raise ValueError("Invalid neighborhood or candidate pool size")
        if not 0.0 < self.tie_ratio <= 1.0:
            raise ValueError("tie_ratio must be in (0, 1]")
        if self.tau0 <= 0.0 or self.eps <= 0.0:
            raise ValueError("tau0 and eps must be positive")
        if self.i05_bins < 2 or not 0.0 < self.i05_decay < 1.0:
            raise ValueError("Invalid I05 cone backoff parameters")
        if self.mix_cliff < 0 or self.mix_lock < 0 or self.mix_gap < 0:
            raise ValueError("Mixture weights must be non-negative")
        if self.mix_cliff + self.mix_lock + self.mix_gap <= 0:
            raise ValueError("At least one mixture weight must be positive")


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
    return max(weight[0] * norm_point[0], weight[1] * norm_point[1])


def kv_delay_share(problem: ProblemInstance, candidate: Candidate) -> float:
    """Fraction of total Flow time attributable to cross-machine KV transfer delay."""
    flow = candidate.evaluation.flow
    if not math.isfinite(flow) or flow <= 0.0:
        return 0.0
    ms = candidate.genotype.ms
    kv_total = 0.0
    for j, job in enumerate(problem.jobs):
        if job.kv_delay > 0.0 and ms[2 * j] != ms[2 * j + 1]:
            kv_total += job.kv_delay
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
        self._sig_cache: OrderedDict[Genotype, AssignSig] = OrderedDict()
        self._tie_cache: OrderedDict[tuple[tuple[float, ...], ...], float] = OrderedDict()
        bins = self.config.i05_bins
        self._i05_hits = [0.0] * bins
        self._i05_calls = [0.0] * bins
        self.counts: dict[str, int] = {}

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

    def _signature(self, candidate: Candidate) -> AssignSig:
        key = candidate.genotype
        sig = self._sig_cache.get(key)
        if sig is not None:
            self._sig_cache.move_to_end(key)
            return sig
        sig = assignment_signature(key)
        self._sig_cache[key] = sig
        if len(self._sig_cache) > self.config.cache_limit:
            self._sig_cache.popitem(last=False)
        return sig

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

    def _candidate_pool(self, front_len: int, gaps: list[float], rng: Random) -> list[int]:
        """Select up to ``pool_size`` stratified + high-gap front indices."""
        limit = self.config.pool_size
        if front_len <= limit:
            return list(range(front_len))
        chosen: set[int] = {0, front_len - 1}
        # Stratified anchors across the ordered front
        n_strat = max(2, limit // 2)
        step = (front_len - 1) / (n_strat - 1)
        for k in range(n_strat):
            base = int(round(k * step))
            jitter = rng.randint(-1, 1) if 0 < base < front_len - 1 else 0
            chosen.add(min(front_len - 1, max(0, base + jitter)))
        # Fill remaining slots with top gap indices
        ranked = sorted(range(front_len), key=lambda idx: gaps[idx], reverse=True)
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
        """Choose a seed and paired MOEA/D neighbor donor using structural dissonance."""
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

        # Pre-index feasible population members sorted by ray weight for O(log P) lookup
        pop_entries: list[tuple[float, Candidate, Point]] = []
        for member in population:
            if member.evaluation.feasible:
                mp = member.evaluation.objectives
                mw = frame.weight_for(mp)[0]
                pop_entries.append((mw, member, frame.normalize(mp)))
        pop_entries.sort(key=lambda item: item[0])
        pop_weights = [item[0] for item in pop_entries]
        n_pop = len(pop_entries)

        cliff_scores: list[float] = []
        lock_scores: list[float] = []
        gap_vals: list[float] = []
        best_donors: list[Candidate | None] = []
        tie_vals: list[float] = []
        weights_list: list[tuple[float, float]] = []

        for idx in pool:
            pt = front[idx]
            cand_i = by_objective[pt]
            ms_i = cand_i.genotype.ms
            norm_i = front_norm[idx]
            lam_i = frame.weight_for(pt)
            sat_i = self._tie_sat(cand_i)
            g_ii = tchebycheff_norm(norm_i, lam_i)

            # Weight-adjacent front neighbors B(i)
            lo = max(0, idx - half_nb)
            hi = min(n_front, idx + half_nb + 1)
            neighbors_i: list[tuple[Candidate, Point, tuple[float, float]]] = []
            for j in range(lo, hi):
                if j == idx:
                    continue
                pj = front[j]
                neighbors_i.append((by_objective[pj], front_norm[j], frame.weight_for(pj)))

            # Include up to 2 nearest feasible population members via O(log P) bisect
            if n_pop:
                w0 = lam_i[0]
                pos = bisect_left(pop_weights, w0)
                cand_idxs = [k for k in (pos - 1, pos, pos + 1, pos - 2) if 0 <= k < n_pop]
                cand_idxs.sort(key=lambda k: abs(pop_weights[k] - w0))
                added_pop = 0
                for k in cand_idxs:
                    _, pm, pnorm = pop_entries[k]
                    if pm.genotype != cand_i.genotype:
                        neighbors_i.append((pm, pnorm, frame.weight_for(pm.evaluation.objectives)))
                        added_pop += 1
                        if added_pop >= 2:
                            break

            best_cliff = 0.0
            best_donor: Candidate | None = None
            min_dms = 2.0
            min_dms_obj_jump = 0.0

            for cand_j, norm_j, lam_j in neighbors_i:
                dms = _ms_hamming(ms_i, cand_j.genotype.ms, n_jobs)
                w_dist = abs(lam_i[0] - lam_j[0]) + abs(lam_i[1] - lam_j[1])
                g_ji = tchebycheff_norm(norm_j, lam_i)
                margin = max(0.0, cfg.tau0 - (g_ji - g_ii))
                cliff = (margin / (1.0 + w_dist)) * math.log1p(n_jobs * dms)
                if cliff > best_cliff:
                    best_cliff = cliff
                    best_donor = cand_j

                obj_jump = abs(
                    lam_i[0] * (norm_i[0] - norm_j[0]) + lam_i[1] * (norm_i[1] - norm_j[1])
                )
                if dms < min_dms or (dms == min_dms and obj_jump > min_dms_obj_jump):
                    min_dms = dms
                    min_dms_obj_jump = obj_jump

            backoff = 1.0 - self.i05_rate(lam_i[0])
            lock = (min_dms_obj_jump / (cfg.eps + min_dms)) * (1.0 + sat_i) * backoff

            fail_count = failures.get(pt, 0) if failures is not None else 0
            decay = discount**fail_count
            cliff_scores.append(best_cliff * decay)
            lock_scores.append(lock * decay)
            gap_vals.append(gaps[idx] * decay)
            best_donors.append(best_donor)
            tie_vals.append(sat_i)
            weights_list.append(lam_i)

        max_c = max(cliff_scores, default=0.0) or 1.0
        max_l = max(lock_scores, default=0.0) or 1.0
        max_g = max(gap_vals, default=0.0) or 1.0
        combined = [
            cfg.mix_cliff * (c / max_c)
            + cfg.mix_lock * (lk / max_l)
            + cfg.mix_gap * (g / max_g)
            + 1e-12
            for c, lk, g in zip(cliff_scores, lock_scores, gap_vals)
        ]

        pick_pos = rng.choices(range(len(pool)), weights=combined)[0]
        seed_idx = pool[pick_pos]
        seed_pt = front[seed_idx]
        seed_cand = by_objective[seed_pt]
        lam_star = weights_list[pick_pos]
        cliff_star = cliff_scores[pick_pos]
        lock_star = lock_scores[pick_pos]
        sat_star = tie_vals[pick_pos]
        donor = best_donors[pick_pos]

        if cfg.shuffle_donor and len(pool) > 1:
            others = [pool[k] for k in range(len(pool)) if k != pick_pos]
            donor = by_objective[front[rng.choice(others)]]
            self._inc("shuffled_donor")

        diff_jobs: tuple[int, ...] = ()
        if donor is not None:
            sig_seed = self._signature(seed_cand)
            sig_don = self._signature(donor)
            diff_jobs = tuple(u for u in range(n_jobs) if sig_seed[u] != sig_don[u])

        kv_share = kv_delay_share(problem, seed_cand)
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
