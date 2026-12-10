"""Neural / Potential-Guided Local Search (N-PGLS) with unbiased atomic moves.

This module implements a non-Destroy-and-Repair (Non-D&R) local search engine
operating exclusively on minimal legal atomic edits of ``Genotype(ms, os)``:

- ``M1_OS``: unbiased legal same-machine local OS shifts within ``+-os_shift_radius``
  preserving only Prefill-before-Decode precedence;
- ``M2_INTRA``: unbiased enumeration of EVERY eligible server in the job's current
  region for ``ms[2*u]`` and ``ms[2*u+1]`` (colocation emerges naturally);
- ``M3_DONOR``: single-job ``(ms[2*u], ms[2*u+1])`` pair alignment toward the
  MOEA/D neighbor donor provided by ``MOEAD-B-DIFF``;
- ``M3_REGION``: unbiased single-job cross-region moves to eligible pairs in
  other regions so donor-free ablations (``B01``) retain cross-region reachability.

No handcrafted blocker, peak-only, or busy-only pre-filters are applied during
move generation: all move ranking is governed solely by the augmented potential
field ``H_theta`` and online Guided Local Search (GLS) feature penalties, while
every accepted trajectory transition and Archive entrant is verified through
``EvaluationGateway.evaluate`` (SSGS + exact evaluator ground truth).

Performance design (semantics-preserving pure Python):
- Flattened read-only ``ProblemCache`` avoids repeated ``profile/eligible/tariff`` calls.
- Lazy ``Genotype`` materialization avoids copying 2*N-element tuples for rejected
  screened candidates: only the Top-B evaluated winners are materialized.
- Monotone ``prefix_max_end`` arrays enable O(log |O_m|) binary-search queue lookup.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from random import Random

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.engine.evaluation import (
    CommitDeadlineReached,
    EvaluationCapReached,
    EvaluationGateway,
)
from geo_llm_scheduler.lsv2.b_diff_selector import LSContext
from geo_llm_scheduler.lsv2.frontier import FrozenFrame, IncrementalFrontHV
from geo_llm_scheduler.lsv2.npgls_model import (
    NPGLSModel,
    PotentialField,
    ProblemCache,
    get_problem_cache,
)

WINDOW_SECONDS = 900.0
INV_WINDOW_SECONDS = 1.0 / WINDOW_SECONDS
INV_3600 = 1.0 / 3600.0
MOVE_KINDS = ("M1_OS", "M2_INTRA", "M3_DONOR", "M3_REGION")


@dataclass(frozen=True)
class NPGLSConfig:
    """Explicit hyperparameters for one N-PGLS atomic trajectory."""

    steps: int = 6
    focus_jobs: int = 6
    cross_region_jobs: int = 3
    cross_region_pairs_per_region: int = 2
    eval_budget: int = 2
    os_shift_radius: int = 2
    max_stalls: int = 2
    soft_peak_threshold: float = 0.85
    gls_peak_threshold: float = 0.90
    aug_tch_rho: float = 0.05
    skip_cached_genotypes: bool = True
    focus_temperature: float = 0.0
    move_temperature: float = 0.0
    stratified_eval: bool = False
    max_consec_plateau_steps: int | None = None
    max_plateau_tch_regression: float = 0.04

    def __post_init__(self) -> None:
        if self.steps < 1 or self.focus_jobs < 1 or self.eval_budget < 1:
            raise ValueError("steps, focus_jobs, and eval_budget must be >= 1")
        if self.os_shift_radius < 1 or self.max_stalls < 1:
            raise ValueError("os_shift_radius and max_stalls must be >= 1")
        if self.cross_region_jobs < 0 or self.cross_region_pairs_per_region < 1:
            raise ValueError("Invalid cross_region parameters")
        if not 0.0 <= self.soft_peak_threshold < 1.0:
            raise ValueError("soft_peak_threshold must lie in [0, 1)")
        if not 0.0 <= self.gls_peak_threshold <= 1.0:
            raise ValueError("gls_peak_threshold must lie in [0, 1]")
        if self.focus_temperature < 0.0 or self.move_temperature < 0.0:
            raise ValueError("focus_temperature and move_temperature must be non-negative")
        if self.max_consec_plateau_steps is not None and self.max_consec_plateau_steps < 0:
            raise ValueError("max_consec_plateau_steps must be non-negative or None")
        if self.max_plateau_tch_regression < 0.0:
            raise ValueError("max_plateau_tch_regression must be non-negative")


@dataclass(frozen=True, slots=True)
class AtomicMove:
    """One minimal legal atomic edit descriptor for ``Genotype(ms, os)``."""

    kind: str
    job: int
    genotype: Genotype | None = None
    ms_changes: tuple[tuple[int, int, int], ...] = ()
    # (op, target_op, direction: -1 earlier / +1 later, pos_in_os, tgt_pos_in_os)
    os_shift: tuple[int, int, int, int, int] | None = None


def materialize_move(base: Genotype, move: AtomicMove) -> Genotype:
    """Materialize a concrete ``Genotype(ms, os)`` from an ``AtomicMove`` descriptor."""
    if move.genotype is not None:
        return move.genotype
    if move.os_shift is not None:
        _, _, _, pos, tgt_pos = move.os_shift
        buf = list(base.os)
        job_val = buf.pop(pos)
        buf.insert(tgt_pos, job_val)
        return Genotype(base.ms, tuple(buf))
    ms_buf = list(base.ms)
    for op, _, new_m in move.ms_changes:
        ms_buf[op] = new_m
    return Genotype(tuple(ms_buf), base.os)


@dataclass(slots=True)
class GLSPenalties:
    """Trajectory-local online Guided Local Search penalty state."""

    values: dict[tuple[str, int, int], int] = field(default_factory=dict)
    updates: int = 0

    def get(self, key: tuple[str, int, int]) -> int:
        return self.values.get(key, 0)

    def bump(self, key: tuple[str, int, int]) -> int:
        new_val = self.values.get(key, 0) + 1
        self.values[key] = new_val
        self.updates += 1
        return new_val


@dataclass(frozen=True, slots=True)
class NPGLSStepTelemetry:
    """Per-step execution record for diagnostics and Phase 0/1 analysis."""

    step: int
    moves_generated: int
    moves_evaluated: int
    best_est_delta: float
    accepted: bool
    accepted_kind: str | None
    potential_before: float
    potential_after: float
    bill_delta: float
    flow_delta: float
    gls_bumped: bool
    entrants: int


@dataclass(frozen=True)
class NPGLSTrajectoryResult:
    """Complete outcome and microsecond timing breakdown of one N-PGLS trajectory."""

    final_candidate: Candidate
    entrants: tuple[Candidate, ...]
    steps_executed: int
    exact_evals: int
    accepted_moves: int
    accepted_by_kind: dict[str, int]
    gls_updates: int
    plateau_steps: int
    plateau_escapes: int
    hv_gain: float
    bill_gain: float
    flow_gain: float
    stopped_reason: str
    model_s: float
    gen_s: float
    screen_s: float
    exact_s: float
    step_logs: tuple[NPGLSStepTelemetry, ...]
    skipped_cached: int = 0
    novelty_exhausted: bool = False


class OnlineNPGLSAdapter:
    """Sign-preserving multiplicative online potential learner & HV-rate OS/MS allocator.

    Adapts in real time from exact ``EvaluationGateway`` outcomes (zero extra
    evaluations) without ever injecting additive constant biases that corrupt
    first-order physics:
    1. Cone-conditioned discounted linear ``delta_hv / eval`` rate allocator over
       ``OS`` (``M1_OS``) vs ``MS`` (``M2_INTRA / M3_DONOR / M3_REGION``) with an
       anti-starvation 1:1 balance floor.
    2. Multiplicative log-weight adaptation ``w_k(t) = w_k^(0) * exp(theta_k(t))``
       over the 5 physical potential terms ``(w_peak, w_tou, w_kv, w_floor, w_donor)``,
       updated via bounded advantage-weighted policy gradient on exact ``delta_hv``
       (clamped to ``theta_k in [-0.6, +0.6]``, i.e. multipliers in ``[0.55, 1.82]``).
    """

    def __init__(
        self,
        *,
        lr: float = 0.06,
        l2_decay: float = 0.02,
        log_clip: float = 0.60,
        bandit_decay: float = 0.992,
        pair_balance_prob: float = 0.85,
        cone_conditioned_weights: bool = True,
        scale_normalize: bool = True,
    ) -> None:
        if lr <= 0.0 or log_clip <= 0.0 or not 0.0 < bandit_decay <= 1.0:
            raise ValueError("Invalid OnlineNPGLSAdapter hyperparameters")
        if not 0.0 <= pair_balance_prob <= 1.0:
            raise ValueError("pair_balance_prob must lie in [0, 1]")
        self.lr = lr
        self.l2_decay = l2_decay
        self.log_clip = log_clip
        self.bandit_decay = bandit_decay
        self.pair_balance_prob = pair_balance_prob
        self.cone_conditioned_weights = cone_conditioned_weights
        self.scale_normalize = scale_normalize
        # Cone-conditioned log-multipliers for (w_peak, w_tou, w_kv, w_floor, w_donor):
        # Cone 0: flow-oriented (lam_f >= 0.5), Cone 1: bill-oriented (lam_f < 0.5).
        # At t=0 all zeros == exact NOVEL_PHYS identity.
        self.log_mult_cones: list[list[float]] = [[0.0] * 5, [0.0] * 5]
        self._scale_ema: list[float] = [0.0] * 5
        # Class 0: OS (M1_OS), Class 1: MS (M2_INTRA / M3_DONOR / M3_REGION)
        self._hv_sum: list[list[float]] = [[0.0, 0.0], [0.0, 0.0]]
        self._ev_cnt: list[list[float]] = [[1.0, 1.0], [1.0, 1.0]]
        self._hv_ema: float = 0.0
        self._adv_ema: float = 0.0
        self.observations: int = 0
        self.os_slots_allocated: int = 0
        self.ms_slots_allocated: int = 0

    @property
    def log_mult(self) -> tuple[float, ...]:
        """Mean log-multipliers across cones for backward-compatible inspection."""
        c0, c1 = self.log_mult_cones
        return tuple(0.5 * (c0[k] + c1[k]) for k in range(5))

    def adapt_field(self, field: PotentialField, lam_flow: float = 0.5) -> PotentialField:
        """Apply bounded positive multipliers to ``field.weights`` (exact identity at t=0)."""
        cone = (0 if lam_flow >= 0.5 else 1) if self.cone_conditioned_weights else 0
        lm = self.log_mult_cones[cone]
        if not any(lm):
            return field
        w = field.weights
        new_w = replace(
            w,
            w_peak=w.w_peak * math.exp(lm[0]),
            w_tou=w.w_tou * math.exp(lm[1]),
            w_kv=w.w_kv * math.exp(lm[2]),
            w_floor=w.w_floor * math.exp(lm[3]),
            w_donor=w.w_donor * math.exp(lm[4]),
        )
        return replace(field, weights=new_w)

    def _hv_rate(self, cone: int, cls: int) -> float:
        return self._hv_sum[cone][cls] / max(self._ev_cnt[cone][cls], 1e-9)

    def allocate_slots(self, lam_flow: float, eval_budget: int, rng: Random) -> tuple[int, int]:
        """Allocate ``eval_budget`` between ``OS`` and ``MS`` using linear HV/eval rates."""
        if eval_budget <= 0:
            return 0, 0
        cone = 0 if lam_flow >= 0.5 else 1
        r0 = self._hv_rate(cone, 0)
        r1 = self._hv_rate(cone, 1)
        tot = r0 + r1
        p_os = ((r0 + 0.05 * tot) / (1.10 * tot)) if tot > 1e-12 else 0.5
        if eval_budget == 1:
            n_os = 1 if rng.random() < p_os else 0
            n_ms = 1 - n_os
        elif eval_budget == 2:
            if rng.random() < self.pair_balance_prob:
                n_os, n_ms = 1, 1
            elif rng.random() < p_os:
                n_os, n_ms = 2, 0
            else:
                n_os, n_ms = 0, 2
        else:
            n_os = 1
            n_ms = 1
            for _ in range(eval_budget - 2):
                if rng.random() < p_os:
                    n_os += 1
                else:
                    n_ms += 1
        self.os_slots_allocated += n_os
        self.ms_slots_allocated += n_ms
        return n_os, n_ms

    def observe(
        self,
        snap: _StepSnapshot,
        move: AtomicMove,
        *,
        reward: float,
        entered_archive: bool,
        hv_delta: float = 0.0,
    ) -> None:
        """Update linear HV-rate allocator and multiplicative physical potential weights."""
        cone = 0 if snap.context.weight[0] >= 0.5 else 1
        cls = 0 if move.kind == "M1_OS" else 1
        dec = self.bandit_decay
        self._hv_sum[cone][cls] *= dec
        self._ev_cnt[cone][cls] = 1.0 + (self._ev_cnt[cone][cls] - 1.0) * dec
        self._ev_cnt[cone][cls] += 1.0

        if hv_delta > 1e-12:
            self._hv_sum[cone][cls] += hv_delta
            if self._hv_ema <= 1e-12:
                self._hv_ema = hv_delta
            else:
                self._hv_ema = 0.96 * self._hv_ema + 0.04 * hv_delta
            score = min(1.0, hv_delta / (hv_delta + self._hv_ema))
        elif entered_archive:
            self._hv_sum[cone][cls] += 0.05 * self._hv_ema
            score = 0.25
        else:
            score = 0.15 if reward > 0.0 else 0.0

        # Zero-mean advantage relative to running EMA score baseline
        self._adv_ema = 0.97 * self._adv_ema + 0.03 * score
        adv = score - self._adv_ema

        # Only adapt the 5 physical potential terms (soft_peak, tou, kv, floor, donor):
        # indices (3, 4, 6, 7, 8) in extract_move_delta_features.
        # A negative physical delta (-d_k > 0) means the move IMPROVED term k; if adv > 0,
        # boost w_k; if adv < 0 (the proxy term led to a dead move), gently damp w_k!
        raw_feats = extract_move_delta_features(snap, move)
        term_deltas = (raw_feats[3], raw_feats[4], raw_feats[6], raw_feats[7], raw_feats[8])
        lr = self.lr
        keep = 1.0 - lr * self.l2_decay
        clip = self.log_clip
        w_cone = cone if self.cone_conditioned_weights else 0
        lm = self.log_mult_cones[w_cone]
        scale_ema = self._scale_ema
        use_sn = self.scale_normalize
        for idx_k, d_val in enumerate(term_deltas):
            if d_val == 0.0:
                if not use_sn:
                    lm[idx_k] *= keep
                continue
            ad = d_val if d_val >= 0.0 else -d_val
            if use_sn:
                prev_s = scale_ema[idx_k]
                cur_s = ad if prev_s <= 1e-12 else (0.98 * prev_s + 0.02 * ad)
                scale_ema[idx_k] = cur_s
                imp = (-d_val) / (ad + cur_s)
            else:
                imp = (-d_val) / (1.0 + ad)
            val = lm[idx_k] * keep + lr * adv * imp
            if val > clip:
                val = clip
            elif val < -clip:
                val = -clip
            lm[idx_k] = val
        self.observations += 1

    def summary(self) -> dict[str, object]:
        """Return compact JSON-serializable summary of learned online state."""
        names = ("peak", "tou", "kv", "floor", "donor")
        return {
            "observations": self.observations,
            "os_slots": self.os_slots_allocated,
            "ms_slots": self.ms_slots_allocated,
            "hv_ema": round(self._hv_ema, 6),
            "os_hv_rate_flow": round(self._hv_rate(0, 0), 6),
            "ms_hv_rate_flow": round(self._hv_rate(0, 1), 6),
            "os_hv_rate_bill": round(self._hv_rate(1, 0), 6),
            "ms_hv_rate_bill": round(self._hv_rate(1, 1), 6),
            "mults": {k: round(math.exp(v), 4) for k, v in zip(names, self.log_mult)},
            "mults_flow": {k: round(math.exp(v), 4) for k, v in zip(names, self.log_mult_cones[0])},
            "mults_bill": {k: round(math.exp(v), 4) for k, v in zip(names, self.log_mult_cones[1])},
        }


@dataclass(frozen=True, slots=True)
class _TrajectoryRef:
    """Fixed root-level reference scales so SoftPeak stays strictly monotone."""

    pc: ProblemCache
    ideal_f: float
    ideal_b: float
    inv_span_f: float
    inv_span_b: float
    span_f: float
    span_b: float
    inv_bill_scale: float
    ref_peaks: tuple[float, ...]
    inv_ref_peaks: tuple[float, ...]
    dem_weights: tuple[float, ...]
    donor_ms: tuple[int, ...] | None
    donor_diff_set: frozenset[int]
    inv_donor_denom: float


@dataclass(frozen=True, slots=True)
class _StepSnapshot:
    """O(|O|) per-step index shared by focus selection and O(1) move screening."""

    problem: ProblemInstance
    pc: ProblemCache
    candidate: Candidate
    context: LSContext
    field: PotentialField
    penalties: GLSPenalties
    ref: _TrajectoryRef
    config: NPGLSConfig
    starts: tuple[float, ...]
    ends: tuple[float, ...]
    waits: tuple[float, ...]
    mach_ops: tuple[tuple[tuple[float, float, int], ...], ...]
    mach_prefix_max_end: tuple[tuple[float, ...], ...]
    mach_wait: tuple[float, ...]
    mach_busy_sec: tuple[float, ...]
    op_downstream_queued: tuple[int, ...]
    op_pos_in_os: tuple[int, ...]
    mach_os_seq: tuple[tuple[tuple[int, int], ...], ...]
    win_peaks: tuple[float, ...]
    base_tch: float
    cmax: float
    cmax_op: int
    cmax_second: float


def _build_trajectory_ref(
    problem: ProblemInstance,
    root: Candidate,
    frame: FrozenFrame,
    context: LSContext,
    field: PotentialField,
) -> _TrajectoryRef:
    pc = get_problem_cache(problem)
    span_f = frame.nadir[0] - frame.ideal[0]
    span_b = frame.nadir[1] - frame.ideal[1]
    if span_f <= 1e-9 * max(1.0, abs(root.evaluation.flow)):
        span_f = max(abs(root.evaluation.flow), 1.0)
    if span_b <= 1e-9 * max(1.0, abs(root.evaluation.bill)):
        span_b = max(abs(root.evaluation.bill), 1.0)
    bill_scale = max(abs(root.evaluation.bill), span_b, 1.0)

    windows = root.evaluation.windows
    ref_peaks = tuple(
        max(windows[r], default=0.0) if r < len(windows) else 0.0 for r in range(pc.n_regions)
    )
    inv_ref_peaks = tuple((1.0 / rp) if rp > 1e-12 else 0.0 for rp in ref_peaks)
    total_dem = sum(pc.reg_dem_rate[r] * ref_peaks[r] for r in range(pc.n_regions))
    dem_norm_base = max(total_dem, span_b, 1.0)
    dem_weights = tuple(
        (pc.reg_dem_rate[r] * ref_peaks[r]) / dem_norm_base for r in range(pc.n_regions)
    )

    donor_ms = context.donor_candidate.genotype.ms if context.donor_candidate is not None else None
    diff_set = frozenset(context.donor_diff_jobs) if donor_ms is not None else frozenset()
    donor_denom = max(sum(field.gamma_jobs), float(pc.n_jobs), 1.0)
    return _TrajectoryRef(
        pc=pc,
        ideal_f=frame.ideal[0],
        ideal_b=frame.ideal[1],
        inv_span_f=1.0 / span_f,
        inv_span_b=1.0 / span_b,
        span_f=span_f,
        span_b=span_b,
        inv_bill_scale=1.0 / bill_scale,
        ref_peaks=ref_peaks,
        inv_ref_peaks=inv_ref_peaks,
        dem_weights=dem_weights,
        donor_ms=donor_ms,
        donor_diff_set=diff_set,
        inv_donor_denom=1.0 / donor_denom,
    )


def _aug_tch(
    flow: float, bill: float, weight: tuple[float, float], ref: _TrajectoryRef, rho: float
) -> float:
    lf_zf = weight[0] * (flow - ref.ideal_f) * ref.inv_span_f
    lb_zb = weight[1] * (bill - ref.ideal_b) * ref.inv_span_b
    hi = lf_zf if lf_zf >= lb_zb else lb_zb
    return hi + rho * (lf_zf + lb_zb)


def _soft_peak_cell(
    power: float, inv_ref_peak: float, thr: float, inv_one_minus_thr: float
) -> float:
    if inv_ref_peak == 0.0 or power <= 0.0:
        return 0.0
    excess = power * inv_ref_peak - thr
    if excess <= 0.0:
        return 0.0
    return (excess * excess) * inv_one_minus_thr


def _machine_busy_index(
    pc: ProblemCache, candidate: Candidate
) -> tuple[
    tuple[tuple[tuple[float, float, int], ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
]:
    n_mach = pc.n_mach
    buckets: list[list[tuple[float, float, int]]] = [[] for _ in range(n_mach)]
    ms = candidate.genotype.ms
    starts = candidate.schedule.starts
    op_dur = pc.op_dur
    for o in range(pc.n_ops):
        a = starts[o]
        buckets[ms[o]].append((a, a + op_dur[o], o))

    mach_ops: list[tuple[tuple[float, float, int], ...]] = []
    prefix_ends: list[tuple[float, ...]] = []
    busy_secs: list[float] = []
    for ops in buckets:
        if len(ops) > 1:
            ops.sort()
        mach_ops.append(tuple(ops))
        total = 0.0
        cur_a = -1.0
        cur_b = -1.0
        max_end = -1.0
        pends: list[float] = []
        for a, b, _ in ops:
            if b > max_end:
                max_end = b
            pends.append(max_end)
            if b <= a:
                continue
            if cur_b < 0.0:
                cur_a, cur_b = a, b
            elif a <= cur_b:
                if b > cur_b:
                    cur_b = b
            else:
                total += cur_b - cur_a
                cur_a, cur_b = a, b
        if cur_b > cur_a:
            total += cur_b - cur_a
        prefix_ends.append(tuple(pends))
        busy_secs.append(total)
    return tuple(mach_ops), tuple(prefix_ends), tuple(busy_secs)


def _active_gls_features(
    pc: ProblemCache,
    candidate: Candidate,
    ref: _TrajectoryRef,
    config: NPGLSConfig,
    mach_wait: tuple[float, ...],
) -> dict[tuple[str, int, int], float]:
    """Return active GLS features mapped to their dimensionless physical utility."""
    active: dict[tuple[str, int, int], float] = {}
    windows = candidate.evaluation.windows
    gls_thr = config.gls_peak_threshold
    inv_span_f = ref.inv_span_f
    for r, avgs in enumerate(windows):
        rp = ref.ref_peaks[r]
        if rp <= 1e-12:
            continue
        thr = gls_thr * rp
        inv_rp = ref.inv_ref_peaks[r]
        dw = ref.dem_weights[r]
        for w_idx, p in enumerate(avgs):
            if p >= thr:
                u_val = dw * (p * inv_rp)
                active[("win", r, w_idx)] = u_val if u_val > 1e-6 else 1e-6
    for m, w_sum in enumerate(mach_wait):
        if w_sum > 1e-9:
            u_val = w_sum * inv_span_f
            active[("mach", m, 0)] = u_val if u_val > 1e-6 else 1e-6
    ms = candidate.genotype.ms
    job_kv = pc.job_kv
    for u in range(pc.n_jobs):
        kv = job_kv[u]
        if kv > 0.0 and ms[2 * u] != ms[2 * u + 1]:
            u_val = kv * inv_span_f
            active[("kv", u, 0)] = u_val if u_val > 1e-6 else 1e-6
    return active


def exact_augmented_potential(
    problem: ProblemInstance,
    candidate: Candidate,
    frame: FrozenFrame,
    context: LSContext,
    field: PotentialField,
    penalties: GLSPenalties,
    config: NPGLSConfig | None = None,
    *,
    ref: _TrajectoryRef | None = None,
    busy_secs: tuple[float, ...] | None = None,
    mach_wait: tuple[float, ...] | None = None,
) -> float:
    """Compute exact augmented potential ``H_theta`` from an exact-evaluated candidate."""
    cfg = config or NPGLSConfig()
    if not candidate.evaluation.feasible:
        return float("inf")
    tref = ref or _build_trajectory_ref(problem, context.seed_candidate, frame, context, field)
    pc = tref.pc
    w = field.weights
    ev = candidate.evaluation
    ms = candidate.genotype.ms

    tch = _aug_tch(ev.flow, ev.bill, context.weight, tref, cfg.aug_tch_rho)

    # 1. Smooth tie-peak potential over all 900s regional windows
    soft_peak = 0.0
    if w.w_peak > 0.0:
        thr = cfg.soft_peak_threshold
        inv_omt = 1.0 / (1.0 - thr)
        for r, avgs in enumerate(ev.windows):
            inv_rp = tref.inv_ref_peaks[r]
            if inv_rp == 0.0:
                continue
            dw = tref.dem_weights[r]
            alpha_r = field.alpha_windows[r] if r < len(field.alpha_windows) else ()
            n_ar = len(alpha_r)
            default_a = alpha_r[-1] if n_ar else 1.0
            for idx_w, p in enumerate(avgs):
                cell = _soft_peak_cell(p, inv_rp, thr, inv_omt)
                if cell > 0.0:
                    a_rw = alpha_r[idx_w] if idx_w < n_ar else default_a
                    soft_peak += dw * a_rw * cell

    # 2. Normalized TOU energy term
    tou_term = ev.tou * tref.inv_bill_scale if w.w_tou > 0.0 else 0.0

    # 3. Cross-machine KV delay term
    kv_term = 0.0
    if w.w_kv > 0.0:
        kv_total = 0.0
        job_kv = pc.job_kv
        for u in range(pc.n_jobs):
            kv = job_kv[u]
            if kv > 0.0 and ms[2 * u] != ms[2 * u + 1]:
                kv_total += kv
        kv_term = kv_total * tref.inv_span_f

    # 4. Busy-machine floor energy term
    floor_term = 0.0
    if w.w_floor > 0.0:
        bsecs = busy_secs
        if bsecs is None:
            _, _, bsecs = _machine_busy_index(pc, candidate)
        floor_cny = 0.0
        mach_region = pc.mach_region
        mach_floor = pc.mach_floor
        mean_tariffs = pc.mean_tariffs
        for m, sec in enumerate(bsecs):
            if sec > 0.0:
                floor_cny += mach_floor[m] * (sec * INV_3600) * mean_tariffs[mach_region[m]]
        floor_term = floor_cny * tref.inv_bill_scale

    # 5. MOEA/D neighbor donor disagreement term
    donor_term = 0.0
    if tref.donor_ms is not None and tref.donor_diff_set and w.w_donor > 0.0:
        dms = tref.donor_ms
        gammas = field.gamma_jobs
        n_g = len(gammas)
        diff_w = 0.0
        for u in tref.donor_diff_set:
            op_p = 2 * u
            if ms[op_p] != dms[op_p] or ms[op_p + 1] != dms[op_p + 1]:
                diff_w += gammas[u] if u < n_g else 1.0
        donor_term = diff_w * tref.inv_donor_denom

    # 6. Online GLS penalty term
    gls_term = 0.0
    if w.eta_gls > 0.0 and penalties.values:
        mw = mach_wait
        if mw is None:
            waits = candidate.schedule.resource_wait
            m_list = [0.0] * pc.n_mach
            if len(waits) == pc.n_ops:
                for o in range(pc.n_ops):
                    wt = waits[o]
                    if wt > 0.0:
                        m_list[ms[o]] += wt
            mw = tuple(m_list)
        active = _active_gls_features(pc, candidate, tref, cfg, mw)
        for feat, p_val in penalties.values.items():
            if feat in active:
                gls_term += float(p_val)

    return (
        tch
        + w.w_peak * soft_peak
        + w.w_tou * tou_term
        + w.w_kv * kv_term
        + w.w_floor * floor_term
        + w.w_donor * donor_term
        + w.eta_gls * gls_term
    )


def _build_step_snapshot(
    problem: ProblemInstance,
    candidate: Candidate,
    context: LSContext,
    field: PotentialField,
    penalties: GLSPenalties,
    ref: _TrajectoryRef,
    config: NPGLSConfig,
) -> _StepSnapshot:
    pc = ref.pc
    starts = candidate.schedule.starts
    op_dur = pc.op_dur
    ends = tuple(starts[o] + op_dur[o] for o in range(pc.n_ops))
    raw_waits = candidate.schedule.resource_wait
    waits = raw_waits if len(raw_waits) == pc.n_ops else (0.0,) * pc.n_ops
    mach_ops, mach_prefix_end, mach_busy = _machine_busy_index(pc, candidate)

    ms = candidate.genotype.ms
    m_wait = [0.0] * pc.n_mach
    for o in range(pc.n_ops):
        wt = waits[o]
        if wt > 0.0:
            m_wait[ms[o]] += wt

    op_downstream = [0] * pc.n_ops
    for ops in mach_ops:
        n_m = len(ops)
        if n_m < 2:
            continue
        cluster_start = ops[-1][0]
        queued_behind = 0
        for idx_m in range(n_m - 1, -1, -1):
            a_m, b_m, op_id = ops[idx_m]
            if idx_m < n_m - 1 and b_m < cluster_start - 1e-6:
                queued_behind = 0
                cluster_start = a_m
            elif a_m < cluster_start:
                cluster_start = a_m
            op_downstream[op_id] = queued_behind
            if waits[op_id] > 1e-6:
                queued_behind += 1

    op_pos = [-1] * pc.n_ops
    mach_os_lists: list[list[tuple[int, int]]] = [[] for _ in range(pc.n_mach)]
    seen = [0] * pc.n_jobs
    for pos, job_idx in enumerate(candidate.genotype.os):
        s_cnt = seen[job_idx]
        op = 2 * job_idx + s_cnt
        seen[job_idx] = s_cnt + 1
        op_pos[op] = pos
        mach_os_lists[ms[op]].append((pos, op))

    win_peaks = tuple(max(avgs, default=0.0) for avgs in candidate.evaluation.windows)
    ev = candidate.evaluation
    base_tch = _aug_tch(ev.flow, ev.bill, context.weight, ref, config.aug_tch_rho)
    cmax = 0.0
    cmax_op = -1
    cmax_second = 0.0
    for o_id, e_val in enumerate(ends):
        if e_val >= cmax:
            cmax_second = cmax
            cmax = e_val
            cmax_op = o_id
        elif e_val > cmax_second:
            cmax_second = e_val
    return _StepSnapshot(
        problem=problem,
        pc=pc,
        candidate=candidate,
        context=context,
        field=field,
        penalties=penalties,
        ref=ref,
        config=config,
        starts=starts,
        ends=ends,
        waits=waits,
        mach_ops=mach_ops,
        mach_prefix_max_end=mach_prefix_end,
        mach_wait=tuple(m_wait),
        mach_busy_sec=mach_busy,
        op_downstream_queued=tuple(op_downstream),
        op_pos_in_os=tuple(op_pos),
        mach_os_seq=tuple(tuple(seq) for seq in mach_os_lists),
        win_peaks=win_peaks,
        base_tch=base_tch,
        cmax=cmax,
        cmax_op=cmax_op,
        cmax_second=cmax_second,
    )


def select_focus_jobs(
    snap: _StepSnapshot,
    k: int,
    *,
    rng: Random | None = None,
    shuffle_scores: bool = False,
    temperature: float = 0.0,
) -> tuple[int, ...]:
    """Rank jobs purely by local augmented-potential stress and return top ``k``."""
    pc = snap.pc
    n_jobs = pc.n_jobs
    if k >= n_jobs:
        if shuffle_scores and rng is not None:
            all_jobs = list(range(n_jobs))
            rng.shuffle(all_jobs)
            return tuple(all_jobs)
        return tuple(range(n_jobs))

    ms = snap.candidate.genotype.ms
    windows = snap.candidate.evaluation.windows
    w = snap.field.weights
    ref = snap.ref
    pen = snap.penalties
    pen_vals = pen.values
    has_pen = bool(pen_vals)
    cfg = snap.config
    thr = cfg.soft_peak_threshold
    inv_omt = 1.0 / (1.0 - thr)
    lam_f, _ = snap.context.weight

    mach_region = pc.mach_region
    mach_floor = pc.mach_floor
    inv_max_floor = 1.0 / pc.max_floor
    mach_fl_per_op = [
        (mach_floor[m] * inv_max_floor) / (len(snap.mach_ops[m]) or 1) for m in range(pc.n_mach)
    ]
    op_dur = pc.op_dur
    job_kv = pc.job_kv
    starts = snap.starts
    ends = snap.ends
    waits = snap.waits
    downstream = snap.op_downstream_queued
    gammas_f = snap.field.gamma_jobs
    n_gf = len(gammas_f)
    donor_ms = ref.donor_ms
    donor_diff = ref.donor_diff_set

    # Precompute SoftPeak cell values per (region, window) once in O(|W|) instead of per-job
    win_cells: list[tuple[float, ...]] = []
    for r, avgs in enumerate(windows):
        inv_rp = ref.inv_ref_peaks[r]
        if inv_rp == 0.0 or not avgs:
            win_cells.append(())
            continue
        dw = ref.dem_weights[r]
        alpha_r = snap.field.alpha_windows[r] if r < len(snap.field.alpha_windows) else ()
        n_ar = len(alpha_r)
        win_cells.append(
            tuple(
                dw * (alpha_r[iw] if iw < n_ar else 1.0) * _soft_peak_cell(p, inv_rp, thr, inv_omt)
                for iw, p in enumerate(avgs)
            )
        )

    raw_pk = [0.0] * n_jobs
    raw_wt = [0.0] * n_jobs
    raw_kv = [0.0] * n_jobs
    raw_fl = [0.0] * n_jobs
    raw_dn = [0.0] * n_jobs
    raw_gls = [0.0] * n_jobs

    max_pk = 0.0
    max_wt = 0.0
    max_kv = 0.0
    max_fl = 0.0
    max_dn = 0.0
    max_gls = 0.0

    for u in range(n_jobs):
        op_p = 2 * u
        op_d = op_p + 1
        mp = ms[op_p]
        md = ms[op_d]
        reg = mach_region[mp]

        pk_s = 0.0
        gls_s = 0.0
        cells_r = win_cells[reg]
        n_w = len(cells_r)
        if n_w:
            wp0 = int(starts[op_p] * INV_WINDOW_SECONDS)
            if wp0 >= n_w:
                wp0 = n_w - 1
            elif wp0 < 0:
                wp0 = 0
            wp1 = int((ends[op_p] - 1e-9) * INV_WINDOW_SECONDS)
            if wp1 >= n_w:
                wp1 = n_w - 1
            elif wp1 < wp0:
                wp1 = wp0
            wd0 = int(starts[op_d] * INV_WINDOW_SECONDS)
            if wd0 >= n_w:
                wd0 = n_w - 1
            elif wd0 < 0:
                wd0 = 0
            wd1 = int((ends[op_d] - 1e-9) * INV_WINDOW_SECONDS)
            if wd1 >= n_w:
                wd1 = n_w - 1
            elif wd1 < wd0:
                wd1 = wd0
            if wp0 == wp1 and wd0 == wd1:
                pk_s = cells_r[wp0] + (cells_r[wd0] if wd0 != wp0 else 0.0)
                if has_pen:
                    gls_s += pen_vals.get(("win", reg, wp0), 0)
                    if wd0 != wp0:
                        gls_s += pen_vals.get(("win", reg, wd0), 0)
            else:
                seen_w: set[int] = set()
                for lo_w, hi_w in ((wp0, wp1), (wd0, wd1)):
                    for iw in range(lo_w, hi_w + 1):
                        if iw not in seen_w:
                            seen_w.add(iw)
                            pk_s += cells_r[iw]
                            if has_pen:
                                gls_s += pen_vals.get(("win", reg, iw), 0)

        wt_s = (
            waits[op_p]
            + waits[op_d]
            + downstream[op_p] * op_dur[op_p]
            + downstream[op_d] * op_dur[op_d]
        )
        if has_pen:
            gls_s += pen_vals.get(("mach", mp, 0), 0)
            if md != mp:
                gls_s += pen_vals.get(("mach", md, 0), 0)

        kv_s = job_kv[u] if (mp != md and job_kv[u] > 0.0) else 0.0
        if has_pen and kv_s > 0.0:
            gls_s += pen_vals.get(("kv", u, 0), 0)

        fl_s = 0.5 * (mach_fl_per_op[mp] + mach_fl_per_op[md])
        gamma_u = gammas_f[u] if u < n_gf else 0.5
        dn_s = (
            gamma_u
            if (
                donor_ms is not None
                and u in donor_diff
                and (mp != donor_ms[op_p] or md != donor_ms[op_d])
            )
            else 0.0
        )

        raw_pk[u] = pk_s
        raw_wt[u] = wt_s
        raw_kv[u] = kv_s
        raw_fl[u] = fl_s
        raw_dn[u] = dn_s
        raw_gls[u] = gls_s
        if pk_s > max_pk:
            max_pk = pk_s
        if wt_s > max_wt:
            max_wt = wt_s
        if kv_s > max_kv:
            max_kv = kv_s
        if fl_s > max_fl:
            max_fl = fl_s
        if dn_s > max_dn:
            max_dn = dn_s
        if gls_s > max_gls:
            max_gls = gls_s

    if shuffle_scores and rng is not None:
        jobs_only = list(range(n_jobs))
        rng.shuffle(jobs_only)
        return tuple(jobs_only[:k])

    c_pk = w.w_peak / (max_pk or 1.0)
    c_wt = (lam_f if lam_f >= 0.25 else 0.25) / (max_wt or 1.0)
    c_kv = w.w_kv / (max_kv or 1.0)
    c_fl = w.w_floor / (max_fl or 1.0)
    c_dn = w.w_donor / (max_dn or 1.0)
    c_gls = w.eta_gls / (max_gls or 1.0)

    raw_scores = [
        c_pk * raw_pk[u]
        + c_wt * raw_wt[u]
        + c_kv * raw_kv[u]
        + c_fl * raw_fl[u]
        + c_dn * raw_dn[u]
        + c_gls * raw_gls[u]
        + 0.15 * (gammas_f[u] if u < n_gf else 0.5)
        for u in range(n_jobs)
    ]
    if temperature > 0.0 and rng is not None:
        lo_s = min(raw_scores)
        span_s = max(raw_scores) - lo_s
        inv_span = (1.0 / (span_s * temperature)) if span_s > 1e-12 else 0.0
        g_keys = []
        for u, s_val in enumerate(raw_scores):
            u_rand = rng.random()
            if u_rand < 1e-12:
                u_rand = 1e-12
            elif u_rand > 1.0 - 1e-12:
                u_rand = 1.0 - 1e-12
            gumbel = -math.log(-math.log(u_rand))
            g_keys.append(((s_val - lo_s) * inv_span + gumbel, u))
        g_keys.sort(key=lambda item: (-item[0], item[1]))
        return tuple(u for _, u in g_keys[:k])

    scores = [(s_val, u) for u, s_val in enumerate(raw_scores)]
    scores.sort(key=lambda item: (-item[0], item[1]))
    return tuple(u for _, u in scores[:k])


def _valid_os_shift(pos: int, tgt_pos: int, op: int, pos_p: int, pos_d: int) -> bool:
    """True when shifting ``os[pos]`` to ``tgt_pos`` strictly preserves P-before-D."""
    if pos == tgt_pos:
        return False
    if tgt_pos < pos:
        return not ((op & 1) and tgt_pos <= pos_p)
    return not ((not (op & 1)) and tgt_pos >= pos_d)


def generate_atomic_moves(
    snap: _StepSnapshot,
    focus_jobs: tuple[int, ...],
    rng: Random,
    *,
    materialize: bool = True,
) -> list[AtomicMove]:
    """Generate unbiased legal atomic moves (M1_OS, M2_INTRA, M3_DONOR, M3_REGION).

    Pass ``materialize=False`` during inner-loop screening to skip copying 2*N-element
    ``Genotype`` tuples until the Top-B winners are chosen via ``materialize_move``.
    """
    pc = snap.pc
    cfg = snap.config
    base_g = snap.candidate.genotype
    ms = base_g.ms
    os_tuple = base_g.os
    mach_region = pc.mach_region
    moves: list[AtomicMove] = []
    seen_keys: set[tuple[object, ...]] = set()

    def _emit_os(job_u: int, op: int, tgt_op: int, direction: int, pos: int, tgt_pos: int) -> None:
        if os_tuple[pos] == os_tuple[tgt_pos] and abs(pos - tgt_pos) == 1:
            return
        if abs(pos - tgt_pos) == 1:
            lo_p, hi_p = (pos, tgt_pos) if pos < tgt_pos else (tgt_pos, pos)
            key: tuple[object, ...] = ("os_adj", lo_p, hi_p)
        else:
            key = ("os", pos, tgt_pos)
        if key in seen_keys:
            return
        seen_keys.add(key)
        mv = AtomicMove(
            kind="M1_OS",
            job=job_u,
            genotype=None,
            os_shift=(op, tgt_op, direction, pos, tgt_pos),
        )
        if materialize:
            g = materialize_move(base_g, mv)
            if g == base_g:
                return
            mv = AtomicMove(
                kind="M1_OS",
                job=job_u,
                genotype=g,
                os_shift=mv.os_shift,
            )
        moves.append(mv)

    def _emit_ms(kind: str, job_u: int, changes: tuple[tuple[int, int, int], ...]) -> None:
        if not changes:
            return
        key: tuple[object, ...] = ("ms",) + tuple((o, nm) for o, _, nm in changes)
        if key in seen_keys:
            return
        seen_keys.add(key)
        mv = AtomicMove(kind=kind, job=job_u, genotype=None, ms_changes=changes)
        if materialize:
            mv = AtomicMove(
                kind=kind,
                job=job_u,
                genotype=materialize_move(base_g, mv),
                ms_changes=changes,
            )
        moves.append(mv)

    # 1. M1_OS: Unbiased legal same-machine local OS shifts (+-1 .. +-os_shift_radius)
    radius = cfg.os_shift_radius
    op_pos_in_os = snap.op_pos_in_os
    mach_os_seq = snap.mach_os_seq
    for u in focus_jobs:
        op_p = 2 * u
        op_d = op_p + 1
        pos_p = op_pos_in_os[op_p]
        pos_d = op_pos_in_os[op_d]
        for op in (op_p, op_d):
            seq = mach_os_seq[ms[op]]
            n_seq = len(seq)
            if n_seq < 2:
                continue
            pos = op_pos_in_os[op]
            # Locate op in its same-machine OS subsequence (seq is ordered by pos)
            idx = bisect_right(seq, (pos, op)) - 1
            if idx < 0 or seq[idx][1] != op:
                continue
            lo_i = idx - radius if idx > radius else 0
            hi_i = idx + radius if idx + radius < n_seq else n_seq - 1
            for nb_idx in range(lo_i, hi_i + 1):
                if nb_idx == idx:
                    continue
                tgt_pos, tgt_op = seq[nb_idx]
                if _valid_os_shift(pos, tgt_pos, op, pos_p, pos_d):
                    _emit_os(u, op, tgt_op, -1 if nb_idx < idx else 1, pos, tgt_pos)

    # 2. M2_INTRA: Unbiased enumeration of ALL eligible same-region servers
    for u in focus_jobs:
        op_p = 2 * u
        op_d = op_p + 1
        cur_p = ms[op_p]
        cur_d = ms[op_d]
        reg = mach_region[cur_p]
        for new_m in pc.eligible(op_p, reg):
            if new_m != cur_p:
                _emit_ms("M2_INTRA", u, ((op_p, cur_p, new_m),))
        for new_m in pc.eligible(op_d, reg):
            if new_m != cur_d:
                _emit_ms("M2_INTRA", u, ((op_d, cur_d, new_m),))

    # 3. M3_DONOR: Donor-guided single-job (ms[2u], ms[2u+1]) switch
    donor_ms = snap.ref.donor_ms
    if donor_ms is not None and snap.ref.donor_diff_set:
        donor_targets = [u for u in focus_jobs if u in snap.ref.donor_diff_set]
        if len(donor_targets) < 2:
            gammas = snap.field.gamma_jobs
            n_g = len(gammas)
            extra = [
                u
                for u in sorted(
                    snap.ref.donor_diff_set,
                    key=lambda j: (-(gammas[j] if j < n_g else 0.0), j),
                )
                if u not in donor_targets
            ]
            donor_targets.extend(extra[: 2 - len(donor_targets)])
        for u in donor_targets:
            op_p = 2 * u
            op_d = op_p + 1
            cur_p, cur_d = ms[op_p], ms[op_d]
            dp, dd = donor_ms[op_p], donor_ms[op_d]
            if dp == cur_p and dd == cur_d:
                continue
            if dp != cur_p and dd != cur_d:
                _emit_ms("M3_DONOR", u, ((op_p, cur_p, dp), (op_d, cur_d, dd)))
            elif dp != cur_p:
                _emit_ms("M3_DONOR", u, ((op_p, cur_p, dp),))
            else:
                _emit_ms("M3_DONOR", u, ((op_d, cur_d, dd),))

    # 4. M3_REGION: Unbiased cross-region single-job moves for top focused jobs
    n_regions = pc.n_regions
    if n_regions > 1 and cfg.cross_region_jobs > 0:
        cap_pairs = cfg.cross_region_pairs_per_region
        for u in focus_jobs[: cfg.cross_region_jobs]:
            op_p = 2 * u
            op_d = op_p + 1
            cur_p, cur_d = ms[op_p], ms[op_d]
            cur_reg = mach_region[cur_p]
            for r_tgt in range(n_regions):
                if r_tgt == cur_reg:
                    continue
                common = pc.common_eligible(u, r_tgt)
                if common:
                    if len(common) <= cap_pairs:
                        for m in common:
                            _emit_ms("M3_REGION", u, ((op_p, cur_p, m), (op_d, cur_d, m)))
                    else:
                        for m in rng.sample(common, cap_pairs):
                            _emit_ms("M3_REGION", u, ((op_p, cur_p, m), (op_d, cur_d, m)))
                else:
                    ep = pc.eligible(op_p, r_tgt)
                    ed = pc.eligible(op_d, r_tgt)
                    if not ep or not ed:
                        continue
                    p1, d1 = ep[0], ed[0]
                    _emit_ms("M3_REGION", u, ((op_p, cur_p, p1), (op_d, cur_d, d1)))
                    if cap_pairs >= 2 and (len(ep) > 1 or len(ed) > 1):
                        p2 = ep[rng.randrange(len(ep))]
                        d2 = ed[rng.randrange(len(ed))]
                        if p2 != p1 or d2 != d1:
                            _emit_ms("M3_REGION", u, ((op_p, cur_p, p2), (op_d, cur_d, d2)))

    return moves


def _uncovered_fraction(
    mach_ops: tuple[tuple[float, float, int], ...],
    prefix_max_end: tuple[float, ...],
    a: float,
    b: float,
    exclude_op: int,
    *,
    pc: ProblemCache | None = None,
    machine: int = -1,
    check_op: int = -1,
) -> float:
    """Exact fraction of ``[a, b]`` NOT covered by any co-executable op on ``machine``.

    When ``pc`` and ``check_op >= 0`` are supplied (for target-machine placement),
    resource-conflicting operations are excluded from coverage because SSGS will
    serialize them rather than co-executing them to share the busy floor.
    """
    dur = b - a
    if dur <= 1e-12:
        return 0.0
    n = len(mach_ops)
    if n == 0:
        return 1.0
    check_compat = pc is not None and check_op >= 0 and machine >= 0
    if check_compat and pc is not None:
        comp_new = pc.op_comp[check_op]
        vram_new = pc.op_vram[check_op]
        vram_cap = pc.mach_vram[machine]
        op_comp = pc.op_comp
        op_vram = pc.op_vram
    idx = bisect_right(prefix_max_end, a)
    covered = 0.0
    cur_lo = -1.0
    cur_hi = -1.0
    while idx < n:
        oa, ob, op_id = mach_ops[idx]
        if oa >= b:
            break
        if op_id != exclude_op and ob > a:
            if check_compat and (
                (op_comp[op_id] + comp_new > 1.0 + 1e-9)
                or (op_vram[op_id] + vram_new > vram_cap + 1e-9)
            ):
                idx += 1
                continue
            lo = a if a > oa else oa
            hi = b if b < ob else ob
            if hi > lo:
                if cur_hi < 0.0:
                    cur_lo, cur_hi = lo, hi
                elif lo <= cur_hi:
                    if hi > cur_hi:
                        cur_hi = hi
                else:
                    covered += cur_hi - cur_lo
                    cur_lo, cur_hi = lo, hi
        idx += 1
    if cur_hi > cur_lo:
        covered += cur_hi - cur_lo
    uncov = dur - covered
    return (uncov / dur) if uncov > 0.0 else 0.0


def _cmax_idle_tou_delta(pc: ProblemCache, old_cmax: float, new_cmax: float) -> float:
    """O(R) idle-power TOU delta across all regions when makespan shifts."""
    d_cmax = new_cmax - old_cmax
    if -1e-9 < d_cmax < 1e-9:
        return 0.0
    mid_t = 0.5 * (old_cmax + new_cmax)
    d_h = d_cmax * INV_3600
    total = 0.0
    reg_idle = pc.reg_idle_kw
    for r in range(pc.n_regions):
        ikw = reg_idle[r]
        if ikw > 0.0:
            total += ikw * pc.tariff_at(r, mid_t) * d_h
    return total


def _queue_insert_stats(
    mach_ops: tuple[tuple[float, float, int], ...],
    prefix_max_end: tuple[float, ...],
    est: float,
    dur: float,
    *,
    exclude_op: int,
    pc: ProblemCache,
    machine: int,
    check_op: int,
    waits: tuple[float, ...],
    op_pos: tuple[int, ...],
) -> tuple[float, int]:
    """OS-priority-aware O(log |O_m| + local) estimate of wait from ``est`` and pushed ops."""
    n = len(mach_ops)
    if n == 0:
        return 0.0, 0
    comp_new = pc.op_comp[check_op]
    vram_new = pc.op_vram[check_op]
    vram_cap = pc.mach_vram[machine]
    op_comp = pc.op_comp
    op_vram = pc.op_vram
    my_pos = op_pos[check_op]

    cur_a = est
    cur_b = est + dur
    downstream_pushed = 0
    idx = bisect_right(prefix_max_end, est)
    while idx < n:
        oa, ob, op_id = mach_ops[idx]
        idx += 1
        if op_id == exclude_op or ob <= cur_a:
            continue
        if oa < cur_b:
            if (op_comp[op_id] + comp_new > 1.0 + 1e-9) or (
                op_vram[op_id] + vram_new > vram_cap + 1e-9
            ):
                # In SSGS, only operations with higher OS priority (earlier position)
                # are already scheduled before check_op and can delay check_op.
                if op_pos[op_id] < my_pos:
                    cur_a = ob
                    cur_b = cur_a + dur
                else:
                    downstream_pushed += 1
        else:
            if op_pos[op_id] > my_pos and waits[op_id] > 1e-6 and oa <= cur_b + dur:
                downstream_pushed += 1
            elif oa > cur_b + dur:
                break
    return cur_a - est, downstream_pushed


def _add_window_delta(
    win_deltas: dict[tuple[int, int], float], reg: int, a: float, b: float, kw_signed: float
) -> None:
    """Accumulate signed window average-power deltas for ``[a, b]`` with 1-window fast path."""
    if b <= a or kw_signed == 0.0:
        return
    w0 = int(a * INV_WINDOW_SECONDS)
    if w0 < 0:
        w0 = 0
    w1 = int((b - 1e-9) * INV_WINDOW_SECONDS)
    if w1 <= w0:
        key = (reg, w0)
        win_deltas[key] = win_deltas.get(key, 0.0) + kw_signed * ((b - a) * INV_WINDOW_SECONDS)
        return
    for w_idx in range(w0, w1 + 1):
        lo = w_idx * WINDOW_SECONDS
        if a > lo:
            lo = a
        hi = (w_idx + 1) * WINDOW_SECONDS
        if b < hi:
            hi = b
        if hi > lo:
            key = (reg, w_idx)
            win_deltas[key] = win_deltas.get(key, 0.0) + kw_signed * (
                (hi - lo) * INV_WINDOW_SECONDS
            )


def _estimate_win_and_peak_deltas(
    snap: _StepSnapshot,
    win_deltas: dict[tuple[int, int], float],
) -> tuple[float, float, float]:
    """Compute ``(d_soft_peak, d_demand_cny, d_gls_win)`` for sparse ``(region, win)`` edits."""
    if not win_deltas:
        return 0.0, 0.0, 0.0
    pc = snap.pc
    windows = snap.candidate.evaluation.windows
    ref = snap.ref
    cfg = snap.config
    thr = cfg.soft_peak_threshold
    inv_omt = 1.0 / (1.0 - thr)
    gls_thr_ratio = cfg.gls_peak_threshold
    pen_vals = snap.penalties.values
    has_pen = bool(pen_vals)

    d_soft_peak = 0.0
    d_gls_win = 0.0
    touched_regions: dict[int, dict[int, float]] = {}

    for (r, w_idx), dp in win_deltas.items():
        if -1e-12 < dp < 1e-12:
            continue
        avgs = windows[r] if r < len(windows) else ()
        old_p = avgs[w_idx] if w_idx < len(avgs) else 0.0
        new_p = old_p + dp
        if new_p < 0.0:
            new_p = 0.0
        reg_map = touched_regions.get(r)
        if reg_map is None:
            touched_regions[r] = {w_idx: new_p}
        else:
            reg_map[w_idx] = new_p

        inv_rp = ref.inv_ref_peaks[r]
        if inv_rp > 0.0:
            dw = ref.dem_weights[r]
            alpha_r = snap.field.alpha_windows[r] if r < len(snap.field.alpha_windows) else ()
            n_ar = len(alpha_r)
            a_rw = alpha_r[w_idx] if w_idx < n_ar else (alpha_r[-1] if n_ar else 1.0)
            old_cell = _soft_peak_cell(old_p, inv_rp, thr, inv_omt)
            new_cell = _soft_peak_cell(new_p, inv_rp, thr, inv_omt)
            if new_cell != old_cell:
                d_soft_peak += dw * a_rw * (new_cell - old_cell)

            if has_pen:
                gls_p = pen_vals.get(("win", r, w_idx), 0)
                if gls_p > 0:
                    abs_thr = gls_thr_ratio * ref.ref_peaks[r]
                    was_active = old_p >= abs_thr
                    now_active = new_p >= abs_thr
                    if was_active != now_active:
                        d_gls_win += float(gls_p) if now_active else -float(gls_p)
                    elif was_active:
                        d_gls_win += float(gls_p) * (dp * inv_rp)

    d_demand_cny = 0.0
    reg_dem_rate = pc.reg_dem_rate
    for r, overrides in touched_regions.items():
        avgs = windows[r] if r < len(windows) else ()
        old_peak = snap.win_peaks[r] if r < len(snap.win_peaks) else 0.0
        new_peak = 0.0
        for w_idx, val in enumerate(avgs):
            cand_p = overrides.get(w_idx, val)
            if cand_p > new_peak:
                new_peak = cand_p
        n_avgs = len(avgs)
        for w_idx, val in overrides.items():
            if w_idx >= n_avgs and val > new_peak:
                new_peak = val
        if new_peak != old_peak:
            d_demand_cny += reg_dem_rate[r] * (new_peak - old_peak)

    return d_soft_peak, d_demand_cny, d_gls_win


def _compute_move_delta_parts(
    snap: _StepSnapshot, move: AtomicMove
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Compute core first-order physical deltas shared by screening and Traj-BOPO features.

    Returns ``(d_tch, d_flow, d_tou, d_demand, d_soft_peak, d_kv, d_floor_cny,
    d_donor, d_gls, queue_ext, own_wait_delta, bill_delta)``.
    """
    pc = snap.pc
    w = snap.field.weights
    ref = snap.ref
    ev = snap.candidate.evaluation
    pen_vals = snap.penalties.values
    has_pen = bool(pen_vals)

    if move.os_shift is not None:
        op, tgt_op, direction, _, _ = move.os_shift
        m = snap.candidate.genotype.ms[op]
        reg = pc.mach_region[m]
        dur_op = pc.op_dur[op]
        dur_tgt = pc.op_dur[tgt_op]
        conflict = (pc.op_comp[op] + pc.op_comp[tgt_op] > 1.0 + 1e-9) or (
            pc.op_vram[op] + pc.op_vram[tgt_op] > pc.mach_vram[m] + 1e-9
        )
        a_op = snap.starts[op]
        a_tgt = snap.starts[tgt_op]
        b_tgt = snap.ends[tgt_op]
        est_op = a_op - snap.waits[op]

        if direction < 0:
            new_a_op = est_op if est_op >= a_tgt else a_tgt
            reclaim = a_op - new_a_op
            if reclaim < 0.0:
                reclaim = 0.0
            new_a_tgt = (new_a_op + dur_op) if conflict else a_tgt
            push_tgt = new_a_tgt - a_tgt
            if push_tgt < 0.0:
                push_tgt = 0.0
            op_mult = 1.0 if (op & 1) else 1.5
            tgt_mult = 1.0 if (tgt_op & 1) else 1.5
            d_flow = tgt_mult * push_tgt - op_mult * reclaim
            own_wait_delta = -reclaim
            queue_ext = push_tgt
        else:
            est_tgt = a_tgt - snap.waits[tgt_op]
            if conflict and a_tgt >= a_op - 1e-6:
                new_a_tgt = est_tgt if est_tgt >= a_op else a_op
                tgt_reclaim = a_tgt - new_a_tgt
                if tgt_reclaim < 0.0:
                    tgt_reclaim = 0.0
                cand_op = new_a_tgt + dur_tgt
                new_a_op = a_op if a_op >= cand_op else cand_op
                push_op = new_a_op - a_op
                if push_op < 0.0:
                    push_op = 0.0
                op_mult = 1.0 if (op & 1) else 1.5
                tgt_mult = 1.0 if (tgt_op & 1) else 1.5
                d_flow = op_mult * push_op - tgt_mult * tgt_reclaim
                own_wait_delta = push_op
                queue_ext = -tgt_reclaim
            else:
                bound = b_tgt if conflict else a_tgt
                new_a_op = a_op if a_op >= bound else bound
                push_op = new_a_op - a_op
                if push_op < 0.0:
                    push_op = 0.0
                new_a_tgt = a_tgt
                op_mult = 1.0 if (op & 1) else 1.5
                d_flow = op_mult * push_op
                own_wait_delta = push_op
                queue_ext = 0.0

        win_deltas: dict[tuple[int, int], float] = {}
        d_tou = 0.0
        for o_id, old_a, new_a, dur in (
            (op, a_op, new_a_op, dur_op),
            (tgt_op, a_tgt, new_a_tgt, dur_tgt),
        ):
            if -1e-9 < new_a - old_a < 1e-9:
                continue
            op_kw = pc.load_kw(o_id, m)
            if op_kw <= 0.0:
                op_kw = pc.mach_floor[m] * 0.5
            _add_window_delta(win_deltas, reg, old_a, old_a + dur, -op_kw)
            _add_window_delta(win_deltas, reg, new_a, new_a + dur, op_kw)
            old_price = pc.tariff_at(reg, old_a + 0.5 * dur)
            new_price = pc.tariff_at(reg, new_a + 0.5 * dur)
            if new_price != old_price:
                d_tou += op_kw * (new_price - old_price) * (dur * INV_3600)

        d_soft_peak, d_demand, d_gls_win = _estimate_win_and_peak_deltas(snap, win_deltas)
        max_new_b = new_a_op + dur_op
        cand_b2 = new_a_tgt + dur_tgt
        if cand_b2 > max_new_b:
            max_new_b = cand_b2
        if max_new_b > snap.cmax:
            new_cmax = max_new_b
        elif snap.cmax_op in (op, tgt_op):
            new_cmax = max_new_b if max_new_b > snap.cmax_second else snap.cmax_second
        else:
            new_cmax = snap.cmax
        d_tou += _cmax_idle_tou_delta(pc, snap.cmax, new_cmax)

        d_gls_mach = 0.0
        if has_pen and d_flow < 0.0:
            gls_m = pen_vals.get(("mach", m, 0), 0)
            if gls_m > 0:
                ratio = (-d_flow) / (dur_op if dur_op > 1.0 else 1.0)
                d_gls_mach = -float(gls_m) * (1.0 if ratio > 1.0 else ratio)

        bill_delta = d_tou + d_demand
        new_tch = _aug_tch(
            ev.flow + d_flow,
            ev.bill + bill_delta,
            snap.context.weight,
            ref,
            snap.config.aug_tch_rho,
        )
        return (
            new_tch - snap.base_tch,
            d_flow,
            d_tou,
            d_demand,
            d_soft_peak,
            0.0,
            0.0,
            0.0,
            d_gls_win + d_gls_mach,
            queue_ext,
            own_wait_delta,
            bill_delta,
        )

    # MS move (M2_INTRA, M3_DONOR, M3_REGION) — zero Genotype copy needed!
    u = move.job
    op_p = 2 * u
    op_d = op_p + 1
    old_ms = snap.candidate.genotype.ms
    old_p = old_ms[op_p]
    old_d = old_ms[op_d]
    new_p = old_p
    new_d = old_d
    for ch_op, _, ch_nm in move.ms_changes:
        if ch_op == op_p:
            new_p = ch_nm
        elif ch_op == op_d:
            new_d = ch_nm

    d_kv = 0.0
    d_gls_kv = 0.0
    kv = pc.job_kv[u]
    if kv > 0.0:
        was_split = old_p != old_d
        now_split = new_p != new_d
        if was_split != now_split:
            d_kv = kv if now_split else -kv
            if has_pen:
                gls_k = pen_vals.get(("kv", u, 0), 0)
                if gls_k > 0:
                    d_gls_kv = float(gls_k) if now_split else -float(gls_k)

    d_flow = d_kv
    d_tou = 0.0
    d_floor_cny = 0.0
    d_gls_mach = 0.0
    queue_ext_sum = 0.0
    own_wait_sum = 0.0
    win_deltas = {}
    starts = snap.starts
    ends = snap.ends
    waits = snap.waits
    mach_ops = snap.mach_ops
    mach_pends = snap.mach_prefix_max_end
    mach_region = pc.mach_region
    mach_floor = pc.mach_floor
    mean_tariffs = pc.mean_tariffs
    downstream = snap.op_downstream_queued
    op_pos = snap.op_pos_in_os
    pred_end_p = ends[op_p]
    max_moved_end = 0.0
    moved_cmax_op = False

    for op, old_m, new_m in move.ms_changes:
        a = starts[op]
        b = ends[op]
        dur = b - a
        old_wt = waits[op]
        est_op = a - old_wt
        if op == op_d:
            # Propagate updated Prefill end + KV transfer delay when both move together
            kv_new = kv if (new_p != new_d) else 0.0
            est_from_p = pred_end_p + kv_new
            est_new = est_from_p if est_from_p > (est_op + d_kv) else (est_op + d_kv)
            if pred_end_p > est_new:
                est_new = pred_end_p
        else:
            est_new = est_op

        old_reg = mach_region[old_m]
        new_reg = mach_region[new_m]
        est_new_wait, pushed_new = _queue_insert_stats(
            mach_ops[new_m],
            mach_pends[new_m],
            est_new,
            dur,
            exclude_op=op,
            pc=pc,
            machine=new_m,
            check_op=op,
            waits=waits,
            op_pos=op_pos,
        )
        new_a = est_new + est_new_wait
        new_b = new_a + dur
        if op == op_p:
            pred_end_p = new_b
        if new_b > max_moved_end:
            max_moved_end = new_b
        if op == snap.cmax_op:
            moved_cmax_op = True

        wait_delta = (new_a - a) if op == op_d else (est_new_wait - old_wt)
        p_cap = pushed_new if pushed_new < 4 else 4
        d_cap = downstream[op] if downstream[op] < 4 else 4
        q_ext = (p_cap - d_cap) * dur * 0.35
        own_wait_sum += wait_delta
        queue_ext_sum += q_ext
        d_flow += (1.0 if (op & 1) else 1.5) * wait_delta + q_ext

        old_uncov = _uncovered_fraction(mach_ops[old_m], mach_pends[old_m], a, b, op)
        new_uncov = _uncovered_fraction(
            mach_ops[new_m],
            mach_pends[new_m],
            new_a,
            new_b,
            op,
            pc=pc,
            machine=new_m,
            check_op=op,
        )
        if pushed_new > 0 and mach_pends[new_m]:
            pushed_tail = mach_pends[new_m][-1] + dur * new_uncov
            if pushed_tail > max_moved_end:
                max_moved_end = pushed_tail
        old_floor_m = mach_floor[old_m] * old_uncov
        new_floor_m = mach_floor[new_m] * new_uncov
        old_kw = pc.load_kw(op, old_m) + old_floor_m
        new_kw = pc.load_kw(op, new_m) + new_floor_m

        _add_window_delta(win_deltas, old_reg, a, b, -old_kw)
        _add_window_delta(win_deltas, new_reg, new_a, new_b, new_kw)

        dur_h = dur * INV_3600
        old_price = pc.tariff_at(old_reg, a + 0.5 * dur)
        new_price = pc.tariff_at(new_reg, new_a + 0.5 * dur)
        d_tou += (new_kw * new_price - old_kw * old_price) * dur_h

        if new_floor_m != 0.0 or old_floor_m != 0.0:
            d_floor_cny += (
                new_floor_m * mean_tariffs[new_reg] - old_floor_m * mean_tariffs[old_reg]
            ) * dur_h

        if has_pen and old_wt > 1e-9 and est_new_wait < old_wt:
            gls_om = pen_vals.get(("mach", old_m, 0), 0)
            if gls_om > 0:
                d_gls_mach -= float(gls_om) * (
                    (old_wt - est_new_wait) / (dur if dur > 1.0 else 1.0)
                )

    if max_moved_end > snap.cmax:
        new_cmax = max_moved_end
    elif moved_cmax_op:
        new_cmax = max_moved_end if max_moved_end > snap.cmax_second else snap.cmax_second
    else:
        new_cmax = snap.cmax
    d_tou += _cmax_idle_tou_delta(pc, snap.cmax, new_cmax)

    d_soft_peak, d_demand, d_gls_win = _estimate_win_and_peak_deltas(snap, win_deltas)

    d_donor = 0.0
    donor_ms = ref.donor_ms
    if donor_ms is not None and u in ref.donor_diff_set and w.w_donor > 0.0:
        was_diff = old_p != donor_ms[op_p] or old_d != donor_ms[op_d]
        now_diff = new_p != donor_ms[op_p] or new_d != donor_ms[op_d]
        if was_diff != now_diff:
            gu = snap.field.gamma_jobs[u] if u < len(snap.field.gamma_jobs) else 1.0
            d_donor = (gu * ref.inv_donor_denom) if now_diff else -(gu * ref.inv_donor_denom)

    bill_delta = d_tou + d_demand
    new_tch = _aug_tch(
        ev.flow + d_flow,
        ev.bill + bill_delta,
        snap.context.weight,
        ref,
        snap.config.aug_tch_rho,
    )
    return (
        new_tch - snap.base_tch,
        d_flow,
        d_tou,
        d_demand,
        d_soft_peak,
        d_kv,
        d_floor_cny,
        d_donor,
        d_gls_win + d_gls_mach + d_gls_kv,
        queue_ext_sum,
        own_wait_sum,
        bill_delta,
    )


def extract_move_delta_features(snap: _StepSnapshot, move: AtomicMove) -> tuple[float, ...]:
    """Return the 16-dim dimensionless physical delta vector ``phi(x_t, move)``."""
    (
        d_tch,
        d_flow,
        d_tou,
        d_demand,
        d_soft_peak,
        d_kv,
        d_floor_cny,
        d_donor,
        d_gls,
        queue_ext,
        own_wait,
        bill_delta,
    ) = _compute_move_delta_parts(snap, move)
    ref = snap.ref
    lf, lb = snap.context.weight
    kind = move.kind
    return (
        d_tch,
        lf * d_flow * ref.inv_span_f,
        lb * bill_delta * ref.inv_span_b,
        d_soft_peak,
        d_tou * ref.inv_bill_scale,
        d_demand * ref.inv_bill_scale,
        d_kv * ref.inv_span_f,
        d_floor_cny * ref.inv_bill_scale,
        d_donor,
        d_gls,
        queue_ext * ref.inv_span_f,
        own_wait * ref.inv_span_f,
        1.0 if kind == "M1_OS" else 0.0,
        1.0 if kind == "M2_INTRA" else 0.0,
        1.0 if kind == "M3_DONOR" else 0.0,
        1.0 if kind == "M3_REGION" else 0.0,
    )


def estimate_move_delta(snap: _StepSnapshot, move: AtomicMove) -> float:
    """Fast O(1) first-order estimate of ``H_theta(move) - H_theta(current)``."""
    (
        d_tch,
        d_flow,
        d_tou,
        d_demand,
        d_soft_peak,
        d_kv,
        d_floor_cny,
        d_donor,
        d_gls,
        queue_ext,
        own_wait,
        bill_delta,
    ) = _compute_move_delta_parts(snap, move)
    w = snap.field.weights
    ref = snap.ref
    d_tou_n = d_tou * ref.inv_bill_scale
    d_kv_n = d_kv * ref.inv_span_f
    d_fl_n = d_floor_cny * ref.inv_bill_scale
    base = (
        d_tch
        + w.w_peak * d_soft_peak
        + w.w_tou * d_tou_n
        + w.w_kv * d_kv_n
        + w.w_floor * d_fl_n
        + w.w_donor * d_donor
        + w.eta_gls * d_gls
    )
    sw = snap.field.screen_weights
    if not sw:
        return base
    lf, lb = snap.context.weight
    inv_sf = ref.inv_span_f
    inv_bs = ref.inv_bill_scale
    resid = 0.0

    u = sw[0]
    if u != 0.0 and d_tch != 0.0:
        resid += u * (d_tch / (1.0 + (d_tch if d_tch >= 0.0 else -d_tch)))
    u = sw[1]
    if u != 0.0 and d_flow != 0.0 and lf != 0.0:
        f = lf * d_flow * inv_sf
        resid += u * (f / (1.0 + (f if f >= 0.0 else -f)))
    u = sw[2]
    if u != 0.0 and bill_delta != 0.0 and lb != 0.0:
        f = lb * bill_delta * ref.inv_span_b
        resid += u * (f / (1.0 + (f if f >= 0.0 else -f)))
    u = sw[3]
    if u != 0.0 and d_soft_peak != 0.0:
        resid += u * (d_soft_peak / (1.0 + (d_soft_peak if d_soft_peak >= 0.0 else -d_soft_peak)))
    u = sw[4]
    if u != 0.0 and d_tou_n != 0.0:
        resid += u * (d_tou_n / (1.0 + (d_tou_n if d_tou_n >= 0.0 else -d_tou_n)))
    u = sw[5]
    if u != 0.0 and d_demand != 0.0:
        f = d_demand * inv_bs
        resid += u * (f / (1.0 + (f if f >= 0.0 else -f)))
    u = sw[6]
    if u != 0.0 and d_kv_n != 0.0:
        resid += u * (d_kv_n / (1.0 + (d_kv_n if d_kv_n >= 0.0 else -d_kv_n)))
    u = sw[7]
    if u != 0.0 and d_fl_n != 0.0:
        resid += u * (d_fl_n / (1.0 + (d_fl_n if d_fl_n >= 0.0 else -d_fl_n)))
    u = sw[8]
    if u != 0.0 and d_donor != 0.0:
        resid += u * (d_donor / (1.0 + (d_donor if d_donor >= 0.0 else -d_donor)))
    u = sw[9]
    if u != 0.0 and d_gls != 0.0:
        resid += u * (d_gls / (1.0 + (d_gls if d_gls >= 0.0 else -d_gls)))
    u = sw[10]
    if u != 0.0 and queue_ext != 0.0:
        f = queue_ext * inv_sf
        resid += u * (f / (1.0 + (f if f >= 0.0 else -f)))
    u = sw[11]
    if u != 0.0 and own_wait != 0.0:
        f = own_wait * inv_sf
        resid += u * (f / (1.0 + (f if f >= 0.0 else -f)))

    kind = move.kind
    if kind == "M1_OS":
        resid += 0.5 * sw[12]
    elif kind == "M2_INTRA":
        resid += 0.5 * sw[13]
    elif kind == "M3_DONOR":
        resid += 0.5 * sw[14]
    elif kind == "M3_REGION":
        resid += 0.5 * sw[15]
    return base + resid


def update_gls_penalties(snap: _StepSnapshot) -> tuple[str, int, int] | None:
    """Apply classical GLS utility update ``argmax u_k / (1 + p_k)`` on stall."""
    if snap.field.weights.eta_gls <= 0.0:
        return None
    active = _active_gls_features(snap.pc, snap.candidate, snap.ref, snap.config, snap.mach_wait)
    if not active:
        return None
    best_feat: tuple[str, int, int] | None = None
    best_ratio = -1.0
    pen_get = snap.penalties.values.get
    for feat, utility in active.items():
        ratio = utility / (1.0 + pen_get(feat, 0))
        if ratio > best_ratio:
            best_ratio = ratio
            best_feat = feat
    if best_feat is not None:
        snap.penalties.bump(best_feat)
    return best_feat


def _rank_screened_moves(
    entries: list[tuple[float, int, AtomicMove]],
    *,
    temperature: float,
    rng: Random,
) -> list[tuple[float, int, AtomicMove]]:
    """Order screened moves deterministically or by scale-invariant Gumbel-Softmax."""
    if not entries:
        return entries
    if temperature <= 0.0 or len(entries) == 1:
        entries.sort(key=lambda item: (item[0], item[1]))
        return entries
    lo = min(item[0] for item in entries)
    hi = max(item[0] for item in entries)
    span = hi - lo
    inv_span = (1.0 / span) if span > 1e-12 else 0.0
    perturbed: list[tuple[float, int, float, AtomicMove]] = []
    for est, idx, mv in entries:
        u_rand = rng.random()
        if u_rand < 1e-12:
            u_rand = 1e-12
        elif u_rand > 1.0 - 1e-12:
            u_rand = 1.0 - 1e-12
        gumbel = -math.log(-math.log(u_rand))
        # Minimizing (norm_score - T * G) samples proportionally to exp(-norm_score / T).
        key = (est - lo) * inv_span - temperature * gumbel
        perturbed.append((key, idx, est, mv))
    perturbed.sort(key=lambda item: (item[0], item[1]))
    return [(est, idx, mv) for _, idx, est, mv in perturbed]


def run_npgls_trajectory(
    problem: ProblemInstance,
    current: Candidate,
    frame: FrozenFrame,
    context: LSContext,
    model: NPGLSModel,
    gateway: EvaluationGateway,
    rng: Random,
    config: NPGLSConfig | None = None,
    *,
    deadline: Callable[[], bool] | None = None,
    progress: float = 0.5,
    lp_window_duals: tuple[tuple[float, ...], ...] | None = None,
    visited: OrderedDict[Genotype, None] | None = None,
    visited_limit: int = 32768,
    online_adapter: OnlineNPGLSAdapter | None = None,
) -> NPGLSTrajectoryResult:
    """Execute one pure-atomic N-PGLS trajectory with exact ground-truth verification."""
    cfg = config or NPGLSConfig()
    timer = time.perf_counter
    t0 = timer()
    field = model.score_root(problem, context, progress=progress, lp_window_duals=lp_window_duals)
    if online_adapter is not None and model.mode not in ("shuf_ai", "tch_random"):
        field = online_adapter.adapt_field(field, context.weight[0])
    model_s = timer() - t0

    ref = _build_trajectory_ref(problem, current, frame, context, field)
    penalties = GLSPenalties()
    seen_genotypes: set[Genotype] = {current.genotype}
    archive = gateway.archive
    # Retain strong references to pre-trajectory members so CPython cannot recycle
    # the memory address of an evicted member onto a new entrant before entrants are built.
    before_members = list(archive.members)
    before_ids = {id(m) for m in before_members}
    front_hv = IncrementalFrontHV.from_points(
        frame, (m.evaluation.objectives for m in archive.members)
    )
    hv_before = front_hv.area
    root_bill = current.evaluation.bill
    root_flow = current.evaluation.flow

    gen_s = 0.0
    screen_s = 0.0
    exact_s = 0.0
    exact_evals = 0
    accepted_moves = 0
    accepted_by_kind: dict[str, int] = {}
    stalls = 0
    plateau_steps = 0
    consec_plateau = 0
    had_plateau_step = False
    skipped_cached = 0
    novelty_exhausted = False
    step_logs: list[NPGLSStepTelemetry] = []
    stopped_reason = "completed"
    shuf_ai = model.mode == "shuf_ai"
    tch_random = model.mode == "tch_random"
    skip_cached = cfg.skip_cached_genotypes and not shuf_ai

    def _is_already_seen(g: Genotype) -> bool:
        if g in seen_genotypes:
            return True
        if skip_cached:
            if gateway.has_cached(g):
                return True
            if visited is not None and g in visited:
                return True
        return False

    def _remember_visited(g: Genotype) -> None:
        seen_genotypes.add(g)
        if visited is not None:
            visited[g] = None
            visited.move_to_end(g)
            if len(visited) > visited_limit:
                visited.popitem(last=False)

    # Cache snapshot across stall steps where `current` did not change (only GLS penalties rose).
    cached_snap: _StepSnapshot | None = None

    for step in range(cfg.steps):
        if deadline is not None and deadline():
            stopped_reason = "deadline"
            break

        tg0 = timer()
        if cached_snap is None or cached_snap.candidate is not current:
            snap = _build_step_snapshot(problem, current, context, field, penalties, ref, cfg)
            cached_snap = snap
        else:
            snap = cached_snap
        focus = select_focus_jobs(
            snap,
            cfg.focus_jobs,
            rng=rng,
            shuffle_scores=shuf_ai or tch_random,
            temperature=0.0 if (shuf_ai or tch_random) else cfg.focus_temperature,
        )
        candidates = generate_atomic_moves(snap, focus, rng, materialize=False)
        gen_s += timer() - tg0

        cur_pot = exact_augmented_potential(
            problem,
            current,
            frame,
            context,
            field,
            penalties,
            cfg,
            ref=ref,
            busy_secs=snap.mach_busy_sec,
            mach_wait=snap.mach_wait,
        )

        if not candidates:
            bumped = update_gls_penalties(snap)
            stalls += 1
            pot_after = cur_pot + (field.weights.eta_gls if bumped is not None else 0.0)
            step_logs.append(
                NPGLSStepTelemetry(
                    step=step,
                    moves_generated=0,
                    moves_evaluated=0,
                    best_est_delta=0.0,
                    accepted=False,
                    accepted_kind=None,
                    potential_before=cur_pot,
                    potential_after=pot_after,
                    bill_delta=0.0,
                    flow_delta=0.0,
                    gls_bumped=bumped is not None,
                    entrants=0,
                )
            )
            if stalls >= cfg.max_stalls or bumped is None:
                stopped_reason = "exhausted"
                break
            continue

        ts0 = timer()
        if tch_random:
            scored = [(0.0, idx, mv) for idx, mv in enumerate(candidates)]
        else:
            scored = [(estimate_move_delta(snap, mv), idx, mv) for idx, mv in enumerate(candidates)]
        base_g = current.genotype
        chosen: list[tuple[float, AtomicMove, Genotype]] = []
        chosen_genotypes: set[Genotype] = set()

        def _pick_from(pool_entries: list[tuple[float, int, AtomicMove]], limit: int) -> None:
            nonlocal skipped_cached
            picked = 0
            for est_val, _, mv in pool_entries:
                if picked >= limit or len(chosen) >= cfg.eval_budget:
                    break
                g = materialize_move(base_g, mv)
                if g in chosen_genotypes:
                    continue
                if _is_already_seen(g):
                    skipped_cached += 1
                    continue
                chosen_genotypes.add(g)
                chosen.append((est_val, mv, g))
                picked += 1

        if shuf_ai or (tch_random and not cfg.stratified_eval):
            rng.shuffle(scored)
            _pick_from(scored, cfg.eval_budget)
        elif cfg.stratified_eval:
            os_entries = [item for item in scored if item[2].kind == "M1_OS"]
            ms_entries = [item for item in scored if item[2].kind != "M1_OS"]
            if tch_random:
                rng.shuffle(os_entries)
                rng.shuffle(ms_entries)
                os_ranked = os_entries
                ms_ranked = ms_entries
            else:
                os_ranked = _rank_screened_moves(
                    os_entries, temperature=cfg.move_temperature, rng=rng
                )
                ms_ranked = _rank_screened_moves(
                    ms_entries, temperature=cfg.move_temperature, rng=rng
                )
            if online_adapter is not None and not tch_random:
                n_os, n_ms = online_adapter.allocate_slots(context.weight[0], cfg.eval_budget, rng)
            else:
                n_os = cfg.eval_budget // 2
                n_ms = cfg.eval_budget - n_os
                if cfg.eval_budget >= 2 and n_os == 0:
                    n_os = 1
                    n_ms = cfg.eval_budget - 1
            if n_os > 0:
                _pick_from(os_ranked, n_os)
            if n_ms > 0:
                _pick_from(ms_ranked, n_ms)
            # Backfill any unused slots if one class was exhausted of unseen moves.
            if len(chosen) < cfg.eval_budget:
                _pick_from(os_ranked, cfg.eval_budget - len(chosen))
            if len(chosen) < cfg.eval_budget:
                _pick_from(ms_ranked, cfg.eval_budget - len(chosen))
        else:
            ranked_all = _rank_screened_moves(scored, temperature=cfg.move_temperature, rng=rng)
            _pick_from(ranked_all, cfg.eval_budget)
        screen_s += timer() - ts0

        if not chosen:
            novelty_exhausted = True
            bumped = update_gls_penalties(snap)
            stalls += 1
            pot_after = cur_pot + (field.weights.eta_gls if bumped is not None else 0.0)
            step_logs.append(
                NPGLSStepTelemetry(
                    step=step,
                    moves_generated=len(candidates),
                    moves_evaluated=0,
                    best_est_delta=0.0,
                    accepted=False,
                    accepted_kind=None,
                    potential_before=cur_pot,
                    potential_after=pot_after,
                    bill_delta=0.0,
                    flow_delta=0.0,
                    gls_bumped=bumped is not None,
                    entrants=0,
                )
            )
            if stalls >= cfg.max_stalls or bumped is None:
                stopped_reason = "exhausted"
                break
            continue

        best_est = chosen[0][0]
        step_before_members = list(archive.members)
        step_before_ids = {id(m) for m in step_before_members}
        best_child: Candidate | None = None
        best_kind: str | None = None
        best_pot = cur_pot
        evals_this_step = 0
        cur_bill = current.evaluation.bill
        cur_flow = current.evaluation.flow
        cur_tch = snap.base_tch

        for _, mv, g in chosen:
            if deadline is not None and deadline():
                stopped_reason = "deadline"
                break
            _remember_visited(g)
            ins_before = archive.insertions
            te0 = timer()
            try:
                child = gateway.evaluate(g, origin=f"LSV2:NPGLS_{mv.kind}")
            except (EvaluationCapReached, CommitDeadlineReached):
                exact_s += timer() - te0
                stopped_reason = "budget"
                break
            exact_s += timer() - te0
            exact_evals += 1
            evals_this_step += 1
            if not child.evaluation.feasible:
                if online_adapter is not None and not (shuf_ai or tch_random):
                    online_adapter.observe(
                        snap, mv, reward=0.0, entered_archive=False, hv_delta=0.0
                    )
                continue

            entered_archive = archive.insertions > ins_before
            d_hv_eval = front_hv.insert(child.evaluation.objectives) if entered_archive else 0.0
            c_bill = child.evaluation.bill
            c_flow = child.evaluation.flow
            c_tch = _aug_tch(c_flow, c_bill, context.weight, ref, cfg.aug_tch_rho)
            strict_obj_imp = (c_bill < cur_bill - 1e-9) or (c_flow < cur_flow - 1e-9)

            if online_adapter is not None and not (shuf_ai or tch_random):
                rew = (
                    1.0
                    if entered_archive
                    else (0.45 if (c_tch < cur_tch - 1e-9 and strict_obj_imp) else 0.0)
                )
                online_adapter.observe(
                    snap, mv, reward=rew, entered_archive=entered_archive, hv_delta=d_hv_eval
                )

            child_pot = exact_augmented_potential(
                problem, child, frame, context, field, penalties, cfg, ref=ref
            )
            if child_pot < best_pot - 1e-12:
                is_plateau = not strict_obj_imp
                if is_plateau and cfg.max_consec_plateau_steps is not None:
                    if (
                        consec_plateau >= cfg.max_consec_plateau_steps
                        or (c_tch - cur_tch) > cfg.max_plateau_tch_regression
                    ):
                        continue
                best_pot = child_pot
                best_child = child
                best_kind = mv.kind

        step_entrants = sum(1 for m in archive.members if id(m) not in step_before_ids)

        if best_child is not None and best_kind is not None:
            bill_delta = best_child.evaluation.bill - cur_bill
            flow_delta = best_child.evaluation.flow - cur_flow
            if bill_delta >= -1e-9 and flow_delta >= -1e-9:
                plateau_steps += 1
                consec_plateau += 1
                had_plateau_step = True
            else:
                consec_plateau = 0
            current = best_child
            cached_snap = None
            accepted_moves += 1
            accepted_by_kind[best_kind] = accepted_by_kind.get(best_kind, 0) + 1
            stalls = 0
            step_logs.append(
                NPGLSStepTelemetry(
                    step=step,
                    moves_generated=len(candidates),
                    moves_evaluated=evals_this_step,
                    best_est_delta=best_est,
                    accepted=True,
                    accepted_kind=best_kind,
                    potential_before=cur_pot,
                    potential_after=best_pot,
                    bill_delta=bill_delta,
                    flow_delta=flow_delta,
                    gls_bumped=False,
                    entrants=step_entrants,
                )
            )
        else:
            bumped = update_gls_penalties(snap)
            stalls += 1
            pot_after = cur_pot + (field.weights.eta_gls if bumped is not None else 0.0)
            step_logs.append(
                NPGLSStepTelemetry(
                    step=step,
                    moves_generated=len(candidates),
                    moves_evaluated=evals_this_step,
                    best_est_delta=best_est,
                    accepted=False,
                    accepted_kind=None,
                    potential_before=cur_pot,
                    potential_after=pot_after,
                    bill_delta=0.0,
                    flow_delta=0.0,
                    gls_bumped=bumped is not None,
                    entrants=step_entrants,
                )
            )
            if stopped_reason in ("deadline", "budget"):
                break
            if stalls >= cfg.max_stalls:
                stopped_reason = "max_stalls"
                break

        if stopped_reason in ("deadline", "budget"):
            break

    entrants = tuple(m for m in archive.members if id(m) not in before_ids)
    del before_members
    hv_after = front_hv.area
    hv_gain = max(0.0, hv_after - hv_before)
    bill_gain = root_bill - current.evaluation.bill
    flow_gain = root_flow - current.evaluation.flow
    plateau_escapes = (
        1 if (had_plateau_step and (bill_gain > 1e-9 or flow_gain > 1e-9 or hv_gain > 1e-12)) else 0
    )
    return NPGLSTrajectoryResult(
        final_candidate=current,
        entrants=entrants,
        steps_executed=len(step_logs),
        exact_evals=exact_evals,
        accepted_moves=accepted_moves,
        accepted_by_kind=accepted_by_kind,
        gls_updates=penalties.updates,
        plateau_steps=plateau_steps,
        plateau_escapes=plateau_escapes,
        hv_gain=hv_gain,
        bill_gain=bill_gain,
        flow_gain=flow_gain,
        stopped_reason=stopped_reason,
        model_s=model_s,
        gen_s=gen_s,
        screen_s=screen_s,
        exact_s=exact_s,
        step_logs=tuple(step_logs),
        skipped_cached=skipped_cached,
        novelty_exhausted=novelty_exhausted and exact_evals == 0,
    )


__all__ = [
    "AtomicMove",
    "GLSPenalties",
    "MOVE_KINDS",
    "NPGLSConfig",
    "NPGLSStepTelemetry",
    "NPGLSTrajectoryResult",
    "OnlineNPGLSAdapter",
    "WINDOW_SECONDS",
    "estimate_move_delta",
    "exact_augmented_potential",
    "extract_move_delta_features",
    "generate_atomic_moves",
    "materialize_move",
    "run_npgls_trajectory",
    "select_focus_jobs",
    "update_gls_penalties",
]
