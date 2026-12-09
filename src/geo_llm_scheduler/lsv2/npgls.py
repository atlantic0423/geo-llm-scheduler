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
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from random import Random

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.engine.evaluation import (
    CommitDeadlineReached,
    EvaluationCapReached,
    EvaluationGateway,
)
from geo_llm_scheduler.lsv2.b_diff_selector import LSContext
from geo_llm_scheduler.lsv2.frontier import FrozenFrame
from geo_llm_scheduler.lsv2.npgls_model import NPGLSModel, PotentialField

WINDOW_SECONDS = 900.0
MOVE_KINDS = ("M1_OS", "M2_INTRA", "M3_DONOR", "M3_REGION")
GLSFeature = tuple[str, ...]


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


@dataclass(frozen=True)
class AtomicMove:
    """One minimal legal atomic edit to ``Genotype(ms, os)``."""

    kind: str
    job: int
    genotype: Genotype
    ms_changes: tuple[tuple[int, int, int], ...] = ()
    os_shift: tuple[int, int, int] | None = None  # (op, target_op, direction: -1 earlier / +1 later)


@dataclass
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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class _TrajectoryRef:
    """Fixed root-level reference scales so SoftPeak stays strictly monotone."""

    ideal_f: float
    ideal_b: float
    span_f: float
    span_b: float
    bill_scale: float
    ref_peaks: tuple[float, ...]
    dem_weights: tuple[float, ...]
    mean_tariffs: tuple[float, ...]
    donor_ms: tuple[int, ...] | None
    donor_diff_set: frozenset[int]
    donor_denom: float
    eligible_cache: dict[tuple[int, int], tuple[int, ...]]


@dataclass(frozen=True)
class _StepSnapshot:
    """O(|O|) per-step index shared by focus selection and O(1) move screening."""

    problem: ProblemInstance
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
    mach_wait: tuple[float, ...]
    mach_busy_sec: tuple[float, ...]
    op_downstream_queued: tuple[int, ...]
    op_pos_in_os: tuple[int, ...]
    mach_os_seq: tuple[tuple[tuple[int, int], ...], ...]
    win_peaks: tuple[float, ...]
    base_tch: float


def _mean_tariff(problem: ProblemInstance, region: int) -> float:
    tariffs = problem.regions[region].tariffs
    if not tariffs:
        return 0.0
    total_dur = 0.0
    weighted = 0.0
    for seg in tariffs:
        d = seg.end - seg.start
        if d > 0.0:
            total_dur += d
            weighted += d * seg.price
    return (weighted / total_dur) if total_dur > 0.0 else tariffs[0].price


def _tariff_at(problem: ProblemInstance, region: int, t: float) -> float:
    tariffs = problem.regions[region].tariffs
    if not tariffs:
        return 0.0
    for seg in tariffs:
        if seg.start <= t < seg.end:
            return seg.price
    return tariffs[-1].price


def _build_trajectory_ref(
    problem: ProblemInstance,
    root: Candidate,
    frame: FrozenFrame,
    context: LSContext,
    field: PotentialField,
) -> _TrajectoryRef:
    span_f = frame.nadir[0] - frame.ideal[0]
    span_b = frame.nadir[1] - frame.ideal[1]
    if span_f <= 1e-9 * max(1.0, abs(root.evaluation.flow)):
        span_f = max(abs(root.evaluation.flow), 1.0)
    if span_b <= 1e-9 * max(1.0, abs(root.evaluation.bill)):
        span_b = max(abs(root.evaluation.bill), 1.0)
    bill_scale = max(abs(root.evaluation.bill), span_b, 1.0)

    windows = root.evaluation.windows
    ref_peaks = tuple(
        max(windows[r], default=0.0) if r < len(windows) else 0.0
        for r in range(len(problem.regions))
    )
    total_dem = sum(
        problem.regions[r].demand_rate * ref_peaks[r] for r in range(len(problem.regions))
    )
    dem_norm_base = max(total_dem, span_b, 1.0)
    dem_weights = tuple(
        (problem.regions[r].demand_rate * ref_peaks[r]) / dem_norm_base
        for r in range(len(problem.regions))
    )
    mean_tariffs = tuple(_mean_tariff(problem, r) for r in range(len(problem.regions)))

    donor_ms = context.donor_candidate.genotype.ms if context.donor_candidate is not None else None
    diff_set = frozenset(context.donor_diff_jobs) if donor_ms is not None else frozenset()
    # Normalize donor deviation by total job-level salience O(N) so 1-job alignment
    # stays strictly O(1/N), commensurate with 1-job Flow/Bill changes.
    donor_denom = max(sum(field.gamma_jobs), float(len(problem.jobs)), 1.0)
    return _TrajectoryRef(
        ideal_f=frame.ideal[0],
        ideal_b=frame.ideal[1],
        span_f=span_f,
        span_b=span_b,
        bill_scale=bill_scale,
        ref_peaks=ref_peaks,
        dem_weights=dem_weights,
        mean_tariffs=mean_tariffs,
        donor_ms=donor_ms,
        donor_diff_set=diff_set,
        donor_denom=donor_denom,
        eligible_cache={},
    )


def _aug_tch(
    flow: float, bill: float, weight: tuple[float, float], ref: _TrajectoryRef, rho: float
) -> float:
    zf = (flow - ref.ideal_f) / ref.span_f
    zb = (bill - ref.ideal_b) / ref.span_b
    lf, lb = weight
    return max(lf * zf, lb * zb) + rho * (lf * zf + lb * zb)


def _soft_peak_cell(power: float, ref_peak: float, thr: float) -> float:
    if ref_peak <= 1e-12 or power <= 0.0:
        return 0.0
    excess = power / ref_peak - thr
    if excess <= 0.0:
        return 0.0
    return (excess * excess) / (1.0 - thr)


def _machine_busy_seconds(
    problem: ProblemInstance, candidate: Candidate
) -> tuple[tuple[tuple[tuple[float, float, int], ...], ...], tuple[float, ...]]:
    n_mach = len(problem.instances)
    buckets: list[list[tuple[float, float, int]]] = [[] for _ in range(n_mach)]
    ms = candidate.genotype.ms
    starts = candidate.schedule.starts
    for o, m in enumerate(ms):
        a = starts[o]
        b = a + problem.profile(o).duration
        buckets[m].append((a, b, o))
    mach_ops: list[tuple[tuple[float, float, int], ...]] = []
    busy_secs: list[float] = []
    for ops in buckets:
        ops.sort()
        mach_ops.append(tuple(ops))
        total = 0.0
        cur_a = -1.0
        cur_b = -1.0
        for a, b, _ in ops:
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
        busy_secs.append(total)
    return tuple(mach_ops), tuple(busy_secs)


def _active_gls_features(
    problem: ProblemInstance,
    candidate: Candidate,
    ref: _TrajectoryRef,
    config: NPGLSConfig,
    mach_wait: tuple[float, ...],
) -> dict[tuple[str, int, int], float]:
    """Return active GLS features mapped to their dimensionless physical utility."""
    active: dict[tuple[str, int, int], float] = {}
    windows = candidate.evaluation.windows
    for r, avgs in enumerate(windows):
        rp = ref.ref_peaks[r]
        if rp <= 1e-12:
            continue
        thr = config.gls_peak_threshold * rp
        dw = ref.dem_weights[r]
        for w, p in enumerate(avgs):
            if p >= thr:
                active[("win", r, w)] = max(1e-6, dw * (p / rp))
    for m, w_sum in enumerate(mach_wait):
        if w_sum > 1e-9:
            active[("mach", m, 0)] = max(1e-6, w_sum / ref.span_f)
    ms = candidate.genotype.ms
    for u, job in enumerate(problem.jobs):
        if job.kv_delay > 0.0 and ms[2 * u] != ms[2 * u + 1]:
            active[("kv", u, 0)] = max(1e-6, job.kv_delay / ref.span_f)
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
) -> float:
    """Compute exact augmented potential ``H_theta`` from an exact-evaluated candidate."""
    cfg = config or NPGLSConfig()
    if not candidate.evaluation.feasible:
        return float("inf")
    tref = ref or _build_trajectory_ref(problem, context.seed_candidate, frame, context, field)
    w = field.weights
    ev = candidate.evaluation
    ms = candidate.genotype.ms

    tch = _aug_tch(ev.flow, ev.bill, context.weight, tref, cfg.aug_tch_rho)

    # 1. Smooth tie-peak potential over all 900s regional windows
    soft_peak = 0.0
    for r, avgs in enumerate(ev.windows):
        rp = tref.ref_peaks[r]
        if rp <= 1e-12:
            continue
        dw = tref.dem_weights[r]
        alpha_r = field.alpha_windows[r] if r < len(field.alpha_windows) else ()
        default_a = alpha_r[-1] if alpha_r else 1.0
        for idx_w, p in enumerate(avgs):
            cell = _soft_peak_cell(p, rp, cfg.soft_peak_threshold)
            if cell > 0.0:
                a_rw = alpha_r[idx_w] if idx_w < len(alpha_r) else default_a
                soft_peak += dw * a_rw * cell

    # 2. Normalized TOU energy term
    tou_term = ev.tou / tref.bill_scale

    # 3. Cross-machine KV delay term
    kv_total = 0.0
    for u, job in enumerate(problem.jobs):
        if job.kv_delay > 0.0 and ms[2 * u] != ms[2 * u + 1]:
            kv_total += job.kv_delay
    kv_term = kv_total / tref.span_f

    # 4. Busy-machine floor energy term
    _, busy_secs = _machine_busy_seconds(problem, candidate)
    floor_cny = 0.0
    for m, sec in enumerate(busy_secs):
        if sec > 0.0:
            reg = problem.instances[m].region
            floor_cny += problem.floor_kw(m) * (sec / 3600.0) * tref.mean_tariffs[reg]
    floor_term = floor_cny / tref.bill_scale

    # 5. MOEA/D neighbor donor disagreement term
    donor_term = 0.0
    if tref.donor_ms is not None and tref.donor_diff_set and w.w_donor > 0.0:
        diff_w = 0.0
        for u in tref.donor_diff_set:
            if ms[2 * u] != tref.donor_ms[2 * u] or ms[2 * u + 1] != tref.donor_ms[2 * u + 1]:
                diff_w += field.gamma_jobs[u] if u < len(field.gamma_jobs) else 1.0
        donor_term = diff_w / tref.donor_denom

    # 6. Online GLS penalty term
    gls_term = 0.0
    if w.eta_gls > 0.0 and penalties.values:
        waits = candidate.schedule.resource_wait
        n_mach = len(problem.instances)
        m_waits = [0.0] * n_mach
        for o, m in enumerate(ms):
            if o < len(waits):
                m_waits[m] += waits[o]
        active = _active_gls_features(problem, candidate, tref, cfg, tuple(m_waits))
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
    starts = candidate.schedule.starts
    ends = tuple(starts[o] + problem.profile(o).duration for o in range(problem.operation_count))
    waits = (
        candidate.schedule.resource_wait
        if len(candidate.schedule.resource_wait) == problem.operation_count
        else (0.0,) * problem.operation_count
    )
    mach_ops, mach_busy = _machine_busy_seconds(problem, candidate)
    ms = candidate.genotype.ms
    n_mach = len(problem.instances)
    m_wait = [0.0] * n_mach
    for o, m in enumerate(ms):
        m_wait[m] += waits[o]

    # Compute downstream queued operations in the same busy cluster per op in O(|O|).
    # Moving an upstream blocker off a congested machine relieves all queued ops behind it.
    op_downstream = [0] * problem.operation_count
    for ops in mach_ops:
        n_m = len(ops)
        if n_m < 2:
            continue
        # Walk backwards tracking the continuous busy cluster and count of waiting ops behind.
        cluster_start = ops[-1][0]
        queued_behind = 0
        for idx_m in range(n_m - 1, -1, -1):
            a_m, b_m, op_id = ops[idx_m]
            if idx_m < n_m - 1 and b_m < cluster_start - 1e-6:
                queued_behind = 0
                cluster_start = a_m
            else:
                if a_m < cluster_start:
                    cluster_start = a_m
            op_downstream[op_id] = queued_behind
            if waits[op_id] > 1e-6:
                queued_behind += 1

    # Map every operation to its exact index in OS, and group OS indices by machine.
    op_pos = [-1] * problem.operation_count
    mach_os_lists: list[list[tuple[int, int]]] = [[] for _ in range(n_mach)]
    seen = [0] * len(problem.jobs)
    for pos, job_idx in enumerate(candidate.genotype.os):
        op = 2 * job_idx + seen[job_idx]
        seen[job_idx] += 1
        op_pos[op] = pos
        mach_os_lists[ms[op]].append((pos, op))

    win_peaks = tuple(max(avgs, default=0.0) for avgs in candidate.evaluation.windows)
    ev = candidate.evaluation
    base_tch = _aug_tch(ev.flow, ev.bill, context.weight, ref, config.aug_tch_rho)
    return _StepSnapshot(
        problem=problem,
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
        mach_wait=tuple(m_wait),
        mach_busy_sec=mach_busy,
        op_downstream_queued=tuple(op_downstream),
        op_pos_in_os=tuple(op_pos),
        mach_os_seq=tuple(tuple(seq) for seq in mach_os_lists),
        win_peaks=win_peaks,
        base_tch=base_tch,
    )


def select_focus_jobs(
    snap: _StepSnapshot,
    k: int,
    *,
    rng: Random | None = None,
    shuffle_scores: bool = False,
) -> tuple[int, ...]:
    """Rank jobs purely by local augmented-potential stress and return top ``k``."""
    problem = snap.problem
    n_jobs = len(problem.jobs)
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
    cfg = snap.config
    lam_f, _ = snap.context.weight

    mach_counts = [len(ops) for ops in snap.mach_ops]
    max_floor = max((problem.floor_kw(m) for m in range(len(problem.instances))), default=1.0)
    if max_floor <= 0.0:
        max_floor = 1.0

    # Collect per-job raw stress dimensions, then scale each dimension to [0, 1]
    # across jobs so Flow/KV/wait/peak/floor/donor remain mutually commensurate.
    raw_pk: list[float] = []
    raw_wt: list[float] = []
    raw_kv: list[float] = []
    raw_fl: list[float] = []
    raw_dn: list[float] = []
    raw_gls: list[float] = []
    gammas: list[float] = []

    for u, job in enumerate(problem.jobs):
        op_p = 2 * u
        op_d = 2 * u + 1
        mp = ms[op_p]
        md = ms[op_d]
        reg = problem.instances[mp].region

        pk_stress = 0.0
        gls_stress = 0.0
        avgs = windows[reg] if reg < len(windows) else ()
        rp = ref.ref_peaks[reg]
        if avgs and rp > 1e-12:
            alpha_r = snap.field.alpha_windows[reg] if reg < len(snap.field.alpha_windows) else ()
            wa_p = min(len(avgs) - 1, max(0, int(snap.starts[op_p] // WINDOW_SECONDS)))
            wb_p = min(
                len(avgs) - 1,
                max(0, int(max(snap.starts[op_p], snap.ends[op_p] - 1e-9) // WINDOW_SECONDS)),
            )
            wa_d = min(len(avgs) - 1, max(0, int(snap.starts[op_d] // WINDOW_SECONDS)))
            wb_d = min(
                len(avgs) - 1,
                max(0, int(max(snap.starts[op_d], snap.ends[op_d] - 1e-9) // WINDOW_SECONDS)),
            )
            seen_w: set[int] = set()
            for lo_w, hi_w in ((wa_p, wb_p), (wa_d, wb_d)):
                for idx_w in range(lo_w, hi_w + 1):
                    if idx_w in seen_w:
                        continue
                    seen_w.add(idx_w)
                    cell = _soft_peak_cell(avgs[idx_w], rp, cfg.soft_peak_threshold)
                    a_rw = alpha_r[idx_w] if idx_w < len(alpha_r) else 1.0
                    pk_stress += ref.dem_weights[reg] * a_rw * cell
                    gls_w = pen.get(("win", reg, idx_w))
                    if gls_w > 0:
                        gls_stress += float(gls_w)

        # Flow/queue stress combines own wait + downstream blocker externality (k_behind * dur)
        dur_p = job.prefill.duration
        dur_d = job.decode.duration
        wt_stress = (
            snap.waits[op_p]
            + snap.waits[op_d]
            + snap.op_downstream_queued[op_p] * dur_p
            + snap.op_downstream_queued[op_d] * dur_d
        )
        gls_stress += float(pen.get(("mach", mp, 0)))
        if md != mp:
            gls_stress += float(pen.get(("mach", md, 0)))

        kv_stress = job.kv_delay if (job.kv_delay > 0.0 and mp != md) else 0.0
        if kv_stress > 0.0:
            gls_stress += float(pen.get(("kv", u, 0)))

        fl_stress = (
            (problem.floor_kw(mp) / max_floor) / max(mach_counts[mp], 1)
            + (problem.floor_kw(md) / max_floor) / max(mach_counts[md], 1)
        ) * 0.5

        gamma_u = snap.field.gamma_jobs[u] if u < len(snap.field.gamma_jobs) else 0.5
        dn_stress = (
            gamma_u
            if (
                ref.donor_ms is not None
                and u in ref.donor_diff_set
                and (mp != ref.donor_ms[op_p] or md != ref.donor_ms[op_d])
            )
            else 0.0
        )

        raw_pk.append(pk_stress)
        raw_wt.append(wt_stress)
        raw_kv.append(kv_stress)
        raw_fl.append(fl_stress)
        raw_dn.append(dn_stress)
        raw_gls.append(gls_stress)
        gammas.append(gamma_u)

    max_pk = max(raw_pk, default=0.0) or 1.0
    max_wt = max(raw_wt, default=0.0) or 1.0
    max_kv = max(raw_kv, default=0.0) or 1.0
    max_fl = max(raw_fl, default=0.0) or 1.0
    max_dn = max(raw_dn, default=0.0) or 1.0
    max_gls = max(raw_gls, default=0.0) or 1.0

    scores: list[tuple[float, int]] = []
    for u in range(n_jobs):
        total = (
            w.w_peak * (raw_pk[u] / max_pk)
            + max(0.25, lam_f) * (raw_wt[u] / max_wt)
            + w.w_kv * (raw_kv[u] / max_kv)
            + w.w_floor * (raw_fl[u] / max_fl)
            + w.w_donor * (raw_dn[u] / max_dn)
            + w.eta_gls * (raw_gls[u] / max_gls)
            + 0.15 * gammas[u]
        )
        scores.append((total, u))

    if shuffle_scores and rng is not None:
        jobs_only = [u for _, u in scores]
        rng.shuffle(jobs_only)
        return tuple(jobs_only[:k])

    scores.sort(key=lambda item: (-item[0], item[1]))
    return tuple(u for _, u in scores[:k])


def _shifted_os(
    os_tuple: tuple[int, ...],
    pos: int,
    tgt_pos: int,
    op: int,
    pos_p: int,
    pos_d: int,
) -> tuple[int, ...] | None:
    """Shift ``os_tuple[pos]`` to ``tgt_pos`` while strictly preserving P-before-D."""
    if pos == tgt_pos:
        return None
    is_decode = op % 2 == 1
    if tgt_pos < pos:
        # Moving earlier: Decode must remain strictly after its own Prefill.
        if is_decode and tgt_pos <= pos_p:
            return None
    else:
        # Moving later: Prefill must remain strictly before its own Decode.
        if (not is_decode) and tgt_pos >= pos_d:
            return None
    buf = list(os_tuple)
    job_val = buf.pop(pos)
    buf.insert(tgt_pos, job_val)
    out = tuple(buf)
    return None if out == os_tuple else out


def generate_atomic_moves(
    snap: _StepSnapshot,
    focus_jobs: tuple[int, ...],
    rng: Random,
) -> list[AtomicMove]:
    """Generate unbiased legal atomic moves (M1_OS, M2_INTRA, M3_DONOR, M3_REGION)."""
    problem = snap.problem
    cfg = snap.config
    ms = snap.candidate.genotype.ms
    os_tuple = snap.candidate.genotype.os
    moves: list[AtomicMove] = []
    seen_genotypes: set[Genotype] = {snap.candidate.genotype}

    def _add(move: AtomicMove) -> None:
        if move.genotype not in seen_genotypes:
            seen_genotypes.add(move.genotype)
            moves.append(move)

    # 1. M1_OS: Unbiased legal same-machine local OS shifts (+-1 .. +-os_shift_radius)
    radius = cfg.os_shift_radius
    for u in focus_jobs:
        op_p = 2 * u
        op_d = 2 * u + 1
        pos_p = snap.op_pos_in_os[op_p]
        pos_d = snap.op_pos_in_os[op_d]
        for op in (op_p, op_d):
            m = ms[op]
            seq = snap.mach_os_seq[m]
            if len(seq) < 2:
                continue
            pos = snap.op_pos_in_os[op]
            # Locate op in its same-machine OS subsequence
            idx = -1
            for k_idx, (p_k, o_k) in enumerate(seq):
                if o_k == op:
                    idx = k_idx
                    break
            if idx < 0:
                continue
            for delta in range(-radius, radius + 1):
                if delta == 0:
                    continue
                nb_idx = idx + delta
                if 0 <= nb_idx < len(seq):
                    tgt_pos, tgt_op = seq[nb_idx]
                    new_os = _shifted_os(os_tuple, pos, tgt_pos, op, pos_p, pos_d)
                    if new_os is not None:
                        _add(
                            AtomicMove(
                                kind="M1_OS",
                                job=u,
                                genotype=Genotype(ms, new_os),
                                os_shift=(op, tgt_op, -1 if delta < 0 else 1),
                            )
                        )

    elig_cache = snap.ref.eligible_cache

    def _elig(op_idx: int, reg_idx: int) -> tuple[int, ...]:
        key = (op_idx, reg_idx)
        cached = elig_cache.get(key)
        if cached is None:
            cached = problem.eligible(op_idx, region=reg_idx)
            elig_cache[key] = cached
        return cached

    # 2. M2_INTRA: Unbiased enumeration of ALL eligible same-region servers
    for u in focus_jobs:
        op_p = 2 * u
        op_d = 2 * u + 1
        cur_p = ms[op_p]
        cur_d = ms[op_d]
        reg = problem.instances[cur_p].region
        for new_m in _elig(op_p, reg):
            if new_m == cur_p:
                continue
            new_ms = list(ms)
            new_ms[op_p] = new_m
            _add(
                AtomicMove(
                    kind="M2_INTRA",
                    job=u,
                    genotype=Genotype(tuple(new_ms), os_tuple),
                    ms_changes=((op_p, cur_p, new_m),),
                )
            )
        for new_m in _elig(op_d, reg):
            if new_m == cur_d:
                continue
            new_ms = list(ms)
            new_ms[op_d] = new_m
            _add(
                AtomicMove(
                    kind="M2_INTRA",
                    job=u,
                    genotype=Genotype(tuple(new_ms), os_tuple),
                    ms_changes=((op_d, cur_d, new_m),),
                )
            )

    # 3. M3_DONOR: Donor-guided single-job (ms[2u], ms[2u+1]) switch
    donor_ms = snap.ref.donor_ms
    if donor_ms is not None and snap.ref.donor_diff_set:
        donor_targets = [u for u in focus_jobs if u in snap.ref.donor_diff_set]
        if len(donor_targets) < 2:
            extra = [
                u
                for u in sorted(
                    snap.ref.donor_diff_set,
                    key=lambda j: (
                        -(snap.field.gamma_jobs[j] if j < len(snap.field.gamma_jobs) else 0.0),
                        j,
                    ),
                )
                if u not in donor_targets
            ]
            donor_targets.extend(extra[: 2 - len(donor_targets)])
        for u in donor_targets:
            op_p = 2 * u
            op_d = 2 * u + 1
            cur_p, cur_d = ms[op_p], ms[op_d]
            dp, dd = donor_ms[op_p], donor_ms[op_d]
            if dp == cur_p and dd == cur_d:
                continue
            new_ms = list(ms)
            new_ms[op_p] = dp
            new_ms[op_d] = dd
            changes: list[tuple[int, int, int]] = []
            if dp != cur_p:
                changes.append((op_p, cur_p, dp))
            if dd != cur_d:
                changes.append((op_d, cur_d, dd))
            _add(
                AtomicMove(
                    kind="M3_DONOR",
                    job=u,
                    genotype=Genotype(tuple(new_ms), os_tuple),
                    ms_changes=tuple(changes),
                )
            )

    # 4. M3_REGION: Unbiased cross-region single-job moves for top focused jobs
    n_regions = len(problem.regions)
    if n_regions > 1 and cfg.cross_region_jobs > 0:
        cap_pairs = cfg.cross_region_pairs_per_region
        for u in focus_jobs[: cfg.cross_region_jobs]:
            op_p = 2 * u
            op_d = 2 * u + 1
            cur_p, cur_d = ms[op_p], ms[op_d]
            cur_reg = problem.instances[cur_p].region
            for r_tgt in range(n_regions):
                if r_tgt == cur_reg:
                    continue
                ep = _elig(op_p, r_tgt)
                ed = _elig(op_d, r_tgt)
                if not ep or not ed:
                    continue
                ed_set = set(ed)
                common = [m for m in ep if m in ed_set]
                pairs: list[tuple[int, int]] = []
                if common:
                    if len(common) <= cap_pairs:
                        pairs = [(m, m) for m in common]
                    else:
                        chosen = rng.sample(common, cap_pairs)
                        pairs = [(m, m) for m in chosen]
                else:
                    # Disaggregated P-only / D-only target region
                    pairs.append((ep[0], ed[0]))
                    if cap_pairs >= 2 and (len(ep) > 1 or len(ed) > 1):
                        p2 = ep[rng.randrange(len(ep))]
                        d2 = ed[rng.randrange(len(ed))]
                        if (p2, d2) != pairs[0]:
                            pairs.append((p2, d2))
                for np_m, nd_m in pairs:
                    new_ms = list(ms)
                    new_ms[op_p] = np_m
                    new_ms[op_d] = nd_m
                    _add(
                        AtomicMove(
                            kind="M3_REGION",
                            job=u,
                            genotype=Genotype(tuple(new_ms), os_tuple),
                            ms_changes=((op_p, cur_p, np_m), (op_d, cur_d, nd_m)),
                        )
                    )

    return moves


def _queue_insert_stats(
    mach_ops: tuple[tuple[float, float, int], ...],
    est: float,
    dur: float,
    *,
    exclude_op: int,
    problem: ProblemInstance,
    machine: int,
    check_op: int,
    waits: tuple[float, ...],
) -> tuple[bool, float, int]:
    """Estimate overlap, queue wait from ``est``, and displaced downstream ops on ``machine``."""
    prof = problem.profile(check_op)
    comp_new = prof.compute
    vram_new = prof.vram
    vram_cap = problem.instances[machine].vram

    # Advance earliest conflict-free start through the busy cluster starting at est
    cur_a = est
    cur_b = est + dur
    any_overlap = False
    downstream_pushed = 0
    for oa, ob, op_id in mach_ops:
        if op_id == exclude_op:
            continue
        if ob <= cur_a:
            continue
        if oa < cur_b:
            any_overlap = True
            oprof = problem.profile(op_id)
            if (oprof.compute + comp_new > 1.0 + 1e-9) or (
                oprof.vram + vram_new > vram_cap + 1e-9
            ):
                if oa <= cur_a:
                    # Conflicting op already running/ahead at cur_a pushes check_op forward
                    cur_a = ob
                    cur_b = cur_a + dur
                else:
                    # check_op starts ahead of a later conflicting op and pushes it back
                    downstream_pushed += 1
        elif oa >= cur_b:
            # Count queued ops chained immediately behind this busy cluster
            if waits[op_id] > 1e-6 and oa <= cur_b + dur:
                downstream_pushed += 1
            elif oa > cur_b + dur:
                break
    return any_overlap, max(0.0, cur_a - est), downstream_pushed


def _window_overlaps(a: float, b: float) -> list[tuple[int, float]]:
    """Return ``(window_index, fraction_of_900s)`` overlapped by ``[a, b]``."""
    if b <= a:
        return []
    w0 = max(0, int(a // WINDOW_SECONDS))
    w1 = max(w0, int(max(a, b - 1e-9) // WINDOW_SECONDS))
    out: list[tuple[int, float]] = []
    for w in range(w0, w1 + 1):
        lo = max(a, w * WINDOW_SECONDS)
        hi = min(b, (w + 1) * WINDOW_SECONDS)
        if hi > lo:
            out.append((w, (hi - lo) / WINDOW_SECONDS))
    return out


def _estimate_win_and_peak_deltas(
    snap: _StepSnapshot,
    win_deltas: dict[tuple[int, int], float],
) -> tuple[float, float, float]:
    """Compute ``(d_soft_peak, d_demand_cny, d_gls_win)`` for sparse ``(region, win)`` edits."""
    problem = snap.problem
    windows = snap.candidate.evaluation.windows
    ref = snap.ref
    cfg = snap.config
    pen = snap.penalties

    d_soft_peak = 0.0
    d_gls_win = 0.0
    touched_regions: dict[int, dict[int, float]] = {}

    for (r, w_idx), dp in win_deltas.items():
        if abs(dp) <= 1e-12:
            continue
        avgs = windows[r] if r < len(windows) else ()
        old_p = avgs[w_idx] if w_idx < len(avgs) else 0.0
        new_p = max(0.0, old_p + dp)
        touched_regions.setdefault(r, {})[w_idx] = new_p

        rp = ref.ref_peaks[r]
        if rp > 1e-12:
            dw = ref.dem_weights[r]
            alpha_r = snap.field.alpha_windows[r] if r < len(snap.field.alpha_windows) else ()
            a_rw = alpha_r[w_idx] if w_idx < len(alpha_r) else (alpha_r[-1] if alpha_r else 1.0)
            old_cell = _soft_peak_cell(old_p, rp, cfg.soft_peak_threshold)
            new_cell = _soft_peak_cell(new_p, rp, cfg.soft_peak_threshold)
            d_soft_peak += dw * a_rw * (new_cell - old_cell)

            gls_p = pen.get(("win", r, w_idx))
            if gls_p > 0:
                thr = cfg.gls_peak_threshold * rp
                was_active = old_p >= thr
                now_active = new_p >= thr
                if was_active != now_active:
                    d_gls_win += float(gls_p) if now_active else -float(gls_p)
                elif was_active:
                    # Continuous directional gradient inside a penalized peak window
                    d_gls_win += float(gls_p) * (dp / rp)

    d_demand_cny = 0.0
    for r, overrides in touched_regions.items():
        avgs = windows[r] if r < len(windows) else ()
        old_peak = snap.win_peaks[r] if r < len(snap.win_peaks) else 0.0
        new_peak = 0.0
        for w_idx, val in enumerate(avgs):
            cand_p = overrides.get(w_idx, val)
            if cand_p > new_peak:
                new_peak = cand_p
        for w_idx, val in overrides.items():
            if w_idx >= len(avgs) and val > new_peak:
                new_peak = val
        d_demand_cny += problem.regions[r].demand_rate * (new_peak - old_peak)

    return d_soft_peak, d_demand_cny, d_gls_win


def estimate_move_delta(snap: _StepSnapshot, move: AtomicMove) -> float:
    """Fast O(1) first-order estimate of ``H_theta(move) - H_theta(current)``."""
    problem = snap.problem
    w = snap.field.weights
    ref = snap.ref
    ev = snap.candidate.evaluation
    pen = snap.penalties

    if move.os_shift is not None:
        op, tgt_op, direction = move.os_shift
        m = snap.candidate.genotype.ms[op]
        reg = problem.instances[m].region
        prof_op = problem.profile(op)
        prof_tgt = problem.profile(tgt_op)
        server = problem.instances[m]
        conflict = (prof_op.compute + prof_tgt.compute > 1.0 + 1e-9) or (
            prof_op.vram + prof_tgt.vram > server.vram + 1e-9
        )
        a_op = snap.starts[op]
        a_tgt, b_tgt = snap.starts[tgt_op], snap.ends[tgt_op]
        est_op = a_op - snap.waits[op]

        if direction < 0:
            # Moving op earlier before tgt_op (Smith's rule when op is shorter than tgt_op)
            new_a_op = max(est_op, a_tgt)
            reclaim = max(0.0, a_op - new_a_op)
            new_a_tgt = (new_a_op + prof_op.duration) if conflict else a_tgt
            push_tgt = max(0.0, new_a_tgt - a_tgt)
            op_mult = 1.5 if op % 2 == 0 else 1.0
            tgt_mult = 1.5 if tgt_op % 2 == 0 else 1.0
            d_flow = tgt_mult * push_tgt - op_mult * reclaim
        else:
            # Moving op later after tgt_op: if tgt_op was waiting on op (or op is longer
            # than tgt_op in a tight queue), tgt_op starts earlier (Smith's rule!).
            est_tgt = a_tgt - snap.waits[tgt_op]
            if conflict and a_tgt >= a_op - 1e-6:
                new_a_tgt = max(est_tgt, a_op)
                tgt_reclaim = max(0.0, a_tgt - new_a_tgt)
                new_a_op = max(a_op, new_a_tgt + prof_tgt.duration)
                push_op = max(0.0, new_a_op - a_op)
                op_mult = 1.5 if op % 2 == 0 else 1.0
                tgt_mult = 1.5 if tgt_op % 2 == 0 else 1.0
                d_flow = op_mult * push_op - tgt_mult * tgt_reclaim
            else:
                new_a_op = max(a_op, b_tgt) if conflict else max(a_op, a_tgt)
                push_op = max(0.0, new_a_op - a_op)
                new_a_tgt = a_tgt
                op_mult = 1.5 if op % 2 == 0 else 1.0
                d_flow = op_mult * push_op

        win_deltas: dict[tuple[int, int], float] = {}
        d_tou = 0.0
        for o_id, old_a, new_a, dur in (
            (op, a_op, new_a_op, prof_op.duration),
            (tgt_op, a_tgt, new_a_tgt, prof_tgt.duration),
        ):
            if abs(new_a - old_a) <= 1e-9:
                continue
            op_kw = problem.load_kw(o_id, m)
            if op_kw <= 0.0:
                op_kw = problem.floor_kw(m) * 0.5
            for w_idx, frac in _window_overlaps(old_a, old_a + dur):
                win_deltas[(reg, w_idx)] = win_deltas.get((reg, w_idx), 0.0) - op_kw * frac
            for w_idx, frac in _window_overlaps(new_a, new_a + dur):
                win_deltas[(reg, w_idx)] = win_deltas.get((reg, w_idx), 0.0) + op_kw * frac
            old_price = _tariff_at(problem, reg, old_a + 0.5 * dur)
            new_price = _tariff_at(problem, reg, new_a + 0.5 * dur)
            d_tou += op_kw * (new_price - old_price) * (dur / 3600.0)

        d_soft_peak, d_demand, d_gls_win = _estimate_win_and_peak_deltas(snap, win_deltas)
        d_gls_mach = 0.0
        gls_m = pen.get(("mach", m, 0))
        if gls_m > 0 and d_flow < 0.0:
            d_gls_mach = -float(gls_m) * min(1.0, (-d_flow) / max(prof_op.duration, 1.0))

        new_tch = _aug_tch(
            ev.flow + d_flow,
            ev.bill + d_tou + d_demand,
            snap.context.weight,
            ref,
            snap.config.aug_tch_rho,
        )
        return (
            (new_tch - snap.base_tch)
            + w.w_peak * d_soft_peak
            + w.w_tou * (d_tou / ref.bill_scale)
            + w.eta_gls * (d_gls_win + d_gls_mach)
        )

    # MS move (M2_INTRA, M3_DONOR, M3_REGION)
    u = move.job
    job = problem.jobs[u]
    op_p = 2 * u
    op_d = 2 * u + 1
    old_ms = snap.candidate.genotype.ms
    new_ms = move.genotype.ms

    # Exact KV delay delta
    d_kv = 0.0
    d_gls_kv = 0.0
    if job.kv_delay > 0.0:
        was_split = old_ms[op_p] != old_ms[op_d]
        now_split = new_ms[op_p] != new_ms[op_d]
        if was_split != now_split:
            d_kv = job.kv_delay if now_split else -job.kv_delay
            gls_k = pen.get(("kv", u, 0))
            if gls_k > 0:
                d_gls_kv = float(gls_k) if now_split else -float(gls_k)

    d_flow = d_kv
    d_tou = 0.0
    d_floor_cny = 0.0
    d_gls_mach = 0.0
    win_deltas = {}

    for op, old_m, new_m in move.ms_changes:
        a = snap.starts[op]
        b = snap.ends[op]
        dur = b - a
        est_op = a - snap.waits[op]
        # True earliest availability on new_m shifts by d_kv when Decode KV link changes.
        if op == op_d and d_kv != 0.0:
            est_new = max(snap.ends[op_p], est_op + d_kv)
        else:
            est_new = est_op
        old_reg = problem.instances[old_m].region
        new_reg = problem.instances[new_m].region

        old_overlaps = any(
            op_id != op and ob > a and oa < b for oa, ob, op_id in snap.mach_ops[old_m]
        )
        new_overlaps, est_new_wait, pushed_new = _queue_insert_stats(
            snap.mach_ops[new_m],
            est_new,
            dur,
            exclude_op=op,
            problem=problem,
            machine=new_m,
            check_op=op,
            waits=snap.waits,
        )
        new_a = est_new + est_new_wait
        new_b = new_a + dur

        # First-order Flow delta: own wait change + downstream queue externality on old_m vs new_m
        wait_delta = est_new_wait - snap.waits[op]
        relieved_old = snap.op_downstream_queued[op]
        queue_ext = (pushed_new - relieved_old) * dur * 0.75
        d_flow += (1.5 if op % 2 == 0 else 1.0) * wait_delta + queue_ext

        # Effective power removed from old_m and added to new_m
        old_floor_marginal = 0.0 if old_overlaps else problem.floor_kw(old_m)
        new_floor_marginal = 0.0 if new_overlaps else problem.floor_kw(new_m)
        old_kw = problem.load_kw(op, old_m) + old_floor_marginal
        new_kw = problem.load_kw(op, new_m) + new_floor_marginal

        for w_idx, frac in _window_overlaps(a, b):
            win_deltas[(old_reg, w_idx)] = win_deltas.get((old_reg, w_idx), 0.0) - old_kw * frac
        for w_idx, frac in _window_overlaps(new_a, new_b):
            win_deltas[(new_reg, w_idx)] = win_deltas.get((new_reg, w_idx), 0.0) + new_kw * frac

        old_p = _tariff_at(problem, old_reg, a + 0.5 * dur)
        new_p = _tariff_at(problem, new_reg, new_a + 0.5 * dur)
        d_tou += (new_kw * new_p - old_kw * old_p) * (dur / 3600.0)

        d_floor_cny += (
            new_floor_marginal * ref.mean_tariffs[new_reg]
            - old_floor_marginal * ref.mean_tariffs[old_reg]
        ) * (dur / 3600.0)

        if snap.waits[op] > 1e-9 and est_new_wait < snap.waits[op]:
            gls_om = pen.get(("mach", old_m, 0))
            if gls_om > 0:
                d_gls_mach -= float(gls_om) * ((snap.waits[op] - est_new_wait) / max(dur, 1.0))

    d_soft_peak, d_demand, d_gls_win = _estimate_win_and_peak_deltas(snap, win_deltas)

    # Exact donor disagreement delta
    d_donor = 0.0
    if ref.donor_ms is not None and u in ref.donor_diff_set and w.w_donor > 0.0:
        was_diff = old_ms[op_p] != ref.donor_ms[op_p] or old_ms[op_d] != ref.donor_ms[op_d]
        now_diff = new_ms[op_p] != ref.donor_ms[op_p] or new_ms[op_d] != ref.donor_ms[op_d]
        if was_diff != now_diff:
            gu = snap.field.gamma_jobs[u] if u < len(snap.field.gamma_jobs) else 1.0
            d_donor = (gu / ref.donor_denom) if now_diff else -(gu / ref.donor_denom)

    new_tch = _aug_tch(
        ev.flow + d_flow,
        ev.bill + d_tou + d_demand,
        snap.context.weight,
        ref,
        snap.config.aug_tch_rho,
    )
    return (
        (new_tch - snap.base_tch)
        + w.w_peak * d_soft_peak
        + w.w_tou * (d_tou / ref.bill_scale)
        + w.w_kv * (d_kv / ref.span_f)
        + w.w_floor * (d_floor_cny / ref.bill_scale)
        + w.w_donor * d_donor
        + w.eta_gls * (d_gls_win + d_gls_mach + d_gls_kv)
    )


def update_gls_penalties(snap: _StepSnapshot) -> tuple[str, int, int] | None:
    """Apply classical GLS utility update ``argmax u_k / (1 + p_k)`` on stall."""
    if snap.field.weights.eta_gls <= 0.0:
        return None
    active = _active_gls_features(
        snap.problem, snap.candidate, snap.ref, snap.config, snap.mach_wait
    )
    if not active:
        return None
    best_feat: tuple[str, int, int] | None = None
    best_ratio = -1.0
    for feat, utility in active.items():
        ratio = utility / (1.0 + snap.penalties.get(feat))
        if ratio > best_ratio:
            best_ratio = ratio
            best_feat = feat
    if best_feat is not None:
        snap.penalties.bump(best_feat)
    return best_feat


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
) -> NPGLSTrajectoryResult:
    """Execute one pure-atomic N-PGLS trajectory with exact ground-truth verification."""
    cfg = config or NPGLSConfig()
    timer = time.perf_counter
    t0 = timer()
    field = model.score_root(problem, context, progress=progress, lp_window_duals=lp_window_duals)
    model_s = timer() - t0

    ref = _build_trajectory_ref(problem, current, frame, context, field)
    penalties = GLSPenalties()
    seen_genotypes: set[Genotype] = {current.genotype}
    archive = gateway.archive
    before_ids = {id(m) for m in archive.members}
    hv_before = frame.hv([m.evaluation.objectives for m in archive.members])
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
    had_plateau_step = False
    step_logs: list[NPGLSStepTelemetry] = []
    stopped_reason = "completed"
    shuf_ai = model.mode == "shuf_ai"

    for step in range(cfg.steps):
        if deadline is not None and deadline():
            stopped_reason = "deadline"
            break

        tg0 = timer()
        snap = _build_step_snapshot(problem, current, context, field, penalties, ref, cfg)
        focus = select_focus_jobs(snap, cfg.focus_jobs, rng=rng, shuffle_scores=shuf_ai)
        all_moves = generate_atomic_moves(snap, focus, rng)
        candidates = [mv for mv in all_moves if mv.genotype not in seen_genotypes]
        gen_s += timer() - tg0

        if not candidates:
            bumped = update_gls_penalties(snap)
            stalls += 1
            step_logs.append(
                NPGLSStepTelemetry(
                    step=step,
                    moves_generated=0,
                    moves_evaluated=0,
                    best_est_delta=0.0,
                    accepted=False,
                    accepted_kind=None,
                    potential_before=exact_augmented_potential(
                        problem, current, frame, context, field, penalties, cfg, ref=ref
                    ),
                    potential_after=exact_augmented_potential(
                        problem, current, frame, context, field, penalties, cfg, ref=ref
                    ),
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
        scored = [(estimate_move_delta(snap, mv), idx, mv) for idx, mv in enumerate(candidates)]
        if shuf_ai:
            rng.shuffle(scored)
        else:
            scored.sort(key=lambda item: (item[0], item[1]))
        chosen = scored[: cfg.eval_budget]
        best_est = chosen[0][0]
        screen_s += timer() - ts0

        cur_pot = exact_augmented_potential(
            problem, current, frame, context, field, penalties, cfg, ref=ref
        )
        step_before_ids = {id(m) for m in archive.members}
        best_child: Candidate | None = None
        best_kind: str | None = None
        best_pot = cur_pot
        evals_this_step = 0

        for _, _, mv in chosen:
            if deadline is not None and deadline():
                stopped_reason = "deadline"
                break
            seen_genotypes.add(mv.genotype)
            te0 = timer()
            try:
                child = gateway.evaluate(mv.genotype, origin=f"LSV2:NPGLS_{mv.kind}")
            except (EvaluationCapReached, CommitDeadlineReached):
                exact_s += timer() - te0
                stopped_reason = "budget"
                break
            exact_s += timer() - te0
            exact_evals += 1
            evals_this_step += 1
            if not child.evaluation.feasible:
                continue
            child_pot = exact_augmented_potential(
                problem, child, frame, context, field, penalties, cfg, ref=ref
            )
            if child_pot < best_pot - 1e-12:
                best_pot = child_pot
                best_child = child
                best_kind = mv.kind

        step_entrants = sum(1 for m in archive.members if id(m) not in step_before_ids)

        if best_child is not None and best_kind is not None:
            bill_delta = best_child.evaluation.bill - current.evaluation.bill
            flow_delta = best_child.evaluation.flow - current.evaluation.flow
            if bill_delta >= -1e-9 and flow_delta >= -1e-9:
                plateau_steps += 1
                had_plateau_step = True
            current = best_child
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
            pot_after = exact_augmented_potential(
                problem, current, frame, context, field, penalties, cfg, ref=ref
            )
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
    hv_after = frame.hv([m.evaluation.objectives for m in archive.members])
    hv_gain = max(0.0, hv_after - hv_before)
    bill_gain = root_bill - current.evaluation.bill
    flow_gain = root_flow - current.evaluation.flow
    plateau_escapes = (
        1
        if (had_plateau_step and (bill_gain > 1e-9 or flow_gain > 1e-9 or hv_gain > 1e-12))
        else 0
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
    )


__all__ = [
    "AtomicMove",
    "GLSPenalties",
    "MOVE_KINDS",
    "NPGLSConfig",
    "NPGLSStepTelemetry",
    "NPGLSTrajectoryResult",
    "WINDOW_SECONDS",
    "estimate_move_delta",
    "exact_augmented_potential",
    "generate_atomic_moves",
    "run_npgls_trajectory",
    "select_focus_jobs",
    "update_gls_penalties",
]
