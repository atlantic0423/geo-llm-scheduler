"""Lightweight CPU potential-field parameterizer and immutable problem cache for N-PGLS.

Supports three clean evaluation modes for controlled ablations:
- ``phys_only`` (Phase 0): deterministic preference-conditioned physical weights;
- ``learned`` (Phase 1+): pure-Python MLP / bilinear network weights trained via
  Traj-BOPO on public ``dev_30`` trajectories (zero PyTorch/GPU runtime tax);
- ``shuf_ai`` (anti-spurious ablation): runs the identical scoring math and then
  permutes candidate move scores with an explicit RNG.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.lsv2.b_diff_selector import LSContext

MODEL_MODES = ("phys_only", "learned", "shuf_ai", "tch_random")
CTX_DIM = 10
MOVE_FEAT_DIM = 16
SCREEN_PHYS_DIM = 12
WEIGHT_LOG_BOUND = 1.2
SCREEN_RESID_BOUND = 0.50
SCREEN_KIND_BOUND = 0.04
SCREEN_CHANNEL_BOUNDS: tuple[float, ...] = (SCREEN_RESID_BOUND,) * SCREEN_PHYS_DIM + (
    SCREEN_KIND_BOUND,
) * (MOVE_FEAT_DIM - SCREEN_PHYS_DIM)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


@dataclass(slots=True)
class ProblemCache:
    """Read-only flattened constants for one immutable ``ProblemInstance``.

    Eliminates repeated per-step ``problem.profile()``, ``problem.floor_kw()``,
    ``problem.load_kw()``, ``problem.eligible()``, and linear tariff lookups.
    """

    problem: ProblemInstance
    n_jobs: int
    n_ops: int
    n_mach: int
    n_regions: int
    op_dur: tuple[float, ...]
    op_comp: tuple[float, ...]
    op_vram: tuple[float, ...]
    job_kv: tuple[float, ...]
    job_span: tuple[float, ...]
    job_comp_mean: tuple[float, ...]
    max_dur: float
    max_kv: float
    max_floor: float
    mach_region: tuple[int, ...]
    mach_vram: tuple[float, ...]
    mach_floor: tuple[float, ...]
    mach_dyn_p: tuple[float, ...]
    mach_dyn_d: tuple[float, ...]
    reg_dem_rate: tuple[float, ...]
    reg_dem_norm: tuple[float, ...]
    reg_idle_kw: tuple[float, ...]
    mean_tariffs: tuple[float, ...]
    tariff_starts: tuple[tuple[float, ...], ...]
    tariff_prices: tuple[tuple[float, ...], ...]
    eligible_by_op_reg: dict[tuple[int, int], tuple[int, ...]]
    common_by_job_reg: dict[tuple[int, int], tuple[int, ...]]

    def load_kw(self, op: int, machine: int) -> float:
        """O(1) exact marginal dynamic load power matching ``ProblemInstance.load_kw``."""
        dyn = self.mach_dyn_d[machine] if (op & 1) else self.mach_dyn_p[machine]
        return dyn * self.op_comp[op]

    def tariff_at(self, region: int, t: float) -> float:
        """O(log T) tariff price lookup matching ``Region.tariffs``."""
        starts = self.tariff_starts[region]
        prices = self.tariff_prices[region]
        if not prices:
            return 0.0
        idx = bisect_right(starts, t) - 1
        if idx < 0:
            return prices[0]
        return prices[idx] if idx < len(prices) else prices[-1]

    def eligible(self, op: int, region: int) -> tuple[int, ...]:
        """Cached eligible servers for ``(op, region)``."""
        key = (op, region)
        cached = self.eligible_by_op_reg.get(key)
        if cached is None:
            cached = self.problem.eligible(op, region=region)
            self.eligible_by_op_reg[key] = cached
        return cached

    def common_eligible(self, job: int, region: int) -> tuple[int, ...]:
        """Cached servers in ``region`` eligible for both Prefill and Decode of ``job``."""
        key = (job, region)
        cached = self.common_by_job_reg.get(key)
        if cached is None:
            ep = self.eligible(2 * job, region)
            ed_set = set(self.eligible(2 * job + 1, region))
            cached = tuple(m for m in ep if m in ed_set)
            self.common_by_job_reg[key] = cached
        return cached


_PROBLEM_CACHE: OrderedDict[int, ProblemCache] = OrderedDict()
_PROBLEM_CACHE_LIMIT = 32


def get_problem_cache(problem: ProblemInstance) -> ProblemCache:
    """Return a bounded cached ``ProblemCache`` verified by object identity."""
    pid = id(problem)
    entry = _PROBLEM_CACHE.get(pid)
    if entry is not None and entry.problem is problem:
        _PROBLEM_CACHE.move_to_end(pid)
        return entry

    jobs = problem.jobs
    n_jobs = len(jobs)
    n_ops = 2 * n_jobs
    n_mach = len(problem.instances)
    n_regions = len(problem.regions)

    op_dur: list[float] = []
    op_comp: list[float] = []
    op_vram: list[float] = []
    job_kv: list[float] = []
    job_span: list[float] = []
    job_comp_mean: list[float] = []
    for j in jobs:
        p, d = j.prefill, j.decode
        op_dur.append(p.duration)
        op_dur.append(d.duration)
        op_comp.append(p.compute)
        op_comp.append(d.compute)
        op_vram.append(p.vram)
        op_vram.append(d.vram)
        job_kv.append(j.kv_delay)
        span = p.duration + d.duration
        job_span.append(span if span > 1e-6 else 1e-6)
        job_comp_mean.append(0.5 * (p.compute + d.compute))

    max_dur = max(job_span, default=1.0) or 1.0
    max_kv = max(job_kv, default=1.0) or 1.0

    pm = problem.power_model
    dyn_scale = 0.0 if pm.legacy else (1.0 - pm.beta)
    mach_region = tuple(s.region for s in problem.instances)
    mach_vram = tuple(s.vram for s in problem.instances)
    mach_floor = tuple(problem.floor_kw(m) for m in range(n_mach))
    mach_dyn_p = tuple(
        dyn_scale * (s.active_kw - s.idle_kw) * pm.kappa_prefill for s in problem.instances
    )
    mach_dyn_d = tuple(
        dyn_scale * (s.active_kw - s.idle_kw) * pm.kappa_decode for s in problem.instances
    )
    max_floor = max(mach_floor, default=1.0) or 1.0

    reg_dem_rate = tuple(r.demand_rate for r in problem.regions)
    max_dem = max(reg_dem_rate, default=1.0) or 1.0
    reg_dem_norm = tuple(dr / max_dem for dr in reg_dem_rate)
    reg_idle_acc = [0.0] * n_regions
    for s in problem.instances:
        reg_idle_acc[s.region] += s.idle_kw
    reg_idle_kw = tuple(reg_idle_acc)

    mean_tariffs: list[float] = []
    tariff_starts: list[tuple[float, ...]] = []
    tariff_prices: list[tuple[float, ...]] = []
    for r in problem.regions:
        ts = r.tariffs
        tariff_starts.append(tuple(seg.start for seg in ts))
        tariff_prices.append(tuple(seg.price for seg in ts))
        tot_d = 0.0
        weighted = 0.0
        for seg in ts:
            d_seg = seg.end - seg.start
            if d_seg > 0.0:
                tot_d += d_seg
                weighted += d_seg * seg.price
        mean_tariffs.append((weighted / tot_d) if tot_d > 0.0 else (ts[0].price if ts else 0.0))

    cache = ProblemCache(
        problem=problem,
        n_jobs=n_jobs,
        n_ops=n_ops,
        n_mach=n_mach,
        n_regions=n_regions,
        op_dur=tuple(op_dur),
        op_comp=tuple(op_comp),
        op_vram=tuple(op_vram),
        job_kv=tuple(job_kv),
        job_span=tuple(job_span),
        job_comp_mean=tuple(job_comp_mean),
        max_dur=max_dur,
        max_kv=max_kv,
        max_floor=max_floor,
        mach_region=mach_region,
        mach_vram=mach_vram,
        mach_floor=mach_floor,
        mach_dyn_p=mach_dyn_p,
        mach_dyn_d=mach_dyn_d,
        reg_dem_rate=reg_dem_rate,
        reg_dem_norm=reg_dem_norm,
        reg_idle_kw=reg_idle_kw,
        mean_tariffs=tuple(mean_tariffs),
        tariff_starts=tuple(tariff_starts),
        tariff_prices=tuple(tariff_prices),
        eligible_by_op_reg={},
        common_by_job_reg={},
    )
    _PROBLEM_CACHE[pid] = cache
    if len(_PROBLEM_CACHE) > _PROBLEM_CACHE_LIMIT:
        _PROBLEM_CACHE.popitem(last=False)
    return cache


@dataclass(frozen=True, slots=True)
class PotentialWeights:
    """Non-negative augmented potential weights for one N-PGLS trajectory."""

    w_peak: float
    w_tou: float
    w_kv: float
    w_floor: float
    w_donor: float
    eta_gls: float


@dataclass(frozen=True, slots=True)
class PotentialField:
    """Root-conditioned augmented potential weights, window weights, and job saliences."""

    weights: PotentialWeights
    alpha_windows: tuple[tuple[float, ...], ...]
    gamma_jobs: tuple[float, ...]
    screen_weights: tuple[float, ...] = ()


@dataclass(frozen=True)
class LearnedWeights:
    """Serializable pure-Python weights for the tiny Traj-BOPO residual hypernetwork.

    Parameterized as a bounded residual around the Phase 0 physical baseline so
    zero weights reproduce ``phys_only`` identically and never diverge on unseen
    families or OOD topologies:
    - Context MLP: ``10 -> h -> 6`` (bounded log-multipliers on ``PotentialWeights``)
    - Context-to-move screening head: ``h -> 16`` (computed once at the trajectory root)
    - Job bilinear head: ``wa (h_j x 8)`` and ``wb (h_j x 10)``
    - Window linear head: ``v_win (4,)`` + ``b_win``
    """

    w1: tuple[tuple[float, ...], ...]
    b1: tuple[float, ...]
    w2: tuple[tuple[float, ...], ...]
    b2: tuple[float, ...]
    wa: tuple[tuple[float, ...], ...]
    wb: tuple[tuple[float, ...], ...]
    v_win: tuple[float, float, float, float]
    b_win: float
    w_scr: tuple[tuple[float, ...], ...] = ()
    b_scr: tuple[float, ...] = ()
    residual_mode: bool = True

    @classmethod
    def zeros(cls, hidden: int = 16, job_hidden: int = 4) -> LearnedWeights:
        """Create zero-initialized residual weights (exact ``phys_only`` equivalence)."""
        return cls(
            w1=tuple(tuple(0.0 for _ in range(CTX_DIM)) for _ in range(hidden)),
            b1=tuple(0.0 for _ in range(hidden)),
            w2=tuple(tuple(0.0 for _ in range(hidden)) for _ in range(6)),
            b2=tuple(0.0 for _ in range(6)),
            wa=tuple(tuple(0.0 for _ in range(8)) for _ in range(job_hidden)),
            wb=tuple(tuple(0.0 for _ in range(CTX_DIM)) for _ in range(job_hidden)),
            v_win=(0.0, 0.0, 0.0, 0.0),
            b_win=0.0,
            w_scr=tuple(tuple(0.0 for _ in range(hidden)) for _ in range(MOVE_FEAT_DIM)),
            b_scr=tuple(0.0 for _ in range(MOVE_FEAT_DIM)),
            residual_mode=True,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize weights to JSON-compatible dict."""
        return {
            "w1": [list(row) for row in self.w1],
            "b1": list(self.b1),
            "w2": [list(row) for row in self.w2],
            "b2": list(self.b2),
            "wa": [list(row) for row in self.wa],
            "wb": [list(row) for row in self.wb],
            "v_win": list(self.v_win),
            "b_win": float(self.b_win),
            "w_scr": [list(row) for row in self.w_scr],
            "b_scr": list(self.b_scr),
            "residual_mode": bool(self.residual_mode),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LearnedWeights:
        """Load weights from a JSON-compatible dict."""
        v_raw = payload["v_win"]
        if len(v_raw) != 4:
            raise ValueError("v_win must have length 4")
        w_scr_raw = payload.get("w_scr", [])
        b_scr_raw = payload.get("b_scr", [])
        return cls(
            w1=tuple(tuple(float(x) for x in row) for row in payload["w1"]),
            b1=tuple(float(x) for x in payload["b1"]),
            w2=tuple(tuple(float(x) for x in row) for row in payload["w2"]),
            b2=tuple(float(x) for x in payload["b2"]),
            wa=tuple(tuple(float(x) for x in row) for row in payload["wa"]),
            wb=tuple(tuple(float(x) for x in row) for row in payload["wb"]),
            v_win=(float(v_raw[0]), float(v_raw[1]), float(v_raw[2]), float(v_raw[3])),
            b_win=float(payload["b_win"]),
            w_scr=tuple(tuple(float(x) for x in row) for row in w_scr_raw),
            b_scr=tuple(float(x) for x in b_scr_raw),
            residual_mode=bool(payload.get("residual_mode", True)),
        )


def _extract_context_vector(
    pc: ProblemCache, context: LSContext, progress: float
) -> tuple[float, ...]:
    """Build the 10-dim dimensionless root context feature vector z_ctx."""
    cand = context.seed_candidate
    lam_f, lam_b = context.weight
    r_cliff = 1.0 if context.regime == "CLIFF" else 0.0
    r_lock = 1.0 if context.regime == "PEAK_LOCK" else 0.0
    r_kv = 1.0 if context.regime == "KV_TAIL" else 0.0
    flow = cand.evaluation.flow
    ms = cand.genotype.ms
    kv_total = 0.0
    job_kv = pc.job_kv
    for u in range(pc.n_jobs):
        kv = job_kv[u]
        if kv > 0.0 and ms[2 * u] != ms[2 * u + 1]:
            kv_total += kv
    kv_share = (kv_total / flow) if (math.isfinite(flow) and flow > 0.0) else 0.0
    bill = cand.evaluation.bill
    dem_share = (
        (sum(cand.evaluation.demand) / bill) if (math.isfinite(bill) and bill > 0.0) else 0.0
    )
    waits = cand.schedule.resource_wait
    wait_ratio = (sum(waits) / flow) if (waits and math.isfinite(flow) and flow > 0.0) else 0.0
    return (
        lam_f,
        lam_b,
        r_cliff,
        r_lock,
        r_kv,
        min(context.tie_saturation, 5.0) / 5.0,
        min(kv_share, 1.0),
        min(dem_share, 1.0),
        min(wait_ratio, 1.0),
        min(1.0, max(0.0, progress)),
    )


def _extract_job_features(pc: ProblemCache, context: LSContext) -> list[tuple[float, ...]]:
    """Build 8-dim dimensionless per-job feature vectors using flattened ``ProblemCache``."""
    cand = context.seed_candidate
    ms = cand.genotype.ms
    starts = cand.schedule.starts
    waits = cand.schedule.resource_wait
    has_waits = len(waits) == pc.n_ops
    windows = cand.evaluation.windows
    diff_set = set(context.donor_diff_jobs)

    reg_peaks = [max(avgs, default=0.0) for avgs in windows]
    inv_max_dur = 1.0 / pc.max_dur
    inv_max_kv = 1.0 / pc.max_kv
    inv_max_floor = 1.0 / pc.max_floor
    mach_region = pc.mach_region
    mach_floor = pc.mach_floor
    job_kv = pc.job_kv
    job_span = pc.job_span
    job_comp_mean = pc.job_comp_mean

    mach_counts = [0] * pc.n_mach
    for m in ms:
        mach_counts[m] += 1
    mach_fl_per_op = [
        (mach_floor[m] * inv_max_floor) / (mach_counts[m] if mach_counts[m] > 0 else 1)
        for m in range(pc.n_mach)
    ]

    feats: list[tuple[float, ...]] = []
    for u in range(pc.n_jobs):
        op_p = 2 * u
        op_d = op_p + 1
        mp = ms[op_p]
        md = ms[op_d]
        reg = mach_region[mp]
        if has_waits:
            wt = (waits[op_p] + waits[op_d]) / job_span[u]
            wait_norm = 1.0 if wt >= 2.0 else (0.5 * wt)
        else:
            wait_norm = 0.0
        kv = job_kv[u]
        kv_active = (kv * inv_max_kv) if (mp != md and kv > 0.0) else 0.0

        peak = reg_peaks[reg] if reg < len(reg_peaks) else 0.0
        p_near = 0.0
        d_near = 0.0
        if peak > 0.0:
            avgs = windows[reg]
            n_w = len(avgs)
            if n_w:
                inv_pk = 1.0 / peak
                wp = int(starts[op_p] // 900.0)
                if wp >= n_w:
                    wp = n_w - 1
                elif wp < 0:
                    wp = 0
                wd = int(starts[op_d] // 900.0)
                if wd >= n_w:
                    wd = n_w - 1
                elif wd < 0:
                    wd = 0
                rp = avgs[wp] * inv_pk - 0.85
                if rp > 0.0:
                    p_near = rp / 0.15
                rd = avgs[wd] * inv_pk - 0.85
                if rd > 0.0:
                    d_near = rd / 0.15

        sparse_floor = 0.5 * (mach_fl_per_op[mp] + mach_fl_per_op[md])
        in_donor = 1.0 if u in diff_set else 0.0
        feats.append(
            (
                wait_norm,
                kv_active,
                p_near,
                d_near,
                sparse_floor,
                in_donor,
                job_span[u] * inv_max_dur,
                job_comp_mean[u],
            )
        )
    return feats


class NPGLSModel:
    """Preference- & donor-conditioned potential parameterizer."""

    def __init__(
        self,
        mode: str = "phys_only",
        learned: LearnedWeights | None = None,
        use_gls: bool = True,
        lp_dual_gain: float = 0.25,
    ) -> None:
        if mode not in MODEL_MODES:
            raise ValueError(f"Unknown N-PGLS model mode: {mode}")
        if mode == "learned" and learned is None:
            raise ValueError("mode='learned' requires explicit LearnedWeights")
        self.mode = mode
        self.learned = learned
        self.use_gls = use_gls
        self.lp_dual_gain = lp_dual_gain

    @classmethod
    def default_physical(cls, *, use_gls: bool = True, mode: str = "phys_only") -> NPGLSModel:
        """Construct the zero-learning Phase 0 physical baseline or random control."""
        if mode not in ("phys_only", "shuf_ai", "tch_random"):
            raise ValueError(
                "default_physical only supports 'phys_only', 'shuf_ai', or 'tch_random'"
            )
        return cls(mode=mode, learned=None, use_gls=use_gls)

    def score_root(
        self,
        problem: ProblemInstance,
        context: LSContext,
        progress: float = 0.5,
        lp_window_duals: tuple[tuple[float, ...], ...] | None = None,
    ) -> PotentialField:
        """Compute trajectory-level augmented potential weights and local saliences."""
        pc = get_problem_cache(problem)
        windows = context.seed_candidate.evaluation.windows
        if self.mode == "tch_random":
            zero_weights = PotentialWeights(
                w_peak=0.0,
                w_tou=0.0,
                w_kv=0.0,
                w_floor=0.0,
                w_donor=0.0,
                eta_gls=0.0,
            )
            alpha_zero = tuple(tuple(0.0 for _ in row) for row in windows)
            gamma_zero = (0.0,) * pc.n_jobs
            return PotentialField(
                weights=zero_weights,
                alpha_windows=alpha_zero,
                gamma_jobs=gamma_zero,
                screen_weights=(),
            )
        lam_f, lam_b = context.weight

        screen_weights: tuple[float, ...] = ()
        if (self.mode == "learned" or (self.mode == "shuf_ai" and self.learned is not None)) and (
            self.learned is not None
        ):
            phys_w, phys_a, phys_g = self._forward_physical(pc, context, windows, lam_f, lam_b)
            z_ctx = _extract_context_vector(pc, context, progress)
            weights, alpha_wins, gamma_jobs, screen_weights = self._forward_learned(
                pc, windows, z_ctx, context, lam_b, phys_w, phys_a, phys_g
            )
        else:
            weights, alpha_wins, gamma_jobs = self._forward_physical(
                pc, context, windows, lam_f, lam_b
            )

        if not self.use_gls:
            weights = PotentialWeights(
                w_peak=weights.w_peak,
                w_tou=weights.w_tou,
                w_kv=weights.w_kv,
                w_floor=weights.w_floor,
                w_donor=weights.w_donor,
                eta_gls=0.0,
            )

        if lp_window_duals is not None and self.lp_dual_gain > 0.0:
            calibrated = []
            gain = self.lp_dual_gain
            for r, row in enumerate(alpha_wins):
                duals_r = lp_window_duals[r] if r < len(lp_window_duals) else ()
                n_d = len(duals_r)
                calibrated.append(
                    tuple(a + gain * (duals_r[w] if w < n_d else 0.0) for w, a in enumerate(row))
                )
            alpha_wins = tuple(calibrated)

        return PotentialField(
            weights=weights,
            alpha_windows=alpha_wins,
            gamma_jobs=gamma_jobs,
            screen_weights=screen_weights,
        )

    def _forward_physical(
        self,
        pc: ProblemCache,
        context: LSContext,
        windows: tuple[tuple[float, ...], ...],
        lam_f: float,
        lam_b: float,
    ) -> tuple[PotentialWeights, tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Fast flattened physical baseline weights (Phase 0 PHYS-ONLY)."""
        is_kv = 1.0 if context.regime == "KV_TAIL" else 0.0
        is_cliff = 1.0 if (context.regime == "CLIFF" and context.donor_diff_jobs) else 0.0
        has_donor = 1.0 if context.donor_diff_jobs else 0.0

        weights = PotentialWeights(
            w_peak=0.95 * lam_b,
            w_tou=0.35 * lam_b,
            w_kv=0.45 * lam_f + 0.45 * lam_f * is_kv,
            w_floor=0.25 * lam_b,
            w_donor=(0.04 + 0.04 * is_cliff) * has_donor,
            eta_gls=0.08,
        )

        alpha_rows: list[tuple[float, ...]] = []
        reg_dem_norm = pc.reg_dem_norm
        reg_peaks: list[float] = []
        for r, avgs in enumerate(windows):
            peak = max(avgs, default=0.0)
            reg_peaks.append(peak)
            dem_norm = reg_dem_norm[r]
            if peak <= 0.0:
                alpha_rows.append(tuple(0.0 for _ in avgs))
            else:
                half_dn = 0.5 * dem_norm
                scale_p = half_dn / peak
                alpha_rows.append(tuple(half_dn + scale_p * p for p in avgs))

        # Direct single-pass gamma computation avoiding intermediate 8-tuple allocations
        cand = context.seed_candidate
        ms = cand.genotype.ms
        starts = cand.schedule.starts
        waits = cand.schedule.resource_wait
        has_waits = len(waits) == pc.n_ops
        diff_set = set(context.donor_diff_jobs)
        inv_max_kv = 1.0 / pc.max_kv
        inv_max_floor = 1.0 / pc.max_floor
        mach_region = pc.mach_region
        mach_floor = pc.mach_floor
        job_kv = pc.job_kv
        job_span = pc.job_span

        mach_counts = [0] * pc.n_mach
        for m in ms:
            mach_counts[m] += 1
        mach_fl_per_op = [
            (mach_floor[m] * inv_max_floor) / (mach_counts[m] if mach_counts[m] > 0 else 1)
            for m in range(pc.n_mach)
        ]

        gammas: list[float] = []
        c_wt = 1.2 * lam_f
        c_kv = 1.5 * lam_f
        c_pk = 1.3 * lam_b
        c_fl = 0.3 * lam_b  # 0.6 * 0.5
        for u in range(pc.n_jobs):
            op_p = 2 * u
            op_d = op_p + 1
            mp = ms[op_p]
            md = ms[op_d]
            if has_waits:
                wt = (waits[op_p] + waits[op_d]) / job_span[u]
                wait_n = 1.0 if wt >= 2.0 else (0.5 * wt)
            else:
                wait_n = 0.0
            kv = job_kv[u]
            kv_a = (kv * inv_max_kv) if (mp != md and kv > 0.0) else 0.0

            reg = mach_region[mp]
            peak = reg_peaks[reg] if reg < len(reg_peaks) else 0.0
            near = 0.0
            if peak > 0.0:
                avgs = windows[reg]
                n_w = len(avgs)
                if n_w:
                    wp = int(starts[op_p] // 900.0)
                    if wp >= n_w:
                        wp = n_w - 1
                    elif wp < 0:
                        wp = 0
                    wd = int(starts[op_d] // 900.0)
                    if wd >= n_w:
                        wd = n_w - 1
                    elif wd < 0:
                        wd = 0
                    pmax = avgs[wp] if avgs[wp] >= avgs[wd] else avgs[wd]
                    exc = pmax / peak - 0.85
                    if exc > 0.0:
                        near = exc / 0.15

            raw = (
                c_wt * wait_n
                + c_kv * kv_a
                + c_pk * near
                + c_fl * (mach_fl_per_op[mp] + mach_fl_per_op[md])
                + (0.7 if u in diff_set else 0.0)
            )
            gammas.append(_sigmoid(2.0 * raw - 0.5))

        return weights, tuple(alpha_rows), tuple(gammas)

    def _forward_learned(
        self,
        pc: ProblemCache,
        windows: tuple[tuple[float, ...], ...],
        z_ctx: tuple[float, ...],
        context: LSContext,
        lam_b: float,
        phys_w: PotentialWeights,
        phys_a: tuple[tuple[float, ...], ...],
        phys_g: tuple[float, ...],
    ) -> tuple[
        PotentialWeights,
        tuple[tuple[float, ...], ...],
        tuple[float, ...],
        tuple[float, ...],
    ]:
        """Pure-Python inference through serialized Traj-BOPO weights."""
        lw = self.learned
        assert lw is not None
        hidden = [_silu(sum(w * x for w, x in zip(row, z_ctx)) + b) for row, b in zip(lw.w1, lw.b1)]
        raw_w = [sum(w * h for w, h in zip(row, hidden)) + b for row, b in zip(lw.w2, lw.b2)]

        if lw.residual_mode:
            mults = [math.exp(WEIGHT_LOG_BOUND * math.tanh(v)) for v in raw_w]
            weights = PotentialWeights(
                w_peak=phys_w.w_peak * mults[0],
                w_tou=phys_w.w_tou * mults[1],
                w_kv=phys_w.w_kv * mults[2],
                w_floor=phys_w.w_floor * mults[3],
                w_donor=phys_w.w_donor * mults[4],
                eta_gls=phys_w.eta_gls * mults[5],
            )
        else:
            outs = [_softplus(v) for v in raw_w]
            weights = PotentialWeights(
                w_peak=outs[0],
                w_tou=outs[1],
                w_kv=outs[2],
                w_floor=outs[3],
                w_donor=outs[4],
                eta_gls=outs[5],
            )

        screen_weights: tuple[float, ...] = ()
        if lw.w_scr and lw.b_scr:
            if lw.residual_mode:
                screen_weights = tuple(
                    bound * math.tanh(sum(w * h for w, h in zip(row, hidden)) + b)
                    for row, b, bound in zip(lw.w_scr, lw.b_scr, SCREEN_CHANNEL_BOUNDS)
                )
            else:
                screen_weights = tuple(
                    sum(w * h for w, h in zip(row, hidden)) + b
                    for row, b in zip(lw.w_scr, lw.b_scr)
                )

        # Skip job bilinear forward if wa/wb are all zero in residual mode (0 extra us)
        ctx_proj = [sum(w * x for w, x in zip(row, z_ctx)) for row in lw.wb]
        has_job_delta = any(cp != 0.0 for cp in ctx_proj)
        if lw.residual_mode and not has_job_delta:
            gammas = phys_g
        else:
            job_feats = _extract_job_features(pc, context)
            if lw.residual_mode:
                gammas_list: list[float] = []
                for g_p, jf in zip(phys_g, job_feats):
                    delta = sum(
                        (sum(w * f for w, f in zip(row, jf))) * cp
                        for row, cp in zip(lw.wa, ctx_proj)
                    )
                    g_clamped = min(1.0 - 1e-6, max(1e-6, g_p))
                    logit_p = math.log(g_clamped / (1.0 - g_clamped))
                    gammas_list.append(_sigmoid(logit_p + delta))
                gammas = tuple(gammas_list)
            else:
                gammas = tuple(
                    _sigmoid(
                        sum(
                            (sum(w * f for w, f in zip(row, jf))) * cp
                            for row, cp in zip(lw.wa, ctx_proj)
                        )
                    )
                    for jf in job_feats
                )

        v0, v1, v2, v3 = lw.v_win
        has_win_delta = (
            (v0 != 0.0) or (v1 != 0.0) or (v2 != 0.0) or (v3 != 0.0) or (lw.b_win != 0.0)
        )
        if lw.residual_mode and not has_win_delta:
            alpha_wins = phys_a
        else:
            reg_dem_norm = pc.reg_dem_norm
            mean_tariffs = pc.mean_tariffs
            alpha_rows: list[tuple[float, ...]] = []
            for r, avgs in enumerate(windows):
                peak = max(avgs, default=0.0)
                base_score = v1 * reg_dem_norm[r] + v2 * mean_tariffs[r] + v3 * lam_b + lw.b_win
                if lw.residual_mode:
                    phys_row = phys_a[r]
                    if peak <= 0.0:
                        mult = math.exp(0.8 * math.tanh(base_score))
                        alpha_rows.append(tuple(a * mult for a in phys_row))
                    else:
                        inv_pk = v0 / peak
                        alpha_rows.append(
                            tuple(
                                a * math.exp(0.8 * math.tanh(inv_pk * p + base_score))
                                for a, p in zip(phys_row, avgs)
                            )
                        )
                else:
                    if peak <= 0.0:
                        val = _softplus(base_score)
                        alpha_rows.append(tuple(val for _ in avgs))
                    else:
                        inv_pk = v0 / peak
                        alpha_rows.append(tuple(_softplus(inv_pk * p + base_score) for p in avgs))
            alpha_wins = tuple(alpha_rows)

        return weights, alpha_wins, gammas, screen_weights


def extract_context_vector(
    problem: ProblemInstance, context: LSContext, progress: float = 0.5
) -> tuple[float, ...]:
    """Public wrapper returning the 10-dim dimensionless root context vector ``z_ctx``."""
    return _extract_context_vector(get_problem_cache(problem), context, progress)


__all__ = [
    "CTX_DIM",
    "LearnedWeights",
    "MODEL_MODES",
    "MOVE_FEAT_DIM",
    "NPGLSModel",
    "PotentialField",
    "PotentialWeights",
    "ProblemCache",
    "SCREEN_CHANNEL_BOUNDS",
    "SCREEN_KIND_BOUND",
    "SCREEN_PHYS_DIM",
    "SCREEN_RESID_BOUND",
    "WEIGHT_LOG_BOUND",
    "extract_context_vector",
    "get_problem_cache",
]
