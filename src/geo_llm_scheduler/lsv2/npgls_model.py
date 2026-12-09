"""Lightweight CPU potential-field parameterizer for N-PGLS.

Supports three clean evaluation modes for controlled ablations:
- ``phys_only`` (Phase 0): deterministic preference-conditioned physical weights;
- ``learned`` (Phase 1+): pure-Python MLP / bilinear network weights trained via
  Traj-BOPO on public ``dev_30`` trajectories (zero PyTorch/GPU runtime tax);
- ``shuf_ai`` (anti-spurious ablation): runs the identical scoring math and then
  permutes candidate move scores with an explicit RNG.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.lsv2.b_diff_selector import LSContext, kv_delay_share

MODEL_MODES = ("phys_only", "learned", "shuf_ai")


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


@dataclass(frozen=True)
class PotentialWeights:
    """Non-negative augmented potential weights for one N-PGLS trajectory."""

    w_peak: float
    w_tou: float
    w_kv: float
    w_floor: float
    w_donor: float
    eta_gls: float


@dataclass(frozen=True)
class PotentialField:
    """Root-conditioned augmented potential weights, window weights, and job saliences."""

    weights: PotentialWeights
    alpha_windows: tuple[tuple[float, ...], ...]
    gamma_jobs: tuple[float, ...]


@dataclass(frozen=True)
class LearnedWeights:
    """Serializable pure-Python weights for the tiny Traj-BOPO MLP/bilinear head.

    Dimensions:
    - Context MLP: ``10 -> h -> 6`` (producing ``PotentialWeights`` via softplus)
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
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LearnedWeights:
        """Load weights from a JSON-compatible dict."""
        v_raw = payload["v_win"]
        if len(v_raw) != 4:
            raise ValueError("v_win must have length 4")
        return cls(
            w1=tuple(tuple(float(x) for x in row) for row in payload["w1"]),
            b1=tuple(float(x) for x in payload["b1"]),
            w2=tuple(tuple(float(x) for x in row) for row in payload["w2"]),
            b2=tuple(float(x) for x in payload["b2"]),
            wa=tuple(tuple(float(x) for x in row) for row in payload["wa"]),
            wb=tuple(tuple(float(x) for x in row) for row in payload["wb"]),
            v_win=(float(v_raw[0]), float(v_raw[1]), float(v_raw[2]), float(v_raw[3])),
            b_win=float(payload["b_win"]),
        )


def _extract_context_vector(
    problem: ProblemInstance, context: LSContext, progress: float
) -> tuple[float, ...]:
    """Build the 10-dim dimensionless root context feature vector z_ctx."""
    cand = context.seed_candidate
    lam_f, lam_b = context.weight
    r_cliff = 1.0 if context.regime == "CLIFF" else 0.0
    r_lock = 1.0 if context.regime == "PEAK_LOCK" else 0.0
    r_kv = 1.0 if context.regime == "KV_TAIL" else 0.0
    kv_share = kv_delay_share(problem, cand)
    bill = cand.evaluation.bill
    dem_share = (sum(cand.evaluation.demand) / bill) if (math.isfinite(bill) and bill > 0) else 0.0
    waits = cand.schedule.resource_wait
    flow = cand.evaluation.flow
    wait_ratio = (
        (sum(waits) / flow) if (waits and math.isfinite(flow) and flow > 0.0) else 0.0
    )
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


def _extract_job_features(
    problem: ProblemInstance, context: LSContext
) -> list[tuple[float, ...]]:
    """Build 8-dim dimensionless per-job feature vectors from exact root diagnostics."""
    cand = context.seed_candidate
    ms = cand.genotype.ms
    starts = cand.schedule.starts
    waits = cand.schedule.resource_wait
    windows = cand.evaluation.windows
    diff_set = set(context.donor_diff_jobs)

    reg_peaks = [max(avgs, default=0.0) for avgs in windows]
    max_dur = max(
        (j.prefill.duration + j.decode.duration for j in problem.jobs), default=1.0
    ) or 1.0
    max_kv = max((j.kv_delay for j in problem.jobs), default=1.0) or 1.0
    max_floor = max((problem.floor_kw(m) for m in range(len(problem.instances))), default=1.0) or 1.0

    # Machine usage counts (detects sparse machines paying busy floor for 1-2 ops)
    mach_counts = [0] * len(problem.instances)
    for m in ms:
        mach_counts[m] += 1

    feats: list[tuple[float, ...]] = []
    for u, job in enumerate(problem.jobs):
        op_p = 2 * u
        op_d = 2 * u + 1
        mp = ms[op_p]
        md = ms[op_d]
        reg = problem.instances[mp].region
        w_p = waits[op_p] if op_p < len(waits) else 0.0
        w_d = waits[op_d] if op_d < len(waits) else 0.0
        span = max(job.prefill.duration + job.decode.duration, 1e-6)
        wait_norm = min(2.0, (w_p + w_d) / span) / 2.0
        kv_active = (job.kv_delay / max_kv) if (mp != md and job.kv_delay > 0.0) else 0.0

        # Peak-window occupancy indicator for Prefill and Decode
        peak = reg_peaks[reg] if reg < len(reg_peaks) else 0.0
        avgs = windows[reg] if reg < len(windows) else ()
        p_near = 0.0
        d_near = 0.0
        if peak > 0.0 and avgs:
            win_p = min(len(avgs) - 1, max(0, int(starts[op_p] // 900.0)))
            win_d = min(len(avgs) - 1, max(0, int(starts[op_d] // 900.0)))
            p_near = max(0.0, avgs[win_p] / peak - 0.85) / 0.15
            d_near = max(0.0, avgs[win_d] / peak - 0.85) / 0.15

        sparse_floor = (
            (problem.floor_kw(mp) / max_floor) / max(mach_counts[mp], 1)
            + (problem.floor_kw(md) / max_floor) / max(mach_counts[md], 1)
        ) * 0.5
        in_donor = 1.0 if u in diff_set else 0.0
        dur_norm = (job.prefill.duration + job.decode.duration) / max_dur
        comp_norm = 0.5 * (job.prefill.compute + job.decode.compute)
        feats.append(
            (wait_norm, kv_active, p_near, d_near, sparse_floor, in_donor, dur_norm, comp_norm)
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
        """Construct the zero-learning Phase 0 physical baseline (or shuf_ai control)."""
        if mode not in ("phys_only", "shuf_ai"):
            raise ValueError("default_physical only supports 'phys_only' or 'shuf_ai'")
        return cls(mode=mode, learned=None, use_gls=use_gls)

    def score_root(
        self,
        problem: ProblemInstance,
        context: LSContext,
        progress: float = 0.5,
        lp_window_duals: tuple[tuple[float, ...], ...] | None = None,
    ) -> PotentialField:
        """Compute trajectory-level augmented potential weights and local saliences."""
        z_ctx = _extract_context_vector(problem, context, progress)
        job_feats = _extract_job_features(problem, context)
        windows = context.seed_candidate.evaluation.windows
        lam_f, lam_b = context.weight

        if self.mode == "learned" and self.learned is not None:
            weights, alpha_wins, gamma_jobs = self._forward_learned(
                problem, windows, z_ctx, job_feats, lam_b
            )
        else:
            weights, alpha_wins, gamma_jobs = self._forward_physical(
                problem, context, windows, job_feats, lam_f, lam_b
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
            for r, row in enumerate(alpha_wins):
                duals_r = lp_window_duals[r] if r < len(lp_window_duals) else ()
                calibrated.append(
                    tuple(
                        a + self.lp_dual_gain * (duals_r[w] if w < len(duals_r) else 0.0)
                        for w, a in enumerate(row)
                    )
                )
            alpha_wins = tuple(calibrated)

        return PotentialField(
            weights=weights,
            alpha_windows=alpha_wins,
            gamma_jobs=gamma_jobs,
        )

    def _forward_physical(
        self,
        problem: ProblemInstance,
        context: LSContext,
        windows: tuple[tuple[float, ...], ...],
        job_feats: list[tuple[float, ...]],
        lam_f: float,
        lam_b: float,
    ) -> tuple[PotentialWeights, tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Dimensionless physical baseline weights (Phase 0 PHYS-ONLY)."""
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

        max_dem = max((r.demand_rate for r in problem.regions), default=1.0) or 1.0
        alpha_rows: list[tuple[float, ...]] = []
        for r, avgs in enumerate(windows):
            peak = max(avgs, default=0.0)
            dem_norm = problem.regions[r].demand_rate / max_dem
            if peak <= 0.0:
                alpha_rows.append(tuple(0.0 for _ in avgs))
            else:
                alpha_rows.append(
                    tuple(dem_norm * (0.5 + 0.5 * (p / peak)) for p in avgs)
                )

        gammas: list[float] = []
        for wait_n, kv_a, p_near, d_near, sp_fl, in_don, _, _ in job_feats:
            raw = (
                lam_f * (1.2 * wait_n + 1.5 * kv_a)
                + lam_b * (1.3 * max(p_near, d_near) + 0.6 * sp_fl)
                + 0.7 * in_don
            )
            gammas.append(_sigmoid(2.0 * raw - 0.5))

        return weights, tuple(alpha_rows), tuple(gammas)

    def _forward_learned(
        self,
        problem: ProblemInstance,
        windows: tuple[tuple[float, ...], ...],
        z_ctx: tuple[float, ...],
        job_feats: list[tuple[float, ...]],
        lam_b: float,
    ) -> tuple[PotentialWeights, tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Pure-Python inference through serialized Traj-BOPO weights."""
        lw = self.learned
        assert lw is not None
        hidden = [
            _silu(sum(w * x for w, x in zip(row, z_ctx)) + b)
            for row, b in zip(lw.w1, lw.b1)
        ]
        outs = [
            _softplus(sum(w * h for w, h in zip(row, hidden)) + b)
            for row, b in zip(lw.w2, lw.b2)
        ]
        weights = PotentialWeights(
            w_peak=outs[0],
            w_tou=outs[1],
            w_kv=outs[2],
            w_floor=outs[3],
            w_donor=outs[4],
            eta_gls=outs[5],
        )

        ctx_proj = [sum(w * x for w, x in zip(row, z_ctx)) for row in lw.wb]
        gammas = tuple(
            _sigmoid(
                sum(
                    (sum(w * f for w, f in zip(row, jf))) * cp
                    for row, cp in zip(lw.wa, ctx_proj)
                )
            )
            for jf in job_feats
        )

        max_dem = max((r.demand_rate for r in problem.regions), default=1.0) or 1.0
        v0, v1, v2, v3 = lw.v_win
        alpha_rows: list[tuple[float, ...]] = []
        for r, avgs in enumerate(windows):
            peak = max(avgs, default=0.0)
            dem_n = problem.regions[r].demand_rate / max_dem
            mean_price = (
                sum(t.price for t in problem.regions[r].tariffs)
                / max(len(problem.regions[r].tariffs), 1)
            )
            row_vals: list[float] = []
            for p in avgs:
                ratio = (p / peak) if peak > 0.0 else 0.0
                score = v0 * ratio + v1 * dem_n + v2 * mean_price + v3 * lam_b + lw.b_win
                row_vals.append(_softplus(score))
            alpha_rows.append(tuple(row_vals))

        return weights, tuple(alpha_rows), gammas


__all__ = [
    "LearnedWeights",
    "MODEL_MODES",
    "NPGLSModel",
    "PotentialField",
    "PotentialWeights",
]
