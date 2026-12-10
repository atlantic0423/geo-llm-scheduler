"""Pure-NumPy differentiable Traj-BOPO trainer for the N-PGLS potential hypernetwork.

Trains the lightweight residual context hypernetwork (``LearnedWeights``) via
Best-Anchored Trajectory Preference Optimization (Traj-BOPO) using exact
analytical backpropagation and ``scipy.optimize.minimize(..., method="L-BFGS-B")``.
Zero PyTorch or GPU dependencies; 100% deterministic given an explicit RNG seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

from geo_llm_scheduler.lsv2.npgls_model import (
    CTX_DIM,
    MOVE_FEAT_DIM,
    SCREEN_CHANNEL_BOUNDS,
    WEIGHT_LOG_BOUND,
    LearnedWeights,
)

# Indices in the 16-dim move feature vector corresponding to the 6 PotentialWeights:
# (w_peak, w_tou, w_kv, w_floor, w_donor, eta_gls)
POTENTIAL_BASIS_IDXS = (3, 4, 6, 7, 8, 9)
_SCREEN_BOUNDS_VEC = np.asarray(SCREEN_CHANNEL_BOUNDS, dtype=np.float64)


@dataclass(frozen=True)
class TrajBOPOConfig:
    """Explicit hyperparameters for Traj-BOPO L-BFGS-B training."""

    hidden: int = 16
    kappa: float = 12.0
    l2_reg: float = 1e-3
    value_weight_beta: float = 4.0
    max_iter: int = 250
    init_scale: float = 0.05
    seed: int = 29101

    def __post_init__(self) -> None:
        if self.hidden < 2 or self.max_iter < 1:
            raise ValueError("hidden >= 2 and max_iter >= 1 required")
        if self.kappa <= 0.0 or self.l2_reg < 0.0 or self.value_weight_beta < 0.0:
            raise ValueError("Invalid Traj-BOPO optimization hyperparameters")


@dataclass(frozen=True)
class PreferenceBatch:
    """Vectorized Traj-BOPO preference pairs ready for exact analytical backprop.

    Each row ``i`` represents one preference pair ``(m^+, m^-)`` at a decision state
    with context ``z_ctx[i]`` (10-dim) and physical baseline weights ``phys_w[i]`` (6-dim),
    where ``m^+`` has strictly better verified trajectory value than ``m^-`` by ``margin[i]``.
    """

    z_ctx: np.ndarray  # (P, 10)
    phys_w: np.ndarray  # (P, 6)
    phi_pos: np.ndarray  # (P, 16)
    phi_neg: np.ndarray  # (P, 16)
    pair_weight: np.ndarray  # (P,)


def _param_shapes(hidden: int) -> list[tuple[str, tuple[int, ...]]]:
    return [
        ("w1", (hidden, CTX_DIM)),
        ("b1", (hidden,)),
        ("w2", (6, hidden)),
        ("b2", (6,)),
        ("w_scr", (MOVE_FEAT_DIM, hidden)),
        ("b_scr", (MOVE_FEAT_DIM,)),
    ]


def pack_params(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w_scr: np.ndarray,
    b_scr: np.ndarray,
) -> np.ndarray:
    """Flatten trainable arrays into a single float64 parameter vector."""
    return np.concatenate(
        [w1.ravel(), b1.ravel(), w2.ravel(), b2.ravel(), w_scr.ravel(), b_scr.ravel()]
    ).astype(np.float64, copy=False)


def unpack_params(
    theta: np.ndarray, hidden: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack a flat float64 parameter vector into named matrices/biases."""
    out: list[np.ndarray] = []
    offset = 0
    for _, shape in _param_shapes(hidden):
        size = 1
        for dim in shape:
            size *= dim
        out.append(theta[offset : offset + size].reshape(shape))
        offset += size
    return out[0], out[1], out[2], out[3], out[4], out[5]


def params_to_learned_weights(theta: np.ndarray, hidden: int) -> LearnedWeights:
    """Convert trained flat NumPy parameters into pure-Python ``LearnedWeights``."""
    w1, b1, w2, b2, w_scr, b_scr = unpack_params(theta, hidden)
    return LearnedWeights(
        w1=tuple(tuple(float(x) for x in row) for row in w1),
        b1=tuple(float(x) for x in b1),
        w2=tuple(tuple(float(x) for x in row) for row in w2),
        b2=tuple(float(x) for x in b2),
        wa=tuple(tuple(0.0 for _ in range(8)) for _ in range(4)),
        wb=tuple(tuple(0.0 for _ in range(CTX_DIM)) for _ in range(4)),
        v_win=(0.0, 0.0, 0.0, 0.0),
        b_win=0.0,
        w_scr=tuple(tuple(float(x) for x in row) for row in w_scr),
        b_scr=tuple(float(x) for x in b_scr),
        residual_mode=True,
    )


def learned_weights_to_params(lw: LearnedWeights) -> tuple[np.ndarray, int]:
    """Convert ``LearnedWeights`` back into a flat NumPy vector and ``hidden`` size."""
    w1 = np.asarray(lw.w1, dtype=np.float64)
    b1 = np.asarray(lw.b1, dtype=np.float64)
    w2 = np.asarray(lw.w2, dtype=np.float64)
    b2 = np.asarray(lw.b2, dtype=np.float64)
    w_scr = np.asarray(lw.w_scr, dtype=np.float64)
    b_scr = np.asarray(lw.b_scr, dtype=np.float64)
    return pack_params(w1, b1, w2, b2, w_scr, b_scr), int(w1.shape[0])


def squash_move_features(phi: np.ndarray) -> np.ndarray:
    """Smooth bounded ``x / (1 + |x|)`` transform matching ``npgls.estimate_move_delta``."""
    return phi / (1.0 + np.abs(phi))


def score_moves_numpy(
    theta: np.ndarray,
    hidden: int,
    z_ctx: np.ndarray,
    phys_w: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """Exact vectorized forward pass matching ``NPGLSModel`` + ``estimate_move_delta``.

    Supports ``z_ctx`` shape ``(N, 10)``, ``phys_w`` shape ``(N, 6)``, ``phi`` shape ``(N, 16)``.
    Returns scores of shape ``(N,)`` (lower = better move).
    """
    w1, b1, w2, b2, w_scr, b_scr = unpack_params(theta, hidden)
    a1 = z_ctx @ w1.T + b1  # (N, H)
    sig1 = 1.0 / (1.0 + np.exp(-np.clip(a1, -60.0, 60.0)))
    h = a1 * sig1  # SiLU(a1)
    raw_w = h @ w2.T + b2  # (N, 6)
    mults = np.exp(WEIGHT_LOG_BOUND * np.tanh(raw_w))  # (N, 6)
    eff_w = phys_w * mults  # (N, 6)
    basis = phi[:, POTENTIAL_BASIS_IDXS]  # (N, 6)
    base = phi[:, 0] + np.sum(eff_w * basis, axis=1)
    raw_scr = h @ w_scr.T + b_scr  # (N, 16)
    u_scr = _SCREEN_BOUNDS_VEC * np.tanh(raw_scr)
    phi_sq = squash_move_features(phi)
    resid = np.sum(u_scr * phi_sq, axis=1)
    return base + resid


def traj_bopo_loss_and_grad(
    theta: np.ndarray,
    batch: PreferenceBatch,
    config: TrajBOPOConfig,
) -> tuple[float, np.ndarray]:
    """Exact analytical Traj-BOPO preference loss and gradient with respect to ``theta``."""
    hidden = config.hidden
    w1, b1, w2, b2, w_scr, b_scr = unpack_params(theta, hidden)

    z = batch.z_ctx  # (P, 10)
    pw = batch.phys_w  # (P, 6)
    phi_p = batch.phi_pos  # (P, 16)
    phi_n = batch.phi_neg  # (P, 16)
    wt = batch.pair_weight  # (P,)
    w_sum = float(np.sum(wt))
    if w_sum <= 0.0:
        return 0.0, np.zeros_like(theta)

    # Forward pass (shared context hidden representation for pos & neg move of each pair)
    a1 = z @ w1.T + b1  # (P, H)
    a1_c = np.clip(a1, -60.0, 60.0)
    sig1 = 1.0 / (1.0 + np.exp(-a1_c))
    h = a1 * sig1  # (P, H)

    raw_w = h @ w2.T + b2  # (P, 6)
    th_w = np.tanh(raw_w)
    mults = np.exp(WEIGHT_LOG_BOUND * th_w)  # (P, 6)
    eff_w = pw * mults  # (P, 6)

    raw_scr = h @ w_scr.T + b_scr  # (P, 16)
    th_scr = np.tanh(raw_scr)
    u_scr = _SCREEN_BOUNDS_VEC * th_scr  # (P, 16)

    diff_basis = phi_p[:, POTENTIAL_BASIS_IDXS] - phi_n[:, POTENTIAL_BASIS_IDXS]  # (P, 6)
    diff_sq = squash_move_features(phi_p) - squash_move_features(phi_n)  # (P, 16)

    # Score difference: want s(m^+) < s(m^-) => diff_s < 0
    diff_s = (
        (phi_p[:, 0] - phi_n[:, 0])
        + np.sum(eff_w * diff_basis, axis=1)
        + np.sum(u_scr * diff_sq, axis=1)
    )  # (P,)

    # Stable log(1 + exp(kappa * diff_s))
    logits = config.kappa * diff_s
    loss_vec = np.logaddexp(0.0, logits)
    data_loss = float(np.dot(wt, loss_vec) / w_sum)
    reg_loss = 0.5 * config.l2_reg * float(np.dot(theta, theta))
    total_loss = data_loss + reg_loss

    # Analytical backpropagation
    sig_l = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    d_diff_s = (wt / w_sum) * config.kappa * sig_l  # (P,)

    # Gradient through potential weight multipliers: d/d(raw_w) = d_diff_s * eff_w * diff_basis * B * (1 - tanh^2)
    d_raw_w = (
        d_diff_s[:, None] * eff_w * diff_basis * (WEIGHT_LOG_BOUND * (1.0 - th_w * th_w))
    )  # (P, 6)
    g_w2 = d_raw_w.T @ h  # (6, H)
    g_b2 = np.sum(d_raw_w, axis=0)  # (6,)

    # Gradient through asymmetrically bounded screening head: u_scr = B * tanh(raw_scr)
    d_raw_scr = (
        d_diff_s[:, None] * diff_sq * (_SCREEN_BOUNDS_VEC * (1.0 - th_scr * th_scr))
    )  # (P, 16)
    g_w_scr = d_raw_scr.T @ h  # (16, H)
    g_b_scr = np.sum(d_raw_scr, axis=0)  # (16,)

    # Gradient through hidden layer h = SiLU(a1)
    d_h = d_raw_w @ w2 + d_raw_scr @ w_scr  # (P, H)
    d_silu = sig1 * (1.0 + a1 * (1.0 - sig1))
    d_a1 = d_h * d_silu  # (P, H)
    g_w1 = d_a1.T @ z  # (H, 10)
    g_b1 = np.sum(d_a1, axis=0)  # (H,)

    grad = pack_params(g_w1, g_b1, g_w2, g_b2, g_w_scr, g_b_scr) + config.l2_reg * theta
    return total_loss, grad


def build_preference_batch(
    states: list[dict[str, Any]],
    *,
    value_weight_beta: float = 4.0,
    min_gap: float = 1e-6,
    max_neg_per_state: int = 12,
    zero_floor: bool = True,
    neg_scale: float = 0.15,
    max_hv_guard: float = 5.0,
) -> PreferenceBatch:
    """Build acceptance-aware Traj-BOPO preference pairs from teacher decision states.

    When ``zero_floor=True`` (default), positive improvements receive full weight
    while negative moves are softly damped by ``neg_scale`` (capped at ``-2.0``)
    so Level-2 acceptance gains dominate without blinding the ranker to large
    catastrophic regressions. States with degenerate ``FrozenFrame`` HV spikes
    above ``max_hv_guard`` are automatically skipped.
    """
    z_rows: list[list[float]] = []
    pw_rows: list[list[float]] = []
    pos_rows: list[list[float]] = []
    neg_rows: list[list[float]] = []
    weights: list[float] = []
    eff_neg = neg_scale if zero_floor else 1.0

    for st in states:
        moves = st["moves"]
        if len(moves) < 2:
            continue
        if max((float(m.get("hv_gain", 0.0)) for m in moves), default=0.0) > max_hv_guard:
            continue
        scored_moves: list[tuple[float, float, dict[str, Any]]] = []
        for m in moves:
            v_raw = float(m["value"])
            u_val = v_raw if v_raw >= 0.0 else eff_neg * (v_raw if v_raw > -2.0 else -2.0)
            scored_moves.append((u_val, v_raw, m))
        scored_moves.sort(key=lambda item: item[0], reverse=True)
        if zero_floor and scored_moves[0][1] <= min_gap:
            continue
        anchors = [scored_moves[0]]
        if len(scored_moves) >= 3 and (
            scored_moves[1][1] > min_gap
            if zero_floor
            else scored_moves[1][0] > scored_moves[-1][0] + min_gap
        ):
            anchors.append(scored_moves[1])
        for u_pos, _, anchor in anchors:
            phi_p = anchor["phi"]
            added = 0
            for u_neg, _, cand in scored_moves:
                gap = u_pos - u_neg
                if gap <= min_gap:
                    continue
                z_rows.append(st["z_ctx"])
                pw_rows.append(st["phys_w"])
                pos_rows.append(phi_p)
                neg_rows.append(cand["phi"])
                capped_gap = min(2.0, gap)
                weights.append(1.0 + value_weight_beta * capped_gap)
                added += 1
                if added >= max_neg_per_state:
                    break

    if not z_rows:
        return PreferenceBatch(
            z_ctx=np.zeros((0, CTX_DIM), dtype=np.float64),
            phys_w=np.zeros((0, 6), dtype=np.float64),
            phi_pos=np.zeros((0, MOVE_FEAT_DIM), dtype=np.float64),
            phi_neg=np.zeros((0, MOVE_FEAT_DIM), dtype=np.float64),
            pair_weight=np.zeros((0,), dtype=np.float64),
        )

    return PreferenceBatch(
        z_ctx=np.asarray(z_rows, dtype=np.float64),
        phys_w=np.asarray(pw_rows, dtype=np.float64),
        phi_pos=np.asarray(pos_rows, dtype=np.float64),
        phi_neg=np.asarray(neg_rows, dtype=np.float64),
        pair_weight=np.asarray(weights, dtype=np.float64),
    )


def train_traj_bopo(
    batch: PreferenceBatch,
    config: TrajBOPOConfig | None = None,
) -> tuple[LearnedWeights, dict[str, Any]]:
    """Train ``LearnedWeights`` on a ``PreferenceBatch`` using deterministic L-BFGS-B."""
    cfg = config or TrajBOPOConfig()
    if len(batch.pair_weight) == 0:
        return LearnedWeights.zeros(hidden=cfg.hidden), {
            "pairs": 0,
            "initial_loss": 0.0,
            "final_loss": 0.0,
            "nit": 0,
            "success": False,
        }

    rng = np.random.default_rng(cfg.seed)
    # Break hidden symmetry on w1 while keeping output heads (w2, w_scr) at exact zero
    # so optimization starts at exact `phys_only` equivalence!
    w1 = rng.normal(0.0, cfg.init_scale, size=(cfg.hidden, CTX_DIM))
    b1 = np.zeros((cfg.hidden,), dtype=np.float64)
    w2 = np.zeros((6, cfg.hidden), dtype=np.float64)
    b2 = np.zeros((6,), dtype=np.float64)
    w_scr = np.zeros((MOVE_FEAT_DIM, cfg.hidden), dtype=np.float64)
    b_scr = np.zeros((MOVE_FEAT_DIM,), dtype=np.float64)
    theta0 = pack_params(w1, b1, w2, b2, w_scr, b_scr)

    init_loss, _ = traj_bopo_loss_and_grad(theta0, batch, cfg)
    res = minimize(
        traj_bopo_loss_and_grad,
        theta0,
        args=(batch, cfg),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": cfg.max_iter, "ftol": 1e-9, "gtol": 1e-6},
    )
    lw = params_to_learned_weights(res.x, cfg.hidden)
    info = {
        "pairs": int(len(batch.pair_weight)),
        "param_count": int(theta0.size),
        "initial_loss": float(init_loss),
        "final_loss": float(res.fun),
        "nit": int(res.nit),
        "success": bool(res.success),
        "message": str(res.message),
    }
    return lw, info


def evaluate_offline_ranking(
    states: list[dict[str, Any]],
    lw: LearnedWeights | None,
    *,
    rng_seed: int = 29101,
    shuffle: bool = False,
) -> dict[str, float]:
    """Evaluate Top-2 capture ratio, positive-gain hit rate, and pairwise accuracy."""
    if not states:
        return {
            "states": 0.0,
            "top2_capture": 0.0,
            "top2_pos_hit": 0.0,
            "pairwise_acc": 0.0,
            "spearman_mean": 0.0,
        }
    theta = None
    hidden = 16
    if lw is not None:
        theta, hidden = learned_weights_to_params(lw)
    rng = np.random.default_rng(rng_seed)

    captures: list[float] = []
    pos_hits = 0
    pos_states = 0
    pair_ok = 0
    pair_tot = 0
    spearmans: list[float] = []

    for st in states:
        moves = st["moves"]
        if len(moves) < 2:
            continue
        vals = np.asarray([float(m["value"]) for m in moves], dtype=np.float64)
        phis = np.asarray([m["phi"] for m in moves], dtype=np.float64)
        pw = np.asarray(st["phys_w"], dtype=np.float64)
        if theta is None:
            scores = phis[:, 0] + phis[:, POTENTIAL_BASIS_IDXS] @ pw
        else:
            z_rep = np.repeat(
                np.asarray(st["z_ctx"], dtype=np.float64)[None, :], len(moves), axis=0
            )
            pw_rep = np.repeat(pw[None, :], len(moves), axis=0)
            scores = score_moves_numpy(theta, hidden, z_rep, pw_rep, phis)

        if shuffle:
            order = rng.permutation(len(moves))
        else:
            order = np.argsort(scores, kind="mergesort")

        top2_best = float(np.max(vals[order[:2]]))
        oracle_best = float(np.max(vals))
        worst = float(np.min(vals))
        if oracle_best > 1e-9:
            pos_states += 1
            if top2_best > 1e-9:
                pos_hits += 1
            denom = oracle_best - min(0.0, worst)
            captures.append((top2_best - min(0.0, worst)) / max(denom, 1e-12))

        # Zero-floored acceptance-aware pairwise accuracy (comparing real positive winners vs worse)
        u_vals = np.maximum(0.0, vals)
        for i in range(len(u_vals)):
            if u_vals[i] <= 1e-9:
                continue
            for j in range(len(u_vals)):
                if u_vals[i] - u_vals[j] <= 1e-9:
                    continue
                pair_tot += 1
                if shuffle:
                    pos_i = int(np.where(order == i)[0][0])
                    pos_j = int(np.where(order == j)[0][0])
                    if pos_i < pos_j:
                        pair_ok += 1
                else:
                    if scores[i] < scores[j]:
                        pair_ok += 1

        # Spearman rank correlation between (-score) and zero-floored utility
        if float(np.std(u_vals)) > 1e-12:
            pred_rank: np.ndarray
            if shuffle:
                pred_rank = np.empty(len(u_vals), dtype=np.float64)
                pred_rank[order] = np.arange(len(u_vals), 0, -1, dtype=np.float64)
            else:
                pred_rank = np.argsort(np.argsort(-scores)).astype(np.float64)
            true_rank = np.argsort(np.argsort(u_vals)).astype(np.float64)
            if float(np.std(pred_rank)) > 1e-12 and float(np.std(true_rank)) > 1e-12:
                corr = float(np.corrcoef(pred_rank, true_rank)[0, 1])
                if np.isfinite(corr):
                    spearmans.append(corr)

    return {
        "states": float(len(states)),
        "pos_states": float(pos_states),
        "top2_capture": float(np.mean(captures)) if captures else 0.0,
        "top2_pos_hit": (pos_hits / pos_states) if pos_states else 0.0,
        "pairwise_acc": (pair_ok / pair_tot) if pair_tot else 0.0,
        "spearman_mean": float(np.mean(spearmans)) if spearmans else 0.0,
    }


__all__ = [
    "POTENTIAL_BASIS_IDXS",
    "PreferenceBatch",
    "TrajBOPOConfig",
    "build_preference_batch",
    "evaluate_offline_ranking",
    "learned_weights_to_params",
    "pack_params",
    "params_to_learned_weights",
    "score_moves_numpy",
    "squash_move_features",
    "train_traj_bopo",
    "traj_bopo_loss_and_grad",
    "unpack_params",
]
