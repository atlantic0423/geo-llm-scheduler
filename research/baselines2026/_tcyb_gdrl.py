"""Three-stage heterogeneous GNN + PPO-Clip scheduler adapted from Bao et al. (IEEE TCYB 2025).

Preserves the paper's exact architecture in pure NumPy (keeping per-worker RSS well under 100 MiB
inside 8 GiB containers and guaranteeing identical execution on CPU):
- Dual-shop heterogeneous graph G^H_t = (F, M, O, C, K_t, E_t) with raw node features
  (v_f in R^2, varpi_m in R^4, mu_o in R^8) and disjunctive arc features (lambda in R^1, xi in R^2)
  propagated through all L = 2 HGNN layers;
- Stage 1 Factory/Region MLP (Eq. 40 with explicit neighbor mean pooling);
- Stage 2 Machine single-head edge-aware GAT with self-loop (Eqs. 41-44);
- Stage 3 Operation 5-MLP fusion consuming updated Stage-2 machine embeddings (Eqs. 45-47);
- Global mean-pooled state h_t in R^{3d} (Eq. 48);
- Dual phase-specific tanh Actors (omega^1 for job->region, omega^2 for op->machine, Eqs. 49-50)
  and tanh Critic (phi, Eq. 52), preference-tagged with [w, 1-w] to generate a bi-objective front;
- Undiscounted Monte Carlo PPO-Clip (gamma=1.0, eps=0.2, c_p=1.0, c_v=0.5, c_e=0.01, R=3, Adam lr=2e-4)
  with telescoping step reward (Eqs. 38-39) anchored at w=0.8 plus preference rays within the run budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance
from research.baselines2026._baseline_common import ExactRun, Genome

Array = NDArray[np.float64]

_LAYERS = 2
_DIM = 16
_HIDDEN_AC = 24
_BATCH = 8
_PPO_EPOCHS = 3
_CLIP = 0.2
_C_P = 1.0
_C_V = 0.5
_C_E = 0.01
_LR = 2e-4
_PRIMARY_W = 0.8
_PREF_RAYS = (0.8, 0.8, 0.5, 0.2, 0.95, 0.05)


def _elu(x: Array) -> Array:
    return np.where(x > 0.0, x, np.expm1(np.clip(x, -30.0, 0.0)))


def _elu_grad(x: Array) -> Array:
    return np.where(x > 0.0, 1.0, np.exp(np.clip(x, -30.0, 0.0)))


def _lrelu(x: Array, slope: float = 0.2) -> Array:
    return np.where(x > 0.0, x, slope * x)


def _lrelu_grad(x: Array, slope: float = 0.2) -> Array:
    return np.where(x > 0.0, 1.0, slope)


def _softmax(logits: Array) -> Array:
    shifted = logits - float(np.max(logits))
    ex = np.exp(np.clip(shifted, -50.0, 0.0))
    return ex / max(float(ex.sum()), 1e-30)


class _Linear:
    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator, scale: float = 1.0) -> None:
        std = scale / np.sqrt(max(1, in_dim))
        self.w: Array = rng.normal(0.0, std, (in_dim, out_dim))
        self.b: Array = np.zeros(out_dim, dtype=np.float64)

    def params(self) -> list[Array]:
        return [self.w, self.b]

    def forward(self, x: Array) -> tuple[Array, Array]:
        return x @ self.w + self.b, x

    def backward(self, dout: Array, x: Array) -> tuple[Array, list[Array]]:
        gw = x.T @ dout
        gb = dout.sum(axis=0)
        dx = dout @ self.w.T
        return dx, [gw, gb]


class _MLP:
    """Two-layer MLP (in -> hidden -> out) with exact analytic forward/backward."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        act: str,
        rng: np.random.Generator,
        out_scale: float = 1.0,
    ) -> None:
        self.l1 = _Linear(in_dim, hidden, rng)
        self.l2 = _Linear(hidden, out_dim, rng, scale=out_scale)
        self.act = act

    def params(self) -> list[Array]:
        return [*self.l1.params(), *self.l2.params()]

    def forward(self, x: Array) -> tuple[Array, tuple[Array, Array, Array]]:
        z1, x_in = self.l1.forward(x)
        h1 = np.tanh(z1) if self.act == "tanh" else _elu(z1)
        out, _ = self.l2.forward(h1)
        return out, (x_in, z1, h1)

    def backward(self, dout: Array, cache: tuple[Array, Array, Array]) -> tuple[Array, list[Array]]:
        x_in, z1, h1 = cache
        dh1, g2 = self.l2.backward(dout, h1)
        dz1 = dh1 * (1.0 - h1 * h1) if self.act == "tanh" else dh1 * _elu_grad(z1)
        dx, g1 = self.l1.backward(dz1, x_in)
        return dx, [*g1, *g2]


@dataclass
class _GraphSnapshot:
    v_raw: Array  # (R, 2)
    m_raw: Array  # (M, 4)
    o_raw: Array  # (2n, 8)
    kf_op: NDArray[np.int64]  # (E_kf,) op indices (2*j)
    kf_reg: NDArray[np.int64]  # (E_kf,) region indices
    kf_feat: Array  # (E_kf, 1) lambda_{j,f}
    om_op: NDArray[np.int64]  # (E_om,) op indices
    om_mach: NDArray[np.int64]  # (E_om,) machine indices
    om_feat: Array  # (E_om, 2) xi_{o,m}
    pred_idx: NDArray[np.int64]  # (2n,) predecessor op index or -1
    succ_idx: NDArray[np.int64]  # (2n,) successor op index or -1


class _HGNNLayer:
    """One layer of Bao et al.'s Three-Stage HGNN (Stage 1 Factory MLP -> Stage 2 Machine GAT -> Stage 3 Op 5-MLP)."""

    def __init__(self, v_in: int, m_in: int, o_in: int, d: int, rng: np.random.Generator) -> None:
        self.d = d
        # Stage 1: Factory/Region MLPs (Eq. 40, ELU)
        self.th1 = _MLP(v_in, d, d, "elu", rng)
        self.th2 = _MLP(o_in + 1, d, d, "elu", rng)
        self.th0 = _MLP(2 * d, d, d, "elu", rng)
        # Stage 2: Single-head edge-aware Machine GAT (Eqs. 41-44)
        self.wm = _Linear(m_in, d, rng)
        self.wo = _Linear(o_in + 2, d, rng)
        self.att = rng.normal(0.0, 1.0 / np.sqrt(2 * d), (2 * d,))
        # Stage 3: Operation 5-MLP fusion consuming updated Stage-2 machine embeddings (Eqs. 45-47, ELU)
        self.et1 = _MLP(o_in, d, d, "elu", rng)
        self.et2 = _MLP(o_in, d, d, "elu", rng)
        self.et3 = _MLP(d, d, d, "elu", rng)
        self.et4 = _MLP(o_in, d, d, "elu", rng)
        self.et0 = _MLP(4 * d, d, d, "elu", rng)

    def params(self) -> list[Array]:
        return [
            *self.th1.params(),
            *self.th2.params(),
            *self.th0.params(),
            *self.wm.params(),
            *self.wo.params(),
            self.att,
            *self.et1.params(),
            *self.et2.params(),
            *self.et3.params(),
            *self.et4.params(),
            *self.et0.params(),
        ]

    def forward(
        self, v: Array, m: Array, o: Array, g: _GraphSnapshot
    ) -> tuple[Array, Array, Array, dict[str, Any]]:
        n_reg = v.shape[0]
        n_mach = m.shape[0]
        n_op = o.shape[0]
        d = self.d

        # --- Stage 1: Factory/Region Embedding (Eq. 40) ---
        fv_self, c_th1 = self.th1.forward(v)
        if len(g.kf_op):
            zeta = np.concatenate([o[g.kf_op], g.kf_feat], axis=1)
            msg_kf, c_th2 = self.th2.forward(zeta)
            agg_f = np.zeros((n_reg, d), dtype=np.float64)
            cnt_f = np.zeros((n_reg, 1), dtype=np.float64)
            np.add.at(agg_f, g.kf_reg, msg_kf)
            np.add.at(cnt_f, g.kf_reg, 1.0)
            agg_f /= np.maximum(cnt_f, 1.0)
        else:
            c_th2 = None
            agg_f = np.zeros((n_reg, d), dtype=np.float64)
            cnt_f = np.ones((n_reg, 1), dtype=np.float64)
        cat_f = np.concatenate([fv_self, agg_f], axis=1)
        elu_f = _elu(cat_f)
        v_out, c_th0 = self.th0.forward(elu_f)

        # --- Stage 2: Single-Head Edge-Aware Machine GAT (Eqs. 41-44) ---
        hm, c_wm = self.wm.forward(m)  # (M, d)
        att_l = self.att[:d]
        att_r = self.att[d:]
        s_self_pre = hm @ (att_l + att_r)  # (M,)
        e_self = _lrelu(s_self_pre)  # (M,)
        if len(g.om_op):
            mu_edge = np.concatenate([o[g.om_op], g.om_feat], axis=1)
            ho, c_wo = self.wo.forward(mu_edge)  # (E_om, d)
            s_edge_pre = (hm[g.om_mach] * att_l).sum(axis=1) + (ho * att_r).sum(axis=1)
            e_edge = _lrelu(s_edge_pre)
        else:
            ho = np.zeros((0, d), dtype=np.float64)
            c_wo = None
            s_edge_pre = np.zeros(0, dtype=np.float64)
            e_edge = np.zeros(0, dtype=np.float64)

        # Per-machine softmax over {self} U N^t(M_m) (Eq. 43) and aggregation (Eq. 44).
        m_pre = np.zeros((n_mach, d), dtype=np.float64)
        alpha_self = np.zeros(n_mach, dtype=np.float64)
        alpha_edge = np.zeros(len(g.om_op), dtype=np.float64)
        edge_groups: list[list[int]] = [[] for _ in range(n_mach)]
        for idx_e, mi_val in enumerate(g.om_mach):
            edge_groups[int(mi_val)].append(idx_e)
        edge_idx_arrs = [np.asarray(lst, dtype=np.int64) for lst in edge_groups]
        for m_idx in range(n_mach):
            e_ids = edge_idx_arrs[m_idx]
            if len(e_ids) == 0:
                alpha_self[m_idx] = 1.0
                m_pre[m_idx] = hm[m_idx]
            else:
                logits = np.empty(len(e_ids) + 1, dtype=np.float64)
                logits[0] = e_self[m_idx]
                logits[1:] = e_edge[e_ids]
                probs = _softmax(logits)
                alpha_self[m_idx] = probs[0]
                alpha_edge[e_ids] = probs[1:]
                m_pre[m_idx] = probs[0] * hm[m_idx] + (probs[1:, None] * ho[e_ids]).sum(axis=0)
        m_out = _elu(m_pre)

        # --- Stage 3: Operation 5-MLP Fusion (Eqs. 45-47) ---
        o_pred = np.zeros_like(o)
        has_pred = g.pred_idx >= 0
        if np.any(has_pred):
            o_pred[has_pred] = o[g.pred_idx[has_pred]]
        o_succ = np.zeros_like(o)
        has_succ = g.succ_idx >= 0
        if np.any(has_succ):
            o_succ[has_succ] = o[g.succ_idx[has_succ]]

        m_bar = np.zeros((n_op, d), dtype=np.float64)
        if len(g.om_op):
            np.add.at(m_bar, g.om_op, m_out[g.om_mach])

        e1, c_et1 = self.et1.forward(o_pred)
        e2, c_et2 = self.et2.forward(o_succ)
        e3, c_et3 = self.et3.forward(m_bar)
        e4, c_et4 = self.et4.forward(o)
        cat_o = np.concatenate([e1, e2, e3, e4], axis=1)
        elu_o = _elu(cat_o)
        o_out, c_et0 = self.et0.forward(elu_o)

        cache = dict(
            g=g,
            v_shape=v.shape,
            m_shape=m.shape,
            o_shape=o.shape,
            c_th1=c_th1,
            c_th2=c_th2,
            cnt_f=cnt_f,
            cat_f=cat_f,
            c_th0=c_th0,
            hm=hm,
            c_wm=c_wm,
            ho=ho,
            c_wo=c_wo,
            s_self_pre=s_self_pre,
            s_edge_pre=s_edge_pre,
            alpha_self=alpha_self,
            alpha_edge=alpha_edge,
            edge_idx_arrs=edge_idx_arrs,
            m_pre=m_pre,
            c_et1=c_et1,
            c_et2=c_et2,
            c_et3=c_et3,
            c_et4=c_et4,
            cat_o=cat_o,
            c_et0=c_et0,
        )
        return v_out, m_out, o_out, cache

    def backward(
        self, dv_out: Array, dm_out: Array, do_out: Array, cache: dict[str, Any]
    ) -> tuple[Array, Array, Array, list[Array]]:
        g: _GraphSnapshot = cache["g"]
        d = self.d
        dv = np.zeros(cache["v_shape"], dtype=np.float64)
        dm = np.zeros(cache["m_shape"], dtype=np.float64)
        do = np.zeros(cache["o_shape"], dtype=np.float64)
        dm_stage2 = dm_out.copy()

        # --- Backward Stage 3 ---
        delu_o, g_et0 = self.et0.backward(do_out, cache["c_et0"])
        dcat_o = delu_o * _elu_grad(cache["cat_o"])
        de1, de2, de3, de4 = np.split(dcat_o, 4, axis=1)
        do_pred, g_et1 = self.et1.backward(de1, cache["c_et1"])
        do_succ, g_et2 = self.et2.backward(de2, cache["c_et2"])
        dm_bar, g_et3 = self.et3.backward(de3, cache["c_et3"])
        do_self, g_et4 = self.et4.backward(de4, cache["c_et4"])
        do += do_self
        has_pred = g.pred_idx >= 0
        if np.any(has_pred):
            np.add.at(do, g.pred_idx[has_pred], do_pred[has_pred])
        has_succ = g.succ_idx >= 0
        if np.any(has_succ):
            np.add.at(do, g.succ_idx[has_succ], do_succ[has_succ])
        if len(g.om_op):
            np.add.at(dm_stage2, g.om_mach, dm_bar[g.om_op])

        # --- Backward Stage 2 (Machine GAT) ---
        dm_pre = dm_stage2 * _elu_grad(cache["m_pre"])
        hm: Array = cache["hm"]
        ho: Array = cache["ho"]
        alpha_self: Array = cache["alpha_self"]
        alpha_edge: Array = cache["alpha_edge"]
        edge_idx_arrs: list[NDArray[np.int64]] = cache["edge_idx_arrs"]
        dhm = np.zeros_like(hm)
        dho = np.zeros_like(ho)
        de_self = np.zeros(hm.shape[0], dtype=np.float64)
        de_edge = np.zeros(len(g.om_op), dtype=np.float64)

        for mi in range(hm.shape[0]):
            e_ids = edge_idx_arrs[mi]
            dhm[mi] += alpha_self[mi] * dm_pre[mi]
            if len(e_ids) == 0:
                continue
            dho[e_ids] += alpha_edge[e_ids, None] * dm_pre[mi]
            dalpha_s = float(np.dot(dm_pre[mi], hm[mi]))
            dalpha_e = ho[e_ids] @ dm_pre[mi]
            dot_p = alpha_self[mi] * dalpha_s + float(np.dot(alpha_edge[e_ids], dalpha_e))
            de_self[mi] = alpha_self[mi] * (dalpha_s - dot_p)
            de_edge[e_ids] = alpha_edge[e_ids] * (dalpha_e - dot_p)

        att_l = self.att[:d]
        att_r = self.att[d:]
        g_att_l = np.zeros(d, dtype=np.float64)
        g_att_r = np.zeros(d, dtype=np.float64)

        ds_self = de_self * _lrelu_grad(cache["s_self_pre"])
        g_att_l += (ds_self[:, None] * hm).sum(axis=0)
        g_att_r += (ds_self[:, None] * hm).sum(axis=0)
        dhm += ds_self[:, None] * (att_l + att_r)

        if len(g.om_op):
            ds_edge = de_edge * _lrelu_grad(cache["s_edge_pre"])
            g_att_l += (ds_edge[:, None] * hm[g.om_mach]).sum(axis=0)
            g_att_r += (ds_edge[:, None] * ho).sum(axis=0)
            np.add.at(dhm, g.om_mach, ds_edge[:, None] * att_l)
            dho += ds_edge[:, None] * att_r
            dmu_edge, g_wo = self.wo.backward(dho, cache["c_wo"])
            np.add.at(do, g.om_op, dmu_edge[:, :-2])
        else:
            g_wo = [np.zeros_like(p) for p in self.wo.params()]

        dm_in, g_wm = self.wm.backward(dhm, cache["c_wm"])
        dm += dm_in
        g_att = np.concatenate([g_att_l, g_att_r])

        # --- Backward Stage 1 (Factory/Region MLP) ---
        delu_f, g_th0 = self.th0.backward(dv_out, cache["c_th0"])
        dcat_f = delu_f * _elu_grad(cache["cat_f"])
        dfv_self, dagg_f = np.split(dcat_f, 2, axis=1)
        dv_in, g_th1 = self.th1.backward(dfv_self, cache["c_th1"])
        dv += dv_in
        if len(g.kf_op) and cache["c_th2"] is not None:
            dmsg_kf = dagg_f[g.kf_reg] / np.maximum(cache["cnt_f"][g.kf_reg], 1.0)
            dzeta, g_th2 = self.th2.backward(dmsg_kf, cache["c_th2"])
            np.add.at(do, g.kf_op, dzeta[:, :-1])
        else:
            g_th2 = [np.zeros_like(p) for p in self.th2.params()]

        grads = [
            *g_th1,
            *g_th2,
            *g_th0,
            *g_wm,
            *g_wo,
            g_att,
            *g_et1,
            *g_et2,
            *g_et3,
            *g_et4,
            *g_et0,
        ]
        return dv, dm, do, grads


@dataclass
class _StepRecord:
    snapshot: _GraphSnapshot
    phase: int  # 1: (job, region) via omega^1; 2: (op, machine) via omega^2
    cand_a: NDArray[np.int64]  # op indices
    cand_b: NDArray[np.int64]  # region (phase 1) or machine (phase 2) indices
    pref: Array  # shape (2,) = [w, 1 - w]
    action: int
    old_prob: float
    value: float
    reward: float = 0.0


class _GDRLPolicy:
    """Complete L=2 Three-Stage HGNN + Dual Actor + Critic with Adam PPO-Clip."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.layers = [
            _HGNNLayer(2, 4, 8, _DIM, rng),
            _HGNNLayer(_DIM, _DIM, _DIM, _DIM, rng),
        ]
        # Actor omega^1 (Phase 1) & omega^2 (Phase 2): input 5*d + 2 (pref tag) -> hidden -> 1 (tanh)
        self.actor1 = _MLP(5 * _DIM + 2, _HIDDEN_AC, 1, "tanh", rng, out_scale=0.1)
        self.actor2 = _MLP(5 * _DIM + 2, _HIDDEN_AC, 1, "tanh", rng, out_scale=0.1)
        # Critic phi: input 3*d + 2 -> hidden -> 1 (tanh)
        self.critic = _MLP(3 * _DIM + 2, _HIDDEN_AC, 1, "tanh", rng, out_scale=0.5)

        self._params = self.params()
        self.initial = [p.copy() for p in self._params]
        self.m1 = [np.zeros_like(p) for p in self._params]
        self.m2 = [np.zeros_like(p) for p in self._params]
        self.updates = 0
        self.clipped = 0

    def params(self) -> list[Array]:
        ps: list[Array] = []
        for lyr in self.layers:
            ps.extend(lyr.params())
        ps.extend(self.actor1.params())
        ps.extend(self.actor2.params())
        ps.extend(self.critic.params())
        return ps

    def encode(self, snap: _GraphSnapshot) -> tuple[Array, Array, Array, Array, list[dict[str, Any]]]:
        v, m, o = snap.v_raw, snap.m_raw, snap.o_raw
        caches: list[dict[str, Any]] = []
        for lyr in self.layers:
            v, m, o, c = lyr.forward(v, m, o, snap)
            caches.append(c)
        h_t = np.concatenate([v.mean(axis=0), m.mean(axis=0), o.mean(axis=0)])
        return v, m, o, h_t, caches

    def score_step(
        self,
        v: Array,
        m: Array,
        o: Array,
        h_t: Array,
        phase: int,
        cand_a: NDArray[np.int64],
        cand_b: NDArray[np.int64],
        pref: Array,
    ) -> tuple[Array, float, Any, Any]:
        k = len(cand_a)
        h_rep = np.broadcast_to(h_t, (k, len(h_t)))
        p_rep = np.broadcast_to(pref, (k, 2))
        if phase == 1:
            inp = np.concatenate([o[cand_a], v[cand_b], h_rep, p_rep], axis=1)
            logits, c_act = self.actor1.forward(inp)
        else:
            inp = np.concatenate([o[cand_a], m[cand_b], h_rep, p_rep], axis=1)
            logits, c_act = self.actor2.forward(inp)
        probs = _softmax(logits[:, 0])
        c_inp = np.concatenate([h_t, pref])[None, :]
        val_out, c_cri = self.critic.forward(c_inp)
        return probs, float(val_out[0, 0]), c_act, c_cri

    def step_loss_and_grads(
        self, rec: _StepRecord, adv: float, ret: float
    ) -> tuple[float, list[Array]]:
        """Exact PPO-Clip loss (Eqs. 54-57, minimization sign) and full HGNN+Actor+Critic gradient."""
        v, m, o, h_t, lyr_caches = self.encode(rec.snapshot)
        probs, value, c_act, c_cri = self.score_step(
            v, m, o, h_t, rec.phase, rec.cand_a, rec.cand_b, rec.pref
        )
        p_act = max(float(probs[rec.action]), 1e-30)
        ratio = p_act / max(rec.old_prob, 1e-30)
        unclipped = ratio * adv
        clipped_r = float(np.clip(ratio, 1.0 - _CLIP, 1.0 + _CLIP))
        clipped_obj = clipped_r * adv
        is_clipped = (adv > 0.0 and ratio > 1.0 + _CLIP) or (adv < 0.0 and ratio < 1.0 - _CLIP)
        if is_clipped:
            self.clipped += 1

        # Loss to minimize: -c_p * min(r*A, clip(r)*A) + c_v * (V - G)^2 - c_e * H(pi)
        logp = np.log(np.maximum(probs, 1e-30))
        ent = -float(np.dot(probs, logp))
        loss = -_C_P * min(unclipped, clipped_obj) + _C_V * (value - ret) ** 2 - _C_E * ent

        # Gradient w.r.t. actor logits: d(-c_p * r * A - c_e * H)/d(logits)
        dlogits = np.zeros_like(probs)
        if not is_clipped:
            # d(log p_act)/d(logits) = e_a - probs; d(r)/d(logits) = r * (e_a - probs)
            dlogits += -_C_P * adv * ratio * (-probs)
            dlogits[rec.action] += -_C_P * adv * ratio
        # d(-c_e * (-sum p log p))/d(logits) = c_e * sum p_j (log p_j + H)
        dlogits += _C_E * probs * (logp + ent)

        d_inp_act, g_act = (
            self.actor1.backward(dlogits[:, None], c_act)
            if rec.phase == 1
            else self.actor2.backward(dlogits[:, None], c_act)
        )
        g_act1 = g_act if rec.phase == 1 else [np.zeros_like(p) for p in self.actor1.params()]
        g_act2 = g_act if rec.phase == 2 else [np.zeros_like(p) for p in self.actor2.params()]

        # Gradient w.r.t. critic input
        dval = np.asarray([[2.0 * _C_V * (value - ret)]], dtype=np.float64)
        d_inp_cri, g_cri = self.critic.backward(dval, c_cri)

        # Accumulate gradients into final HGNN embeddings (v, m, o)
        dv = np.zeros_like(v)
        dm = np.zeros_like(m)
        do = np.zeros_like(o)
        dh_t = d_inp_act[:, 2 * _DIM : 5 * _DIM].sum(axis=0) + d_inp_cri[0, : 3 * _DIM]
        dv += dh_t[:_DIM] / float(v.shape[0])
        dm += dh_t[_DIM : 2 * _DIM] / float(m.shape[0])
        do += dh_t[2 * _DIM : 3 * _DIM] / float(o.shape[0])

        np.add.at(do, rec.cand_a, d_inp_act[:, :_DIM])
        if rec.phase == 1:
            np.add.at(dv, rec.cand_b, d_inp_act[:, _DIM : 2 * _DIM])
        else:
            np.add.at(dm, rec.cand_b, d_inp_act[:, _DIM : 2 * _DIM])

        # Backpropagate through L=2 HGNN layers
        g_layers: list[list[Array]] = [[] for _ in self.layers]
        for li in range(len(self.layers) - 1, -1, -1):
            dv, dm, do, gl = self.layers[li].backward(dv, dm, do, lyr_caches[li])
            g_layers[li] = gl

        all_grads: list[Array] = []
        for gl in g_layers:
            all_grads.extend(gl)
        all_grads.extend(g_act1)
        all_grads.extend(g_act2)
        all_grads.extend(g_cri)
        return loss, all_grads

    def learn(self, batch: list[tuple[_StepRecord, float, float]], run: ExactRun) -> None:
        """Algorithm 1 Lines 19-23: R=3 PPO-Clip epochs with Adam (lr=2e-4)."""
        if not batch:
            return
        advs = np.asarray([a for _, a, _ in batch], dtype=np.float64)
        advs = (advs - advs.mean()) / max(float(advs.std()), 1e-8)
        for _ in range(_PPO_EPOCHS):
            order = self.rng.permutation(len(batch))
            # Minibatch updates of up to 32 sampled decision snapshots per step for fast convergence.
            for start in range(0, len(order), 32):
                run.ensure_time()
                ids = order[start : start + 32]
                totals = [np.zeros_like(p) for p in self._params]
                for idx in ids:
                    rec, _, ret = batch[int(idx)]
                    _, grads = self.step_loss_and_grads(rec, float(advs[int(idx)]), ret)
                    for t_g, g in zip(totals, grads, strict=True):
                        t_g += g
                self._adam(totals, len(ids))

    def _adam(self, totals: list[Array], count: int) -> None:
        self.updates += 1
        grad_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in totals))) / max(count, 1)
        clip_scale = min(1.0, 1.0 / max(grad_norm, 1e-12))
        for p, m1, m2, g in zip(self._params, self.m1, self.m2, totals, strict=True):
            g_scaled = (g / max(count, 1)) * clip_scale
            m1 *= 0.9
            m1 += 0.1 * g_scaled
            m2 *= 0.999
            m2 += 0.001 * (g_scaled * g_scaled)
            m1_hat = m1 / (1.0 - 0.9**self.updates)
            m2_hat = m2 / (1.0 - 0.999**self.updates)
            p -= _LR * m1_hat / (np.sqrt(m2_hat) + 1e-8)

    def displacement(self) -> float:
        return sum(float(np.linalg.norm(a - b)) for a, b in zip(self.initial, self._params, strict=True))


def _by_region(run: ExactRun) -> tuple[dict[int, tuple[tuple[int, int], ...]], ...]:
    p = run.problem
    grouped: list[dict[int, tuple[tuple[int, int], ...]]] = []
    for pairs in run.legal:
        buckets: dict[int, list[tuple[int, int]]] = {}
        for pair in pairs:
            buckets.setdefault(p.instances[pair[0]].region, []).append(pair)
        grouped.append({r: tuple(v) for r, v in buckets.items()})
    return tuple(grouped)


def _build_snapshot(
    p: ProblemInstance,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    job_region: list[int],
    op_sched: list[bool],
    op_mach: list[int],
    op_start: list[float],
    m_avail: list[float],
    m_busy_time: list[float],
    reg_load: list[float],
    cur_t: float,
    t_scale: float,
    e_scale: float,
) -> _GraphSnapshot:
    """Build Bao et al.'s heterogeneous graph G^H_t (Model PDF pp. 1-2) with dynamic arc pruning."""
    n = len(p.jobs)
    n_reg = len(p.regions)
    n_mach = len(p.instances)
    n_op = 2 * n
    denom_t = max(cur_t, t_scale * 0.1, 1.0)

    kf_op_l: list[int] = []
    kf_reg_l: list[int] = []
    kf_feat_l: list[list[float]] = []
    om_op_l: list[int] = []
    om_mach_l: list[int] = []
    om_feat_l: list[list[float]] = []

    reg_deg = [0] * n_reg
    mach_deg = [0] * n_mach
    op_deg = [0] * n_op

    for j, job in enumerate(p.jobs):
        r_fixed = job_region[j]
        if r_fixed < 0:
            for r, pairs in by_region[j].items():
                kf_op_l.append(2 * j)
                kf_reg_l.append(r)
                avg_kv = sum(job.kv_delay if a != b else 0.0 for a, b in pairs) / len(pairs)
                kf_feat_l.append([avg_kv / max(t_scale, 1.0)])
                reg_deg[r] += 1
        else:
            kf_op_l.append(2 * j)
            kf_reg_l.append(r_fixed)
            kf_feat_l.append([job.kv_delay / max(t_scale, 1.0)])
            reg_deg[r_fixed] += 1

        # Operation-machine disjunctive arcs E_t (pruned once scheduled or region-locked).
        for phase in (0, 1):
            o = 2 * j + phase
            dur = job.prefill.duration if phase == 0 else job.decode.duration
            cand_ms: tuple[int, ...]
            if op_sched[o]:
                cand_ms = (op_mach[o],)
            elif r_fixed >= 0:
                if phase == 0:
                    cand_ms = tuple(sorted({pm for pm, _ in by_region[j][r_fixed]}))
                elif op_sched[2 * j]:
                    pm = op_mach[2 * j]
                    cand_ms = tuple(sorted({dm for p0, dm in by_region[j][r_fixed] if p0 == pm}))
                else:
                    cand_ms = tuple(sorted({dm for _, dm in by_region[j][r_fixed]}))
            else:
                cand_ms = tuple(sorted({pair[phase] for pairs in by_region[j].values() for pair in pairs}))
            for m in cand_ms:
                om_op_l.append(o)
                om_mach_l.append(m)
                ec = (p.floor_kw(m) + p.load_kw(o, m)) * dur / 3600.0
                om_feat_l.append([dur / max(t_scale, 1.0), ec / max(e_scale, 1e-6)])
                mach_deg[m] += 1
                op_deg[o] += 1

    # Raw node feature matrices (Model PDF p. 1 exact 2-dim, 4-dim, 8-dim vectors).
    v_raw = np.zeros((n_reg, 2), dtype=np.float64)
    for r in range(n_reg):
        v_raw[r, 0] = reg_deg[r] / max(1.0, float(n))
        v_raw[r, 1] = reg_load[r] / denom_t

    m_raw = np.zeros((n_mach, 4), dtype=np.float64)
    for m in range(n_mach):
        m_raw[m, 0] = 1.0 if m_avail[m] <= cur_t + 1e-9 else 0.0
        m_raw[m, 1] = m_avail[m] / max(t_scale, 1.0)
        m_raw[m, 2] = mach_deg[m] / max(1.0, float(n_op))
        m_raw[m, 3] = m_busy_time[m] / denom_t

    o_raw = np.zeros((n_op, 8), dtype=np.float64)
    pred_idx = np.full(n_op, -1, dtype=np.int64)
    succ_idx = np.full(n_op, -1, dtype=np.int64)
    for j, job in enumerate(p.jobs):
        p_op, d_op = 2 * j, 2 * j + 1
        pred_idx[d_op] = p_op
        succ_idx[p_op] = d_op
        st_p = op_start[p_op] if op_sched[p_op] else job.release
        en_p = st_p + job.prefill.duration
        st_d = op_start[d_op] if op_sched[d_op] else en_p + job.kv_delay
        ct_j = st_d + job.decode.duration
        rem_j = (0 if op_sched[p_op] else 1) + (0 if op_sched[d_op] else 1)
        for phase, o, dur, st_o in (
            (0, p_op, job.prefill.duration, st_p),
            (1, d_op, job.decode.duration, st_d),
        ):
            if op_sched[o]:
                m = op_mach[o]
                ec = (p.floor_kw(m) + p.load_kw(o, m)) * dur / 3600.0
            else:
                ms_all = p.eligible(o)
                ec = sum((p.floor_kw(m) + p.load_kw(o, m)) * dur / 3600.0 for m in ms_all) / max(
                    1, len(ms_all)
                )
            o_raw[o] = (
                1.0 if op_sched[o] else 0.0,
                float(phase),
                op_deg[o] / max(1.0, float(n_mach)),
                dur / max(t_scale, 1.0),
                st_o / max(t_scale, 1.0),
                ct_j / max(t_scale, 1.0),
                rem_j / 2.0,
                ec / max(e_scale, 1e-6),
            )

    return _GraphSnapshot(
        v_raw=v_raw,
        m_raw=m_raw,
        o_raw=o_raw,
        kf_op=np.asarray(kf_op_l, dtype=np.int64),
        kf_reg=np.asarray(kf_reg_l, dtype=np.int64),
        kf_feat=np.asarray(kf_feat_l, dtype=np.float64).reshape(-1, 1),
        om_op=np.asarray(om_op_l, dtype=np.int64),
        om_mach=np.asarray(om_mach_l, dtype=np.int64),
        om_feat=np.asarray(om_feat_l, dtype=np.float64).reshape(-1, 2),
        pred_idx=pred_idx,
        succ_idx=succ_idx,
    )


def _rollout(
    run: ExactRun,
    policy: _GDRLPolicy,
    by_region: tuple[dict[int, tuple[tuple[int, int], ...]], ...],
    w: float,
    greedy: bool,
    scale_ref: tuple[float, float] | None,
) -> tuple[Genome, list[_StepRecord], float, float]:
    """Cascaded Dual-Phase constructive rollout: Phase 1 (Job->Region) then Phase 2 (Ready Op->Machine)."""
    p = run.problem
    n = len(p.jobs)
    n_reg = len(p.regions)
    n_mach = len(p.instances)
    pref = np.asarray([w, 1.0 - w], dtype=np.float64)

    t_scale = max(1.0, max(j.release + j.prefill.duration + j.decode.duration for j in p.jobs))
    e_scale = max(
        1e-4,
        max(
            (p.floor_kw(m) + p.load_kw(0, m)) * (p.jobs[0].prefill.duration + p.jobs[0].decode.duration) / 3600.0
            for m in range(n_mach)
        ),
    )

    job_region = [-1] * n
    op_sched = [False] * (2 * n)
    op_mach = [-1] * (2 * n)
    op_start = [0.0] * (2 * n)
    m_avail = [0.0] * n_mach
    m_busy_time = [0.0] * n_mach
    reg_load = [0.0] * n_reg
    os_out: list[int] = []

    # Refresh full L=2 HGNN periodically so each episode stays fast even at n=200 while updating dynamically.
    refresh_stride = max(1, n // 4)
    records: list[_StepRecord] = []

    # Precompute exact per-job objective contributions for O(1) incremental potential-difference rewards (Eq. 38).
    def job_contrib(j: int) -> tuple[float, float]:
        job = p.jobs[j]
        st_p = op_start[2 * j] if op_sched[2 * j] else job.release
        en_p = st_p + job.prefill.duration
        st_d = op_start[2 * j + 1] if op_sched[2 * j + 1] else en_p + job.kv_delay
        fl = (st_d + job.decode.duration) - job.release
        ec = 0.0
        for ph, o, dur in ((0, 2 * j, job.prefill.duration), (1, 2 * j + 1, job.decode.duration)):
            if op_sched[o]:
                m = op_mach[o]
                ec += (p.floor_kw(m) + p.load_kw(o, m)) * dur / 3600.0
            elif job_region[j] >= 0:
                r = job_region[j]
                ms_r = [pd[ph] for pd in by_region[j][r]]
                ec += (
                    sum((p.floor_kw(m) + p.load_kw(o, m)) * dur / 3600.0 for m in ms_r)
                    / max(1, len(ms_r))
                )
        return fl, ec

    j_fl = [0.0] * n
    j_ec = [0.0] * n
    for j in range(n):
        j_fl[j], j_ec[j] = job_contrib(j)
    cur_f = max(sum(j_fl), 1e-6)
    cur_e = max(sum(j_ec), 1e-6)
    f_init, e_init = cur_f, cur_e
    prev_f, prev_e = f_init, e_init

    def update_job_potential(j: int) -> tuple[float, float]:
        nonlocal cur_f, cur_e
        nf, ne = job_contrib(j)
        cur_f = max(cur_f - j_fl[j] + nf, 1e-6)
        cur_e = max(cur_e - j_ec[j] + ne, 1e-6)
        j_fl[j], j_ec[j] = nf, ne
        return cur_f, cur_e

    snap = _build_snapshot(
        p, by_region, job_region, op_sched, op_mach, op_start, m_avail, m_busy_time, reg_load, 0.0, t_scale, e_scale
    )
    v_emb, m_emb, o_emb, h_t, _ = policy.encode(snap)

    # --- Phase 1: Assign each job to a legal region via Actor omega^1 ---
    unassigned = list(range(n))
    for step in range(n):
        run.ensure_time()
        if step > 0 and step % refresh_stride == 0:
            snap = _build_snapshot(
                p, by_region, job_region, op_sched, op_mach, op_start, m_avail, m_busy_time, reg_load, 0.0, t_scale, e_scale
            )
            v_emb, m_emb, o_emb, h_t, _ = policy.encode(snap)

        ca_l: list[int] = []
        cb_l: list[int] = []
        for j in unassigned:
            for r in by_region[j]:
                ca_l.append(2 * j)
                cb_l.append(r)
        cand_a = np.asarray(ca_l, dtype=np.int64)
        cand_b = np.asarray(cb_l, dtype=np.int64)
        probs, val, _, _ = policy.score_step(v_emb, m_emb, o_emb, h_t, 1, cand_a, cand_b, pref)
        act = int(np.argmax(probs)) if greedy else int(run.rng.choice(len(probs), p=probs))
        j_sel = int(cand_a[act]) // 2
        r_sel = int(cand_b[act])
        job_region[j_sel] = r_sel
        reg_load[r_sel] += p.jobs[j_sel].prefill.duration + p.jobs[j_sel].decode.duration
        unassigned.remove(j_sel)

        cf, ce = update_job_potential(j_sel)
        r_step = w * (prev_f - cf) / f_init + (1.0 - w) * (prev_e - ce) / e_init
        prev_f, prev_e = cf, ce
        # Retain training records at HGNN refresh steps (plus final Phase 1 step) to bound PPO backprop time.
        if not greedy and (step % refresh_stride == 0 or step == n - 1):
            records.append(_StepRecord(snap, 1, cand_a, cand_b, pref, act, float(probs[act]), val, r_step))

    # --- Phase 2: Schedule ready Prefill/Decode operations to legal same-region machines via Actor omega^2 ---
    ready: list[int] = [2 * j for j in range(n)]
    cur_t = 0.0
    for step in range(2 * n):
        run.ensure_time()
        if step % refresh_stride == 0:
            snap = _build_snapshot(
                p, by_region, job_region, op_sched, op_mach, op_start, m_avail, m_busy_time, reg_load, cur_t, t_scale, e_scale
            )
            v_emb, m_emb, o_emb, h_t, _ = policy.encode(snap)

        ca_l = []
        cb_l = []
        for o in ready:
            j = o // 2
            r = job_region[j]
            if o % 2 == 0:
                ms_opts = sorted({pm for pm, _ in by_region[j][r]})
            else:
                pm = op_mach[2 * j]
                ms_opts = sorted({dm for p0, dm in by_region[j][r] if p0 == pm})
            for m in ms_opts:
                ca_l.append(o)
                cb_l.append(m)
        cand_a = np.asarray(ca_l, dtype=np.int64)
        cand_b = np.asarray(cb_l, dtype=np.int64)
        probs, val, _, _ = policy.score_step(v_emb, m_emb, o_emb, h_t, 2, cand_a, cand_b, pref)
        act = int(np.argmax(probs)) if greedy else int(run.rng.choice(len(probs), p=probs))
        o_sel = int(cand_a[act])
        m_sel = int(cand_b[act])
        j_sel = o_sel // 2
        job = p.jobs[j_sel]
        if o_sel % 2 == 0:
            est = job.release
            dur = job.prefill.duration
        else:
            pm = op_mach[2 * j_sel]
            est = op_start[2 * j_sel] + job.prefill.duration + (job.kv_delay if pm != m_sel else 0.0)
            dur = job.decode.duration
        st_o = max(m_avail[m_sel], est)
        op_sched[o_sel] = True
        op_mach[o_sel] = m_sel
        op_start[o_sel] = st_o
        m_avail[m_sel] = st_o + dur
        m_busy_time[m_sel] += dur
        cur_t = max(cur_t, st_o)
        ready.remove(o_sel)
        if o_sel % 2 == 0:
            ready.append(o_sel + 1)
        os_out.append(j_sel)

        cf, ce = update_job_potential(j_sel)
        r_step = w * (prev_f - cf) / f_init + (1.0 - w) * (prev_e - ce) / e_init
        prev_f, prev_e = cf, ce
        if not greedy and (step % refresh_stride == 0 or step == 2 * n - 1):
            records.append(_StepRecord(snap, 2, cand_a, cand_b, pref, act, float(probs[act]), val, r_step))

    genome = Genome(Genotype(tuple(op_mach), tuple(os_out)), (0.0,) * n)
    return genome, records, f_init, e_init


def search(run: ExactRun, diagnostics: dict[str, Any]) -> None:
    """Run GDRL (Three-Stage HGNN + Dual Actor-Critic + PPO-Clip) within the shared wall-clock budget."""
    by_region = _by_region(run)
    policy = _GDRLPolicy(run.rng)
    scale_ref: tuple[float, float] | None = None
    rollouts = 0
    greedy_evals = 0
    ppo_batches = 0

    try:
        while run.running():
            batch_data: list[tuple[_StepRecord, float, float]] = []
            for b_idx in range(_BATCH):
                run.ensure_time()
                w = _PREF_RAYS[(rollouts + b_idx) % len(_PREF_RAYS)]
                genome, records, _, _ = _rollout(run, policy, by_region, w, greedy=False, scale_ref=scale_ref)
                cand = run.evaluate(genome, "gdrl:rollout")
                rollouts += 1
                f_val, bill_val = cand.evaluation.objectives
                if scale_ref is None:
                    scale_ref = (max(f_val, 1e-9), max(bill_val, 1e-9))
                    run.init_seconds = run.clock() - run.started
                # Exact terminal Eq. (39) alignment: fold exact bi-objective bill & flow into final reward.
                terminal_r = w * (scale_ref[0] - f_val) / scale_ref[0] + (1.0 - w) * (
                    scale_ref[1] - bill_val
                ) / scale_ref[1]
                if records:
                    records[-1].reward += terminal_r
                    # Undiscounted Monte Carlo return-to-go (gamma = 1.0, Eq. 53, no GAE).
                    ret = 0.0
                    ep_tuples: list[tuple[_StepRecord, float, float]] = []
                    for rec in reversed(records):
                        ret += rec.reward
                        adv = ret - rec.value
                        ep_tuples.append((rec, adv, ret))
                    ep_tuples.reverse()
                    batch_data.extend(ep_tuples)

            policy.learn(batch_data, run)
            ppo_batches += 1

            # Greedy test-time decoding across key rays (Eq. 51) after each PPO update.
            for w_eval in (_PRIMARY_W, 0.5, 0.2):
                run.ensure_time()
                g_eval, _, _, _ = _rollout(run, policy, by_region, w_eval, greedy=True, scale_ref=scale_ref)
                run.evaluate(g_eval, "gdrl:greedy")
                greedy_evals += 1
            run.steps += 1
    finally:
        diagnostics.update(
            hgnn_layers=_LAYERS,
            embed_dim=_DIM,
            ppo_epochs=_PPO_EPOCHS,
            clip=_CLIP,
            lr=_LR,
            primary_w=_PRIMARY_W,
            rollouts=rollouts,
            greedy_evals=greedy_evals,
            ppo_batches=ppo_batches,
            gradient_updates=policy.updates,
            clipped_decisions=policy.clipped,
            parameter_displacement=policy.displacement(),
        )
