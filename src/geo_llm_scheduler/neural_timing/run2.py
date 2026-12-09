"""Run 2 sparse timing policy and EST-relative exact reward."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as fn

from geo_llm_scheduler.neural_timing.actions import ANCHOR_COUNT, AnchorCatalogue
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.features import collate_features
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.trainer import PolicySample

WEIGHTS = np.linspace(0.9, 0.0, 19)
WEIGHTS.flags.writeable = False
EXPLORATION = 0.15


def decode(
    engine: BatchEngine,
    group: NativeWitnesses,
    options: AnchorCatalogue,
    ids: np.ndarray,
    fraction: np.ndarray,
    *,
    workers: int = 1,
    verify: str | list[int] = "none",
) -> dict[str, Any]:
    """Decode sparse absolute anchors, using the frozen witness for every zero action."""
    est = group.fastest
    assert est is not None
    ops = np.arange(ids.shape[-1])
    absolute = np.where(ids == 0, np.asarray(est["starts"]), options.starts[ops, ids])
    residual = options.residual_cap[ops, ids] * fraction
    return engine.expand(group, residual, anchors=absolute, workers=workers, verify=verify)


def relative_reward(
    group: NativeWitnesses,
    result: dict[str, Any],
    preference: np.ndarray,
    gamma: float,
    penalty: float,
) -> np.ndarray:
    """Score percent changes on the same immutable EST witness and penalize fallback."""
    est = group.fastest
    assert est is not None
    flow = (result["flows"] - est["flow"]) / max(est["flow"], 1e-12)
    bill = (result["bills"] - est["bill"]) / max(est["bill"], 1e-12)
    score = -(preference * flow + (1 - preference) * gamma * bill)
    return np.where(result["fell_back"], -penalty, score)


def budget(jobs: int, phase_epoch: int) -> int:
    """Choose the joint action cap for zero-based local curriculum epoch."""
    return {50: 1, 100: 2, 200: 4 if phase_epoch < 2 else 8}[jobs]


def _distribution(
    scores: torch.Tensor, support: torch.Tensor, exploration: float
) -> tuple[torch.Tensor, torch.Tensor]:
    available = support.any(-1)
    safe = scores.masked_fill(~support, -1e9)
    priority = (
        torch.arange(scores.shape[-1], device=scores.device) % (ANCHOR_COUNT - 1) >= 2
    ).float() + 1
    prior = support * priority
    prior = prior / prior.sum(-1, keepdim=True).clamp_min(1)
    learn = safe.softmax(-1)
    proposal = (1 - exploration) * learn + exploration * prior
    # A separate stop gate avoids a preference for moves just because the
    # problem has more operations. Anchor 0 has +2.4 bias at initialization.
    go = ((safe.amax(-1) + 2.4).sigmoid() * (1 - exploration) + exploration) * available
    return proposal, go


def sparse_policy(
    logits: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    count: int,
    cap: int,
    rng: torch.Generator | None,
) -> PolicySample:
    """Choose up to cap distinct operations using the same stochastic and greedy support.

    The first curve move is chosen by the model, conditional on a legal non-EST
    action existing. EST is a separate exact candidate. Later moves may stop.
    An explicit exploration mixture is used only when an RNG is provided.
    """
    b, p, n, a = logits.shape
    raw = (logits[..., 1:] - logits[..., :1]).flatten(-2)
    scores = raw.unsqueeze(-2).expand(b, p, count, -1)
    support = logits[..., 1:].gt(-1e8).flatten(-2).unsqueeze(-2).expand_as(scores)
    ids = torch.zeros((b, p, count, n), dtype=torch.long, device=logits.device)
    joint_log = logits.new_zeros(ids.shape[:-1])
    joint_entropy = logits.new_zeros(ids.shape[:-1])
    live = support.any(-1)
    tiny = 1e-7
    for k in range(cap):
        probs, go = _distribution(scores, support, EXPLORATION if rng is not None else 0.0)
        active = live & support.any(-1)
        if rng is None:
            pick = probs.argmax(-1)
            move = (go >= 0.5) & active if k else active
        else:
            with torch.no_grad():
                gumbel = (
                    -torch.rand(probs.shape, device=logits.device, generator=rng)
                    .clamp_(tiny, 1 - tiny)
                    .log()
                    .neg()
                    .log()
                )
                pick = (probs.clamp_min(tiny).log() + gumbel).masked_fill(~support, -1e9).argmax(-1)
                move = (
                    active
                    if k == 0
                    else (torch.rand(go.shape, device=go.device, generator=rng) < go) & active
                )
            move_log = probs.gather(-1, pick.unsqueeze(-1)).squeeze(-1).clamp_min(tiny).log()
            move_ent = -(probs * probs.clamp_min(tiny).log()).sum(-1)
            joint_log = joint_log + torch.where(move, move_log, 0.0)
            if k == 0:
                joint_entropy = joint_entropy + torch.where(active, move_ent, 0.0)
            else:
                safe_go = go.clamp(tiny, 1 - tiny)
                log_go, log_stop = safe_go.log(), torch.log1p(-safe_go)
                joint_log = joint_log + torch.where(
                    active, torch.where(move, log_go, log_stop), 0.0
                )
                entropy = go * (move_ent - log_go) - (1 - go) * log_stop
                joint_entropy = joint_entropy + torch.where(active, entropy, 0.0)
        op, anchor = pick // (a - 1), pick % (a - 1) + 1
        old = ids.gather(-1, op.unsqueeze(-1)).squeeze(-1)
        ids.scatter_(-1, op.unsqueeze(-1), torch.where(move, anchor, old).unsqueeze(-1))
        support = support.reshape(b, p, count, n, a - 1).clone()
        support.scatter_(-2, op[..., None, None].expand(b, p, count, 1, a - 1), False)
        support = support.flatten(-2)
        live = move
    av = alpha.unsqueeze(-3).expand(b, p, count, n, a).gather(-1, ids[..., None]).squeeze(-1)
    bv = beta.unsqueeze(-3).expand(b, p, count, n, a).gather(-1, ids[..., None]).squeeze(-1)
    nz = ids != 0
    if rng is None:
        frac = (2 * av / (av + bv) - 1).clamp_min(0) * nz
    else:
        # Draw in the latent Beta space. The deterministic map gives a true
        # anchor-only atom for latent values at or below 1/2.
        with torch.no_grad():
            left = torch._standard_gamma(av, generator=rng)
            right = torch._standard_gamma(bv, generator=rng)
            x = (left / (left + right)).clamp(tiny, 1 - tiny)
            frac = (2 * x - 1).clamp_min(0) * nz
        dist = torch.distributions.Beta(av, bv, validate_args=False)
        joint_log = joint_log + (dist.log_prob(x) * nz).sum(-1)
        joint_entropy = joint_entropy + (dist.entropy() * nz).sum(-1)
    return PolicySample(ids, frac, joint_log / cap, joint_entropy / cap)


def imitation_loss(
    logits: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Imitate selected teacher anchors and the decision to stop after the final move."""
    shape = logits.shape
    scores = (logits[..., 1:] - logits[..., :1]).flatten(-2)
    support = logits[..., 1:].gt(-1e8).flatten(-2)
    positive = labels != 0
    target = fn.one_hot(labels, shape[-1])[..., 1:].flatten(-2).bool()
    probs, _ = _distribution(scores, support, 0.0)
    log_prob = probs.clamp_min(1e-7).log()
    n = positive.sum(-1)
    # Uniform target distribution over the unordered teacher action set.
    ranking = -(log_prob * target).sum(-1) / n.clamp_min(1)
    margins = (logits[..., 1:] - logits[..., :1]).amax(-1)
    useful = positive.any(-1)
    # Train stop using the same max-margin gate after masking teacher moves.
    stop_support = (support.reshape(*shape[:-1], shape[-1] - 1) & ~positive[..., None]).any(-1)
    stop = (margins + 2.4).masked_fill(~stop_support, -20).amax(-1)
    keep = (margins + 2.4).masked_fill(~positive, 20).amin(-1)
    gate_loss = fn.softplus(stop) + fn.softplus(-keep) * (n > 1)
    mean = alpha / (alpha + beta)
    selected = mean.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    residual = (((selected - 0.4).clamp_min(0).square()) * positive).sum(-1) / n.clamp_min(1)
    return ((ranking + 0.1 * gate_loss + 2 * residual) * useful).sum() / useful.sum().clamp_min(1)


def infer(
    model: TimingPolicy,
    engine: BatchEngine,
    group: NativeWitnesses,
    device: torch.device,
    cap: int,
    *,
    weights: np.ndarray | None = None,
    include_est: bool = True,
) -> dict[str, Any]:
    """Decode the specified preferences and, by default, include the shared EST endpoint."""
    raw, options = collate_features([group])
    x = {k: v.to(device) for k, v in raw.items()}
    grid = WEIGHTS if weights is None else weights
    if (
        grid.ndim != 1
        or not len(grid)
        or not np.isfinite(grid).all()
        or np.any((grid < 0) | (grid > 0.9))
    ):
        raise ValueError("Expected a nonempty finite inference grid in [0, 0.9]")
    prefs = torch.tensor(grid.copy(), device=device, dtype=torch.float32)[None]
    with torch.inference_mode():
        pred = sparse_policy(*model(x, prefs), count=1, cap=cap, rng=None)
        ids = pred.indices[0, :, 0].cpu().numpy()
        frac = pred.fraction[0, :, 0].cpu().numpy()
    if include_est:
        ids = np.pad(ids, ((1, 0), (0, 0)))
        frac = np.pad(frac, ((1, 0), (0, 0)))
    result = decode(engine, group, options[0], ids, frac)
    result["nonzero_moves"] = (ids != 0).sum(-1)
    return result


def rollout_loss(
    model: TimingPolicy,
    items: list[tuple[BatchEngine, NativeWitnesses]],
    *,
    device: torch.device,
    seed: int,
    cap: int,
    gamma: float,
    penalty: float,
    workers: int,
    scale: float,
    mixed: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run shared sparse exact rollouts and return centered PG and health counters."""
    groups = [g for _, g in items]
    raw, options = collate_features(groups)
    features = {k: v.to(device) for k, v in raw.items()}
    rng = torch.Generator(device=device).manual_seed(seed)
    prefs = torch.rand((len(items), 4), device=device, generator=rng) * 0.9
    prefs[:, 0], prefs[:, -1] = 0.9, 0.0
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
        logits, alpha, beta = model(features, prefs)
    pred = sparse_policy(logits.float(), alpha.float(), beta.float(), count=8, cap=cap, rng=rng)
    with torch.no_grad():
        pure = sparse_policy(
            logits.float(), alpha.float(), beta.float(), count=1, cap=cap, rng=None
        )
        pure_moves = (pure.indices != 0).sum(-1)
        dense_choice_rate = float((logits.argmax(-1) != 0).float().mean())
    ids, fraction = pred.indices.cpu().numpy(), pred.fraction.cpu().numpy()
    pref = prefs.cpu().numpy()
    scores, changed, fallback, positive = [], 0, 0, 0
    pure_changed = 0
    for i, (engine, group) in enumerate(items):
        n = group.problem.operation_count
        result = decode(
            engine,
            group,
            options[i],
            ids[i].reshape(-1, n),
            fraction[i].reshape(-1, n),
            workers=workers,
        )
        reward = relative_reward(group, result, np.repeat(pref[i], 8), gamma, penalty)
        est = group.fastest
        assert est is not None
        changed += int(np.any(np.abs(result["starts"] - est["starts"]) > 1e-9, axis=-1).sum())
        fallback += int(result["fell_back"].sum())
        positive += int((reward > 1e-9).sum())
        scores.append(reward.reshape(4, 8))
        deterministic = decode(
            engine,
            group,
            options[i],
            pure.indices[i, :, 0].cpu().numpy(),
            pure.fraction[i, :, 0].cpu().numpy(),
            workers=workers,
        )
        pure_changed += int(
            np.any(np.abs(deterministic["starts"] - est["starts"]) > 1e-9, axis=-1).sum()
        )
    target = torch.as_tensor(np.stack(scores), device=device, dtype=torch.float32)
    # Center once. Identical trajectories give exactly zero advantage.
    advantage = (target - target.mean(-1, keepdim=True)) * (8 / 7)
    advantage = torch.where(
        target.amax(-1, keepdim=True) == target.amin(-1, keepdim=True), 0, advantage
    )
    spread = float(advantage.square().mean().sqrt())
    policy_gradient = -(advantage / max(1e-4, scale) * pred.log_prob).mean()
    loss = policy_gradient - 0.005 * pred.entropy.mean()
    count = len(items) * 32
    assert math.isfinite(spread)
    return loss, {
        "reward_mean": float(target.mean()),
        "advantage_rms": spread,
        "changed_rate": changed / count,
        "pure_changed_rate": pure_changed / (len(items) * 4),
        "fallback_rate": fallback / count,
        "positive_reward_rate": positive / count,
        "moves_mean": float((ids != 0).sum(-1).mean()),
        "pure_move_rate": float((pure_moves > 0).float().mean()),
        "pure_moves_mean": float(pure_moves.float().mean()),
        "operation_argmax_nonzero_rate": dense_choice_rate,
        "zero_anchor_rate": float((ids == 0).mean()),
    }
