"""Exact-reward policy-gradient primitives with explicit per-step random streams."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from geo_llm_scheduler.neural_timing.actions import FLOW_WEIGHTS, AnchorCatalogue
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.features import collate_features
from geo_llm_scheduler.neural_timing.model import TimingPolicy


@dataclass(frozen=True)
class PolicySample:
    """One sampled operation-wise anchor and continuous residual trajectory."""

    indices: torch.Tensor
    fraction: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor


def device_microbatch(total_gib: float) -> int:
    """Use conservative size defaults for the 8 GiB and 24 GiB GPU classes."""
    return 1 if total_gib < 12 else 2 if total_gib < 20 else 4


def policy_samples(
    logits: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    count: int,
    rng: torch.Generator,
) -> PolicySample:
    """Sample G independent actions with a zero-atom-masked Beta score function."""
    if count < 2:
        raise ValueError("Leave-one-out requires at least two trajectories")
    batch, preferences, operations, _ = logits.shape
    logp = logits.log_softmax(-1)
    probs = logp.exp()
    with torch.no_grad():
        # A short explicit prefix scan avoids the nondeterministic CUDA
        # cumsum used by torch.multinomial in PyTorch 2.5.
        cumulative: list[torch.Tensor] = []
        total = torch.zeros_like(probs[..., 0], dtype=torch.float64)
        for mass in probs.unbind(-1):
            total = total + mass
            cumulative.append(total)
        edges = torch.stack(cumulative[:-1], dim=-1)
        uniform = torch.rand(
            (batch, preferences, operations, count),
            device=probs.device,
            dtype=torch.float64,
            generator=rng,
        )
        threshold = uniform * total.unsqueeze(-1)
        ids = (threshold.unsqueeze(-1) >= edges.unsqueeze(-2)).sum(-1)
        ids = ids.permute(0, 1, 3, 2)
    gather = ids.transpose(-2, -1)
    a1 = alpha.gather(-1, gather).transpose(-2, -1)
    b1 = beta.gather(-1, gather).transpose(-2, -1)
    nonzero = ids != 0
    residual = torch.zeros_like(a1)
    residual_log = torch.zeros_like(a1)
    residual_entropy = torch.zeros_like(a1)
    if bool(nonzero.any()):
        shape_a, shape_b = a1[nonzero], b1[nonzero]
        with torch.no_grad():
            # Explicit generators on the two standard-gamma draws preserve
            # the Beta law without touching a global PyTorch random stream.
            left = torch._standard_gamma(shape_a, generator=rng)
            right = torch._standard_gamma(shape_b, generator=rng)
            x = (left / (left + right)).clamp(1e-6, 1 - 1e-6)
            residual[nonzero] = x
        dist = torch.distributions.Beta(shape_a, shape_b)
        residual_log[nonzero] = dist.log_prob(x)
        residual_entropy[nonzero] = dist.entropy()
    discrete_log = logp.gather(-1, gather).transpose(-2, -1)
    discrete_entropy = -(probs * logp).sum(-1).unsqueeze(2)
    return PolicySample(
        ids,
        residual,
        (discrete_log + residual_log).sum(-1),
        (discrete_entropy + residual_entropy).mean(-1),
    )


def execute_policy(
    engine: BatchEngine,
    group: NativeWitnesses,
    options: AnchorCatalogue,
    ids: np.ndarray,
    residual: np.ndarray,
    *,
    endpoint: bool,
    verify: str | list[int] = "none",
    cpp_workers: int = 1,
) -> dict[str, Any]:
    """Evaluate selected anchors with Decode readiness calculated inside the native heap."""
    ops = np.arange(options.starts.shape[0])
    absolute = options.starts[ops, ids]
    wait = options.residual_cap[ops, ids] * residual
    return engine.expand(
        group, wait, anchors=absolute, endpoint=endpoint, verify=verify, workers=cpp_workers
    )


def rewards(group: NativeWitnesses, out: dict[str, Any], prefs: np.ndarray) -> np.ndarray:
    """Normalized augmented Tchebycheff rewards from independently validated exact physics."""
    best = group.fastest
    if best is None:
        raise ValueError("Reward requires a feasible EST")
    f = out["flows"] / max(1.0, best["flow"])
    b = out["bills"] / max(1e-9, best["bill"])
    left, right = prefs * f, (1 - prefs) * b
    score = -(np.maximum(left, right) + 0.05 * (left + right))
    return np.where(out["fell_back"], score - 0.25, score)


def reinforce_loss(
    sample: PolicySample,
    outcome: torch.Tensor,
    *,
    entropy: float,
    scale: float,
) -> tuple[torch.Tensor, float]:
    """Apply a leave-one-out baseline and a previous-batch advantage scale."""
    g = outcome.shape[-1]
    if g < 2:
        raise ValueError("Leave-one-out baseline needs G >= 2")
    baseline = (outcome.sum(-1, keepdim=True) - outcome) / (g - 1)
    advantage = (outcome - baseline).detach()
    normalized = advantage / max(1e-4, scale)
    norm = max(1.0, math.sqrt(sample.indices.shape[-1]))
    loss = -(normalized * sample.log_prob).mean() / norm - entropy * sample.entropy.mean()
    return loss, float(advantage.square().mean().sqrt().cpu())


def training_loss(
    model: TimingPolicy,
    inputs: Sequence[tuple[BatchEngine, NativeWitnesses]],
    *,
    device: torch.device,
    seed: int,
    entropy: float,
    scale: float,
    trajectories: int = 8,
    preferences: int = 4,
    mixed: bool = True,
    audit: bool = False,
    cpp_workers: int = 1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one forward/exact-reward pass and return a REINFORCE loss for the caller."""
    groups = [g for _, g in inputs]
    raw, options = collate_features(groups)
    tensors = {k: v.to(device) for k, v in raw.items()}
    rng = torch.Generator(device=device).manual_seed(seed)
    weight = torch.rand((len(inputs), preferences), device=device, generator=rng)
    if preferences >= 4:
        weight[:, 0] = 1
        weight[:, -1] = 0
    bf16 = device.type == "cuda" and mixed and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        logits, alpha, beta = model(tensors, weight)
    sample = policy_samples(
        logits.float(), alpha.float(), beta.float(), count=trajectories, rng=rng
    )
    ids = sample.indices.cpu().numpy()
    fraction = sample.fraction.detach().cpu().numpy()
    prefs = weight.cpu().numpy()
    scores = []
    fallback = 0
    for i, ((engine, g), cat) in enumerate(zip(inputs, options, strict=True)):
        n = g.problem.operation_count
        result = execute_policy(
            engine,
            g,
            cat,
            ids[i].reshape(-1, n),
            fraction[i].reshape(-1, n),
            endpoint=False,
            verify=[0] if audit else "none",
            cpp_workers=cpp_workers,
        )
        scores.append(
            rewards(g, result, np.repeat(prefs[i], trajectories)).reshape(preferences, trajectories)
        )
        fallback += int(sum(result["fell_back"]))
    out = torch.as_tensor(np.stack(scores), device=device, dtype=torch.float32)
    loss, spread = reinforce_loss(sample, out, entropy=entropy, scale=scale)
    return loss, {
        "reward_mean": float(out.mean()),
        "spread": spread,
        "fallback_rate": fallback / (len(inputs) * preferences * trajectories),
        "zero_anchor_rate": float((sample.indices == 0).float().mean()),
    }


def inference(
    model: TimingPolicy,
    engine: BatchEngine,
    group: NativeWitnesses,
    device: torch.device,
) -> dict[str, Any]:
    """Use deterministic argmax and Beta mean with the shared EST endpoint slot."""
    raw, options = collate_features([group])
    tensors = {k: v.to(device) for k, v in raw.items()}
    weights = torch.tensor(FLOW_WEIGHTS.copy(), dtype=torch.float32, device=device)[None, :]
    with torch.inference_mode():
        logits, alpha, beta = model(tensors, weights)
        ids = logits.argmax(-1)
        avg = alpha / (alpha + beta)
        res = avg.gather(-1, ids[..., None]).squeeze(-1).cpu().numpy()[0]
        chosen = ids.cpu().numpy()[0]
        return execute_policy(engine, group, options[0], chosen, res, endpoint=True)
