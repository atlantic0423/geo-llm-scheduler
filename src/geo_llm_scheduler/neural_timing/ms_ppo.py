"""Deterministic rollout accounting and per-proposal masked PPO objectives."""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, local_front
from geo_llm_scheduler.neural_timing.ms_policy import (
    BLOCK,
    EPSILON,
    HEADS,
    KINDS,
    NAMES,
    WORK_NAMES,
    CPUScorer,
    Draw,
    Mode,
    MSPolicy,
    MSProposer,
)
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial


def save_checkpoint(
    path: Path, model: MSPolicy, optimizer: torch.optim.Optimizer, state: dict[str, Any]
) -> None:
    """Atomically persist parameters, optimizer and the next deterministic step."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(
            {**state, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, stream
        )
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


@dataclass(frozen=True)
class WorkScale:
    """Frozen nonnegative per-size coefficients and reference block work."""

    coefficients: tuple[float, ...]
    reference: float

    def __post_init__(self) -> None:
        if (
            len(self.coefficients) != len(WORK_NAMES)
            or not all(math.isfinite(x) and x >= 0 for x in self.coefficients)
            or self.coefficients[0] <= 0
            or not (math.isfinite(self.reference) and self.reference > 0)
        ):
            raise ValueError("Invalid frozen work scale")


@dataclass(frozen=True)
class Episode:
    """Compact action, work and reward trajectory from one independent instance."""

    features: tuple[np.ndarray, ...]
    actions: tuple[Draw, ...]
    labels: tuple[Draw, ...]
    rewards: tuple[float, ...]
    work: tuple[tuple[int, ...], ...]
    seconds: tuple[float, ...]
    coverage: dict[str, int]
    outcomes: dict[str, int]
    audited: int


def guarded_search(
    problem: ProblemInstance, seed: int, proposer: MSProposer, budget: float, **kwargs: Any
) -> dict[str, Any]:
    """Use the same exact path and macro guard for rule, teacher, actor and deployment."""
    return search_spatial(
        problem,
        seed,
        budget,
        est_only=True,
        optimize_est=True,
        native_prescreen=False,
        protect_macro_parent_slots=True,
        spatial_proposer=proposer,
        retain_proposal_trace=False,
        defer_archive_diagnostics=True,
        **kwargs,
    )


def front_scores(frame: Frame, front: Sequence[Point], fastest: float) -> tuple[float, float]:
    """Compute fixed-reference HV and tight bills, including gains below the initial ideal."""
    rx, ry = frame.reference
    # Near-degenerate initial fronts still use a physical scale for improvements.
    sx = max(frame.span[0], 0.01 * max(1.0, abs(frame.low[0])))
    sy = max(frame.span[1], 0.01 * max(1.0, abs(frame.low[1])))
    floor = ry
    hv = 0.0
    for flow, bill in local_front(front):
        x = (flow - frame.low[0]) / sx
        y = (bill - frame.low[1]) / sy
        if x < rx and y < floor:
            hv += (rx - x) * (floor - y)
            floor = y
    costs = []
    for multiplier in (1.02, 1.05, 1.10):
        bill = min((b for f, b in front if f <= fastest * multiplier + 1e-9), default=math.inf)
        costs.append(min(ry, (bill - frame.low[1]) / sy))
    return hv / (rx * ry), -sum(costs) / len(costs)


def block_reward(
    previous: tuple[float, float],
    current: tuple[float, float],
    counts: Sequence[int],
    invalid: int,
    scale: WorkScale,
) -> float:
    """Score an exact block improvement per unit of deterministic work."""
    gain = current[0] - previous[0] + 0.25 * (current[1] - previous[1])
    weight = sum(a * b for a, b in zip(scale.coefficients, counts, strict=True))
    return (
        min(1.0, max(0.0, gain / max(1.0, weight / scale.reference))) - 0.02 * invalid / counts[0]
    )


def rollout(
    problem: ProblemInstance,
    seed: int,
    scorer: CPUScorer,
    mode: Mode,
    limit: int,
    scale: WorkScale,
    *,
    audit: bool = True,
) -> Episode:
    """Run fixed-draw exact search and measure deterministic block rewards."""
    policy = MSProposer(scorer, mode, horizon=limit, collect=True)
    work: list[list[int]] = []
    seconds: list[float] = []
    ends: list[Sequence[Point]] = []
    outcomes: Counter[str] = Counter()
    invalid: list[int] = []
    labels: list[Draw] = []
    draw_count = 0
    machines = len(problem.instances)
    regions = len(problem.regions)
    tariffs = sum(len(region.tariffs) for region in problem.regions)
    from time import perf_counter

    started: float | None = None

    def observe(row: dict[str, Any], front: list[Point]) -> None:
        nonlocal draw_count, started
        now = perf_counter()
        if draw_count % BLOCK == 0:
            work.append([0] * len(WORK_NAMES))
            ends.append(front)
            seconds.append(0.0)
            invalid.append(0)
        draw_count += 1
        exact = row.get("reward_exact", 0)
        if started is not None:
            seconds[-1] += now - started
        started = now
        for i, value in enumerate(
            (
                1,
                exact,
                row.get("exact_work_windows", 0),
                row.get("reward_library_points", 0),
                row.get("reward_archive_points", 0),
                row.get("reward_diagnostics", 0),
                exact * machines,
                exact * regions,
                exact * tariffs,
            )
        ):
            work[-1][i] += value
        outcome = row["outcome"]
        is_invalid = outcome in ("empty", "duplicate", "no_witness")
        outcomes[outcome] += 1
        outcomes["guard"] += int(row.get("parent_guard_rejected", False))
        invalid[-1] += int(is_invalid)
        ends[-1] = front
        policy.observe(row, front)
        if not is_invalid and policy.latest is not None:
            labels.append(policy.latest)

    result = guarded_search(
        problem, seed, policy, 86_400.0, max_proposals=limit, on_proposal=observe
    )
    if result["stop"] not in ("proposal_limit", "no_moves") or not draw_count:
        raise RuntimeError(f"Incomplete training episode: {result['stop']}")
    historical = result["initialization"]
    initial = local_front([tuple(p) for row in historical for p in row["rule_points"]])
    base = Frame.fit(list(initial))
    frame = Frame(base.low, base.span, (1.1, 1.1))
    last = front_scores(frame, initial, initial[0][0])
    rewards = []
    for counts, front, bad in zip(work, ends, invalid, strict=True):
        next_score = front_scores(frame, front, initial[0][0])
        rewards.append(block_reward(last, next_score, counts, bad, scale))
        last = next_score
    audited = 0
    if audit:
        for row in result["archive"]:
            score = evaluate(
                problem,
                Genotype(
                    tuple(row["ms"]), tuple(row.get("os", (i // 2 for i in range(len(row["ms"])))))
                ),
                Schedule(tuple(row["starts"])),
            )
            if not score.feasible or (score.flow, score.bill, score.tou, score.demand) != (
                row["flow"],
                row["bill"],
                row["tou"],
                tuple(row["demand"]),
            ):
                raise AssertionError("MS rollout archive differs from independent exact")
            audited += 1
    coverage: Counter[str] = Counter()
    coverage.update({k: v for k, v in policy.coverage.items() if "_label/" not in k})
    for action in labels:
        coverage[f"parent_label/{NAMES[action.heads[0].value]}"] += 1
        coverage[f"operator_label/{KINDS[action.heads[1].value]}"] += 1
    return Episode(
        tuple(policy.features),
        tuple(policy.draws),
        tuple(labels),
        tuple(rewards),
        tuple(map(tuple, work)),
        tuple(seconds),
        dict(coverage),
        dict(outcomes),
        audited,
    )


class Batch:
    """Flatten completed episodes while retaining masks and per-block credit."""

    def __init__(
        self,
        episodes: Sequence[Episode],
        device: torch.device,
        *,
        labels: bool,
    ) -> None:
        features: list[np.ndarray] = []
        draws: list[tuple[int, Draw]] = []
        lengths = []
        rewards: list[float] = []
        for episode in episodes:
            offset = len(features)
            lengths.append(len(episode.rewards))
            features.extend(episode.features[: len(episode.rewards)])
            draws.extend(
                (offset + d.block, d) for d in (episode.labels if labels else episode.actions)
            )
            rewards.extend(episode.rewards)
        if not draws:
            raise ValueError("No eligible PPO or BC actions")
        self.features = torch.as_tensor(np.stack(features), dtype=torch.float64, device=device)
        self.blocks = torch.tensor([b for b, _ in draws], device=device)
        self.macro = torch.tensor([a.macro for _, a in draws], device=device)
        self.old = torch.tensor(
            [a.mixed_logp for _, a in draws], device=device, dtype=torch.float64
        )
        self.exploration = torch.tensor(
            [sum(c.rule_logp for c in a.heads) for _, a in draws],
            device=device,
            dtype=torch.float64,
        )
        self.rewards = torch.tensor(rewards, device=device, dtype=torch.float64)
        self.lengths = lengths
        self.weights = torch.bincount(self.blocks)[self.blocks].reciprocal()
        self.weights /= self.weights.sum()
        self.heads: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        start = 0
        for h, width in enumerate(HEADS):
            ids = [i for i, (_, a) in enumerate(draws) if h < len(a.heads)]
            if ids:
                masks = np.zeros((len(ids), width), dtype=bool)
                chosen = []
                for i, row in enumerate(ids):
                    head = draws[row][1].heads[h]
                    masks[i, list(head.legal)] = True
                    chosen.append(head.value)
                self.heads.append(
                    (
                        torch.arange(start, start + width, device=device),
                        torch.tensor(ids, device=device),
                        torch.as_tensor(masks, device=device),
                        torch.tensor(chosen, device=device),
                    )
                )
            start += width

    def distribution(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute true joint log probability, mixed log probability and normalized actor entropy."""
        actor = torch.zeros_like(self.old)
        total_entropy = torch.zeros_like(actor)
        n_heads = torch.zeros_like(actor)
        for cols, rows, mask, values in self.heads:
            exact = logits[self.blocks[rows]][:, cols].masked_fill(~mask, -torch.inf)
            normalized = torch.log_softmax(exact, dim=-1)
            selected = normalized.gather(1, values[:, None]).squeeze(1)
            actor = actor.index_add(0, rows, selected)
            log_k = mask.sum(1).log()
            entropy = -(normalized.exp() * normalized.masked_fill(~mask, 0.0)).sum(1)
            total_entropy = total_entropy.index_add(0, rows, entropy / log_k.clamp_min(0.69))
            n_heads = n_heads.index_add(0, rows, (log_k > 0).to(actor.dtype))
        mixed = torch.logaddexp(actor + math.log1p(-EPSILON), self.exploration + math.log(EPSILON))
        return actor, mixed, total_entropy / n_heads.clamp_min(1.0)

    def advantages(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Block GAE with zero bootstrap on each episode boundary."""
        terms = values.detach().cpu().tolist()
        rewards = self.rewards.cpu().tolist()
        results = [0.0] * len(rewards)
        start = 0
        for length in self.lengths:
            nxt, gae = 0.0, 0.0
            for i in range(start + length - 1, start - 1, -1):
                delta = rewards[i] + 0.99 * nxt - terms[i]
                gae = delta + 0.99 * 0.95 * gae
                nxt, results[i] = terms[i], gae
            start += length
        raw = torch.as_tensor(results, dtype=values.dtype, device=values.device)
        wrapped = (
            (raw - raw.mean()) / raw.std(unbiased=False).clamp_min(1e-6) if len(raw) > 1 else raw
        )
        return wrapped[self.blocks], raw + values.detach()


def bc_step(model: MSPolicy, optimizer: torch.optim.Optimizer, batch: Batch) -> float:
    """Clone legal teacher actions while regularizing each active head."""
    actor, _, entropy = batch.distribution(model(batch.features)[0])
    loss = -(actor + 0.02 * entropy).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def ppo_update(
    model: MSPolicy,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    epochs: int,
) -> dict[str, float]:
    """Update the actor proposal-wise with one critic objective per block."""
    with torch.no_grad():
        initial, values = model(batch.features)
        old = batch.distribution(initial)[1]
        if not torch.allclose(old, batch.old, rtol=0.0, atol=1e-10):
            raise ValueError("Recorded CPU behavior and learner behavior probabilities disagree")
        advantage, targets = batch.advantages(values)
    stats = {
        "old_logp_max_error": float((old - batch.old).abs().max()),
        "advantage_rms": float(advantage.square().mean().sqrt()),
    }
    for epoch in range(epochs):
        logits, values = model(batch.features)
        _, logp, entropy = batch.distribution(logits)
        ratio = torch.exp(logp - old)
        if epoch == 0:
            initial_ratio = ratio.detach()
            if not torch.equal(initial_ratio, torch.ones_like(initial_ratio)):
                raise AssertionError("Initial policy ratio differs from one")
            stats.update(
                initial_ratio_min=float(initial_ratio.min()),
                initial_ratio_max=float(initial_ratio.max()),
            )
        surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        policy_loss = -(surrogate + 0.01 * entropy)
        critic = 0.5 * (values - targets).square().mean()
        loss = (policy_loss * batch.weights).sum() + critic
        for tag, rows in (("micro", ~batch.macro), ("macro", batch.macro)):
            stats[f"{tag}_count"] = float(rows.sum())
            if rows.any():
                component = policy_loss[rows].mean()
                grad = torch.autograd.grad(
                    component, tuple(model.body.parameters()), retain_graph=True
                )
                stats[f"{tag}_shared_grad"] = math.sqrt(
                    sum(float(g.detach().square().sum()) for g in grad)
                )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        stats["gradient_norm"] = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        )
        optimizer.step()
        with torch.no_grad():
            _, post, entropy = batch.distribution(model(batch.features)[0])
            delta = post - old
            for tag, rows in (("micro", ~batch.macro), ("macro", batch.macro)):
                if rows.any():
                    r = delta[rows]
                    stats[f"{tag}_kl"] = float((torch.expm1(r) - r).mean())
                    stats[f"{tag}_clip_frac"] = float(((r.exp() - 1).abs() > 0.2).double().mean())
                    stats[f"{tag}_entropy"] = float(entropy[rows].mean())
            if max(stats.get("micro_kl", 0.0), stats.get("macro_kl", 0.0)) > 0.02:
                break
    return stats
