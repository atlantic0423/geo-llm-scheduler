"""One concrete block-head decision with three same-menu scoring arms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from random import Random
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, SkeletonCurve
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal
from geo_llm_scheduler.neural_timing.upper_v2_candidates import (
    BLOCK,
    CandidateMenu,
    Option,
    Parent,
    select_parents,
)
from geo_llm_scheduler.neural_timing.upper_v2_features import (
    FeatureEncoder,
    MenuFeatures,
    Observations,
    UtilityFrame,
)

EPSILON = 0.05


def mixed_logp(logits: Tensor) -> Tensor:
    """Compute stable float64 log probabilities on the deduplicated support."""
    if logits.ndim != 1 or logits.dtype != torch.float64 or not len(logits):
        raise ValueError("Expected nonempty float64 legal logits")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite upper-v2 action score")
    if len(logits) == 1:
        return logits * 0.0
    log_policy = torch.log_softmax(logits, dim=0)
    return torch.logaddexp(
        log_policy + math.log1p(-EPSILON),
        torch.full_like(log_policy, math.log(EPSILON) - math.log(len(logits))),
    )


class Scorer(Protocol):
    """Return logits on an immutable legal menu."""

    def logits(self, features: MenuFeatures) -> Tensor:
        """Return one score for each physical option."""
        ...


class PurePriorA:
    """Frozen physical assignment prior from §5."""

    def logits(self, features: MenuFeatures) -> Tensor:
        """Score each concrete option using its actual parent and operation shifts."""
        p = features.parents[list(features.option_parents)]
        o = features.options
        macro = o[:, 2:6].sum(axis=1)
        logits = (
            0.20 * p[:, 0]
            + 0.35 * p[:, 1]
            + 0.25 * p[:, 2]
            - 0.70 * np.tanh(o[:, 10])
            - 0.45 * np.tanh(o[:, 11])
            - 0.40 * np.tanh(o[:, 7])
            + 0.10 * o[:, 12]
            + 0.20 * (2 * o[:, 13] - 1)
            - macro * (0.15 + 0.35 * features.global_vector[11])
        )
        return torch.from_numpy(logits)


class NewPoolZero:
    """Uniform physical-menu control with the same shared candidate generator."""

    def logits(self, features: MenuFeatures) -> Tensor:
        """Return an exact zero logit for each legal, deduplicated option."""
        return torch.zeros(len(features.options), dtype=torch.float64)


class _Linear(nn.Module):
    def __init__(
        self, inputs: int, width: int, rng: torch.Generator, *, zero: bool = False
    ) -> None:
        super().__init__()
        if zero:
            weight = torch.zeros((width, inputs), dtype=torch.float64)
            bias = torch.zeros(width, dtype=torch.float64)
        else:
            bound = inputs**-0.5
            weight = torch.empty((width, inputs), dtype=torch.float64).uniform_(
                -bound, bound, generator=rng
            )
            bias = torch.empty(width, dtype=torch.float64).uniform_(-bound, bound, generator=rng)
        self.weight, self.bias = nn.Parameter(weight), nn.Parameter(bias)

    def forward(self, values: Tensor) -> Tensor:
        return nn.functional.linear(values, self.weight, self.bias)


class ResidualRLPolicy(nn.Module):
    """Separate actor and critic parameters, including independent region encoders."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        rng = torch.Generator(device="cpu").manual_seed(derive(seed, "upper-v2", "weights") % 2**63)
        self.actor_region = _Linear(9, 16, rng)
        self.actor_parent = nn.Sequential(
            _Linear(34, 32, rng), nn.Tanh(), _Linear(32, 32, rng), nn.Tanh()
        )
        self.actor_option = nn.Sequential(
            _Linear(72, 16, rng), nn.Tanh(), _Linear(16, 1, rng, zero=True)
        )
        self.critic_region = _Linear(9, 16, rng)
        self.critic = nn.Sequential(
            _Linear(44, 32, rng), nn.Tanh(), _Linear(32, 32, rng), nn.Tanh(), _Linear(32, 1, rng)
        )

    def logits(self, features: MenuFeatures) -> Tensor:
        """Evaluate only the actor and add its bounded residual to the frozen prior."""
        region = torch.tensor(features.regions, device=self.actor_region.weight.device)
        global_vector = torch.tensor(features.global_vector, device=region.device)
        parents = torch.tensor(features.parents, device=region.device)
        options = torch.tensor(features.options, device=region.device)
        owner = list(features.option_parents)
        weights = torch.tensor(features.contrast_weights, device=region.device)
        embedded = self.actor_region(region).tanh()
        parent_context = self.actor_parent(
            torch.cat((global_vector.expand(len(parents), -1), embedded.mean(dim=1)), dim=-1)
        )
        contrast = torch.einsum("kr,krc->kc", weights, embedded[owner])
        u = self.actor_option(
            torch.cat((parent_context[owner], parents[owner], options, contrast), dim=-1)
        )
        return PurePriorA().logits(features).to(region.device) + 2 * (u.squeeze(-1) / 2).tanh()

    def value(self, features: MenuFeatures) -> Tensor:
        """Evaluate the independent critic on one pre-decision state."""
        device = self.critic_region.weight.device
        regions = torch.tensor(features.regions, device=device)
        parents = torch.tensor(features.parents, device=device)
        global_vector = torch.tensor(features.global_vector, device=device)
        hidden = self.critic_region(regions).tanh().mean(dim=1).mean(dim=0)
        return self.critic(torch.cat((global_vector, hidden, parents.mean(dim=0)))).squeeze()


@dataclass(frozen=True)
class PreparedHead:
    """A scorer-independent flat menu and the actual pre-decision inputs."""

    parents: tuple[Parent, ...]
    menu: tuple[Option, ...]
    features: MenuFeatures | None
    boundary: tuple[int, int, int, Frame, tuple[SkeletonCurve, ...], tuple[Point, ...]]


@dataclass(frozen=True)
class Decision:
    """Frozen chosen index and behavior distribution for one complete block."""

    head: PreparedHead
    action: int
    logp: float
    all_logp: tuple[float, ...]
    entropy: float
    forced: bool

    @property
    def actor_eligible(self) -> bool:
        """Whether this is a stochastic on-policy actor training row."""
        return not self.forced and len(self.head.menu) > 1

    def ratio(self, scorer: Scorer) -> Tensor:
        """Recompute PPO importance weight on the stored legal support."""
        if self.forced:
            raise ValueError("Counterfactual choices are not on-policy samples")
        if not self.actor_eligible:
            return torch.ones((), dtype=torch.float64)
        assert self.head.features is not None
        return (mixed_logp(scorer.logits(self.head.features))[self.action] - self.logp).exp()


def choose(head: PreparedHead, scorer: Scorer, rng: Random, forced: int | None = None) -> Decision:
    """Consume one uniform variate, also on a forced or singleton decision."""
    k = len(head.menu)
    if forced is not None and not 0 <= forced < k:
        raise ValueError("Forced action is absent from the frozen legal menu")
    uniform = rng.random()
    if k == 1:
        return Decision(head, 0, 0.0, (0.0,), 0.0, forced is not None)
    assert head.features is not None
    with torch.no_grad():
        logits = mixed_logp(scorer.logits(head.features))
        probs = logits.exp()
        entropy = float(-(probs * logits).sum()) / math.log(k)
        all_logp = tuple(float(value) for value in logits)
        cdf = probs.cumsum(dim=0).tolist()
    index = (
        forced if forced is not None else next((i for i, v in enumerate(cdf) if v > uniform), k - 1)
    )
    return Decision(head, index, all_logp[index], all_logp, entropy, forced is not None)


@dataclass(frozen=True)
class ControllerState:
    """Search-owned controller state, independent of model weights and sinks."""

    candidate_seed: int
    scoring_rng: tuple[Any, ...]
    continuation_rng: tuple[Any, ...]
    observations: Observations
    initial: UtilityFrame
    latest: Decision | None
    draw_scale: int
    exact_scale: int
    scorer_fingerprint: str


class UpperV2:
    """Opt-in estimator-free controller for the normal exact search transaction."""

    def __init__(
        self,
        scorer: Scorer,
        *,
        draw_scale: int = 1024,
        exact_scale: int = 1024,
    ) -> None:
        self.scorer = scorer
        self.draw_scale, self.exact_scale = draw_scale, exact_scale
        self.latest: Decision | None = None

    def initialize(
        self,
        problem: ProblemInstance,
        seed: int,
        members: Sequence[SkeletonCurve],
        exact: int,
    ) -> None:
        """Initialize a new search controller and its three explicit random streams."""
        self.candidates = CandidateMenu(problem)
        self.features = FeatureEncoder(self.candidates, self.draw_scale, self.exact_scale)
        self.initial = UtilityFrame.fit([p for c in members for p in c.points])
        self.observations = Observations(members, exact)
        self.latest = None
        self.rekey(seed)

    def rekey(self, seed: int) -> None:
        """Start future counterfactual streams from a shared replica seed."""
        self.candidate_seed = derive(seed, "upper-v2", "candidate")
        self.scoring_rng = Random(derive(seed, "upper-v2", "scoring"))
        self.continuation_rng = Random(derive(seed, "upper-v2", "continuation"))

    def prepare(
        self,
        members: Sequence[SkeletonCurve],
        front: Sequence[Point],
        frame: Frame,
        d: int,
        exact: int,
    ) -> PreparedHead:
        """Build the single physical menu for a clean block boundary."""
        if d % BLOCK:
            raise ValueError("An upper-v2 head must start on a 32-proposal boundary")
        parents, gap, diversity = select_parents(members)
        menu = self.candidates.build(parents, d // BLOCK, self.candidate_seed)
        features = None
        if menu[0].child is not None:
            features = self.features.build(
                members,
                front,
                frame,
                self.initial,
                d,
                exact,
                self.observations,
                parents,
                gap,
                diversity,
                menu,
            )
        return PreparedHead(
            parents,
            menu,
            features,
            (d, exact, self.candidate_seed, frame, tuple(members), tuple(front)),
        )

    def propose(
        self,
        members: Sequence[SkeletonCurve],
        front: Sequence[Point],
        frame: Frame,
        d: int,
        exact: int,
        *,
        forced: int | None = None,
        head: PreparedHead | None = None,
    ) -> SpatialProposal:
        """Choose a concrete head or run a frozen uniform-parent micro continuation."""
        if d % BLOCK:
            if forced is not None or head is not None:
                raise ValueError("Forcing a continuation action would change the action space")
            return self.candidates.continuation(members, self.continuation_rng)
        if head is not None and head.boundary != (
            d,
            exact,
            self.candidate_seed,
            frame,
            tuple(members),
            tuple(front),
        ):
            raise ValueError("Prepared head does not identify the active boundary")
        prepared = head or self.prepare(members, front, frame, d, exact)
        self.latest = choose(prepared, self.scorer, self.scoring_rng, forced)
        return prepared.menu[self.latest.action].proposal

    def _fingerprint(self) -> str:
        from hashlib import sha256

        digest = sha256(type(self.scorer).__qualname__.encode())
        if isinstance(self.scorer, nn.Module):
            for name, value in self.scorer.state_dict().items():
                digest.update(name.encode())
                digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def state(self) -> ControllerState:
        """Capture live ages, observations, latest decision and all three RNG streams."""
        return deepcopy(
            ControllerState(
                self.candidate_seed,
                self.scoring_rng.getstate(),
                self.continuation_rng.getstate(),
                self.observations,
                self.initial,
                self.latest,
                self.draw_scale,
                self.exact_scale,
                self._fingerprint(),
            )
        )

    def restore(
        self,
        problem: ProblemInstance,
        state: ControllerState,
        *,
        counterfactual: bool = False,
    ) -> None:
        """Restore the controller, allowing a new scorer only for an explicit fork."""
        if (self.draw_scale, self.exact_scale) != (state.draw_scale, state.exact_scale) or (
            not counterfactual and self._fingerprint() != state.scorer_fingerprint
        ):
            raise ValueError("Upper-v2 controller configuration differs from its snapshot")
        self.candidates = CandidateMenu(problem)
        self.features = FeatureEncoder(self.candidates, self.draw_scale, self.exact_scale)
        state = deepcopy(state)
        self.initial, self.latest, self.observations = (
            state.initial,
            state.latest,
            state.observations,
        )
        self.candidate_seed = state.candidate_seed
        self.scoring_rng, self.continuation_rng = Random(0), Random(0)
        self.scoring_rng.setstate(state.scoring_rng)
        self.continuation_rng.setstate(state.continuation_rng)
