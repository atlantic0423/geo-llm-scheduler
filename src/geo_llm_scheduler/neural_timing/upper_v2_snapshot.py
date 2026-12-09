"""Versioned in-process boundaries for exact spatial search."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, SkeletonCurve
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialFeedback
from geo_llm_scheduler.neural_timing.spatial_moves import Mutation

if TYPE_CHECKING:
    from geo_llm_scheduler.neural_timing.upper_v2_policy import (
        ControllerState,
        PreparedHead,
        UpperV2,
    )

SCHEMA = 1
_EXACT = (
    "bill4_exact_trials",
    "python_exact_checks",
    "custom_tail_exact",
    "native_prescreen_skipped",
)


def physical_fingerprint(problem: ProblemInstance) -> str:
    """Hash the immutable input, preserving original region and operation ordering."""
    encoded = json.dumps(asdict(problem), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class Boundary:
    """Read-only pre-draw view with immutable committed search values."""

    members: tuple[SkeletonCurve, ...]
    front: tuple[Point, ...]
    frame: Frame
    initial_frame: Frame
    draws: int
    exact: int


@dataclass(frozen=True)
class Commit:
    """Read-only view of one completed draw and its committed geometry."""

    boundary: Boundary
    retained: bool
    outcome: str
    operator: str | None


@dataclass
class EventCursor:
    """Logical frontier sink cursor, independent of the sink callable."""

    ordinal: int = 0
    exact: int = 0
    seconds: float = 0.0
    front: tuple[Point, ...] = ()

    def advance(self, row: dict[str, Any], exact: int) -> None:
        """Record the cursor after the sink accepts one committed event."""
        self.ordinal += 1
        self.exact = exact
        self.seconds = row["elapsed_s"]
        self.front = tuple(row["front"])


@dataclass(frozen=True)
class SearchLayout:
    """Run identity and exact representation of the seen key space."""

    problem: str
    seed: int
    capacity: int
    flags: tuple[tuple[str, object], ...]
    source: str
    seen_format: str | None
    operations: int
    machines: int

    @property
    def terminal_seed(self) -> int:
        """The RNG identity created on terminal entry in the frozen implementation."""
        return derive(self.seed, "step4-terminal")


@dataclass
class SearchSnapshot:
    """A complete, typed spatial boundary with one optional uncommitted transaction."""

    schema: int
    layout: SearchLayout
    stage: str
    stopped: str
    elapsed: float
    spatial_cutoff: float
    tail_deadline: float
    max_proposals: int | None
    spatial_exact_limit: int | None
    initial_elapsed: float | None
    last_report: float
    archive: Archive
    archive_front: list[Point]
    members: tuple[SkeletonCurve, ...]
    frame: Frame
    initial_frame: Frame
    seen: set[MS | bytes]
    pending: Mutation | None
    counts: Counter[str]
    initial: Counter[str]
    ops: dict[str, Counter[str]]
    families: dict[str, Counter[str]]
    seed_rows: list[dict[str, Any]]
    proposal_rows: list[dict[str, Any]]
    history: list[dict[str, Any]]
    k4_events: list[dict[str, Any]]
    init_rng: tuple[Any, ...]
    proposal_rng: tuple[Any, ...]
    macro_rng: tuple[Any, ...]
    feedback: SpatialFeedback | None
    controller: ControllerState | None
    sink: EventCursor
    terminal: dict[str, Any] | None = None

    @property
    def exact(self) -> int:
        """Derive the legacy exact counter from all of its components."""
        return sum(self.counts[key] for key in _EXACT)

    @property
    def completed_draws(self) -> int:
        """Return the completed draw count, excluding queued pending work."""
        return self.counts["proposal_draws"] - int(self.pending is not None)

    def clone(self) -> SearchSnapshot:
        """Deep copy all owned state and rebuild identity indexes on cloned members."""
        detached = copy(self)
        detached.archive = copy(self.archive)
        detached.archive._identities = {}
        result = deepcopy(detached)
        result.archive.identity_keys()
        return result


@dataclass(frozen=True)
class SpatialHooks:
    """Opt-in controller, boundary notifications and pause/capture overrides.

    A prepared/forced head is consumed at the first fresh dispatch of a clean
    block. Test and counterfactual sinks are independent callbacks owned by callers.
    Committed-state capture excludes unfinished draws for passive EST probes.
    """

    controller: UpperV2 | None = None
    capture: bool = False
    capture_reclaimed: bool = False
    observe_only: bool = False
    on_boundary: Callable[[Boundary], None] | None = None
    on_commit: Callable[[Commit], None] | None = None
    on_certified: Callable[[Sequence[Candidate]], None] | None = None
    forced: int | None = None
    prepared: PreparedHead | None = None
    future_seed: int | None = None
    source: str = "a0e4f634df63efd26f714d28b4e885ce49b9ea11"
    committed_state: bool = False
