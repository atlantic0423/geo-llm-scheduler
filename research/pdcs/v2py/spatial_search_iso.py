"""Step 3 steady-state spatial search and its independent exact archive."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence, Set
from dataclasses import asdict, dataclass, replace
from struct import Struct
from time import perf_counter
from typing import TYPE_CHECKING, Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.neural_timing.actions import FLOW_WEIGHTS
from geo_llm_scheduler.neural_timing.batch import NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import (
    CertifiedSkeletonCurve,
    Frame,
    LibraryChoice,
    Point,
    SkeletonCurve,
    local_front,
    update_library,
)
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.rule_curve import rule_curve
from geo_llm_scheduler.neural_timing.second_est import (
    SecondEST,
    SecondESTMode,
    SecondESTScreen,
    admit_second_est,
)
from geo_llm_scheduler.neural_timing.space_policy import (
    MacroSelector,
    RegionSignal,
    RegionTransfer,
    SpatialFeedback,
    SpatialProposer,
)
from geo_llm_scheduler.neural_timing.spatial_lns import ParentCertificate
from geo_llm_scheduler.neural_timing.spatial_moves import (
    OPERATORS,
    Mutation,
    SpatialDomain,
    initial_skeletons,
)
from geo_llm_scheduler.neural_timing.terminal_refine import (
    extend_terminal_refinement,
    refine_archive,
)
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, close, less

from ..oneb import row as exact_row
from ..protocol import COMMON_CAPS, hv, physical_id
from .canonical import CanonicalMachines, machine_groups
from .engine import PythonBatchEngine as BatchEngine
from .pulse import DualPulse
from .shadow_pulse import ShadowPulse

if TYPE_CHECKING:
    from geo_llm_scheduler.neural_timing.upper_v2_snapshot import (
        Boundary,
        SearchSnapshot,
        SpatialHooks,
    )

Supplement = Callable[[BatchEngine, NativeWitnesses], dict[str, Any]]
TerminalPass = Callable[
    [ProblemInstance, Archive, random.Random, Callable[[], float], float],
    tuple[Archive, dict[str, Any], list[dict[str, Any]]],
]
_SPATIAL_BUDGET_FRACTION = 0.95
K4_SLOTS = (0, 1, 10, 19)
K4_INTERVAL = 16
K4_FLOW_RATIO = 1.02
K4_BILL_RATIO = 1.02
_OS_PROBE_INTERVAL = 8
_PRESCREEN_AUDIT_INTERVAL = 32


@dataclass(frozen=True)
class ActorCheckpoint:
    """Read-only actor fork identity at a selected clean proposal boundary."""

    archive: tuple[Candidate, ...]
    members: tuple[SkeletonCurve, ...]
    seen_count: int
    stagnant_ms: int


@dataclass(frozen=True)
class OrderABoundary:
    """Committed pre-draw state for an opt-in deterministic mode switch."""

    archive: Sequence[Candidate]
    front: Sequence[Point]
    members: tuple[SkeletonCurve, ...]
    seen: Set[MS | bytes]
    frame: Frame
    draws: int


OrderABoundaryHook = Callable[[OrderABoundary, random.Random, random.Random], SecondESTMode]


class _Deadline(TimeoutError):
    pass


def regional_signals(domain: SpatialDomain) -> tuple[RegionSignal, ...]:
    """Use a phase-weighted dynamic range for the routing state in varfreq mode."""
    p = domain.problem
    exposure = dict.fromkeys(domain.routing_regions, 0.)
    for i, m in enumerate(p.instances):
        if m.region not in exposure:
            continue
        if p.power_model.legacy:
            dynamic = m.active_kw-m.idle_kw
        else:
            loads = [p.load_kw(o, i) for o in range(p.operation_count) if o % 2 in m.phases]
            dynamic = p.floor_kw(i) + sum(loads)/max(1, len(loads))
        exposure[m.region] += dynamic
    signals = []
    for r in domain.routing_regions:
        rg = p.regions[r]
        prices = [t.price for t in rg.tariffs]
        hi = max(prices)
        signals.append(RegionSignal(r, domain.region_tariff_proxy[r],
                                    (hi-min(prices))/hi if hi else 0.,
                                    rg.demand_rate, exposure[r]*rg.demand_rate))
    return tuple(signals)


def _digest(ms: MS | None) -> str | None:
    if ms is None:
        return None
    return hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest()


def _serialize(c: Candidate) -> dict[str, Any]:
    result = c.evaluation
    row = {
        "ms": c.genotype.ms,
        "starts": c.schedule.starts,
        "origin": c.origin,
        "flow": result.flow,
        "bill": result.bill,
        "tou": result.tou,
        "demand": result.demand,
    }
    if c.origin.startswith("os_ssgs:") or any(j != i // 2 for i, j in enumerate(c.genotype.os)):
        row["os"] = c.genotype.os
    return row


def _objectives(archive: Archive) -> list[tuple[float, float]]:
    return list(local_front([c.evaluation.objectives for c in archive.members]))


def _competitive_est(
    points: list[tuple[float, float]], flow: float, bill: float
) -> tuple[bool, float | None]:
    cap = K4_FLOW_RATIO * flow
    lower = min((b for f, b in points if f <= cap + TOL.time), default=None)
    return lower is None or bill <= K4_BILL_RATIO * lower + TOL.cost, lower


def _strictly_better(left: Point, right: Point) -> bool:
    # Require separation in both units, including around archive tolerance ties.
    return less(left[0], right[0], TOL.time) and less(left[1], right[1], TOL.cost)


def _prescreen_library_rejection(
    members: tuple[SkeletonCurve, ...], child: SkeletonCurve, frame: Frame, capacity: int
) -> LibraryChoice | None:
    point = child.points[0]
    projected = frame.project(point)
    if len(members) < capacity or not all(
        less(x, ref, TOL.scalar) for x, ref in zip(projected, frame.reference, strict=True)
    ):
        return None
    # Two distinct owners already cover the point. It cannot change either
    # minimum in the HV sweep, even if its objectives move within tolerance.
    first = (m for m in members if any(_strictly_better(p, point) for p in m.points))
    if next(first, None) is None or next(first, None) is None:
        return None
    choice = update_library(members, child, frame, capacity, vectorized_distance=True)
    if (
        choice.removed == child.ms
        and choice.frame == frame
        and len(members) not in choice.protected
    ):
        return choice
    return None


def search_spatial(
    problem: ProblemInstance,
    seed: int,
    budget_seconds: float,
    *,
    supplement: Supplement | None = None,
    started_at: float | None = None,
    clock: Callable[[], float] = perf_counter,
    capacity: int = 16,
    max_proposals: int | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    terminal_polish: bool = False,
    terminal_fork: bool = False,
    polish_first: bool = False,
    est_only: bool = False,
    selective_k4: bool = False,
    spatial_proposer: SpatialProposer | None = None,
    terminal_pass: TerminalPass | None = None,
    reclaim_tail: bool = False,
    spatial_exact_limit: int | None = None,
    diagnostic_tail_seconds: float = 45.0,
    macro_selector: MacroSelector | None = None,
    protect_macro_parent_slots: bool = False,
    optimize_est: bool = False,
    extra_os: bool = False,
    native_prescreen: bool = False,
    selective_os: bool = False,
    single_os: bool = False,
    os_library: bool = True,
    second_est_mode: SecondESTMode = "off",
    second_est_screen: SecondESTScreen | None = None,
    order_a_boundary: OrderABoundaryHook | None = None,
    certified_by_ms: dict[MS, ParentCertificate] | None = None,
    actor_checkpoint: tuple[int, Callable[[ActorCheckpoint], None]] | None = None,
    on_proposal: Callable[[dict[str, Any], list[Point]], None] | None = None,
    retain_proposal_trace: bool = True,
    defer_archive_diagnostics: bool = False,
    on_front_change: Callable[[dict[str, Any]], None] | None = None,
    compact_seen: bool = False,
    upper_hooks: SpatialHooks | None = None,
    resume: SearchSnapshot | None = None,
    capture_post_pass1: bool = False,
    capture_pre_terminal: bool = False,
    committed_terminal_prefix: bool = False,
    on_archive_admission: Callable[[str, float, Candidate], None] | None = None,
    reclaim_chained_a7: bool = False,
    chained_a7_seconds: float | None = None,
    resume_pass1: bool = False,
    dual_witness: str = "off",
    canonical_seen: bool = False,
    spatial_fraction: float = _SPATIAL_BUDGET_FRACTION,
    pulse: DualPulse | None = None,
) -> dict[str, Any]:
    """Search legal MS with rule-curve survival and optional exact archive supplementation.

    The clock starts before initialization. Only complete transactions admitted
    before the spatial cutoff contribute to the final archive and parent library.
    An optional fork computes that prefix once and runs two independently
    timed suffixes. A partially evaluated proposal is resumed from scratch
    in the continuation suffix without drawing a new proposal.

    An EST diagnostic can stop the prefix at a logical exact count, including
    initialization, then reserve a fixed wall-clock window for the usual tail.
    on_proposal receives the completed draw and current exact front.
    Disable retain_proposal_trace to stream instead of retaining draw records.
    An explicit deferred diagnostics flag leaves materialization to the custom tail.
    The optional zero-contribution parent guard applies only to macro proposals
    from either selector. Every evaluated candidate still competes for the archive.
    The EST optimization defers wait diagnostics and vectorizes library ties.
    Extra OS witnesses join the archive and the MS curve after frozen initialization.
    Selective OS only competes for the archive on a fixed sparse cadence.
    Native screening only skips strict rejections, keeping logical evaluation counts.
    A front-change callback streams exact history instead of retaining it.
    Compact deduplication preserves exact equality with reversible packed machine IDs.
    Single OS adds an exact-certified phase-first witness, optionally only to the archive.
    An optional empty certificate map is populated only for live parent skeletons.\n    An actor checkpoint observes a single specified proposal boundary.
    Upper-v2 hooks opt into block-head decisions and a typed spatial snapshot.
    Second EST reuses an exported witness, with independent archive and owner-library admission.
    Order A may switch future admissions at a clean, committed pre-draw boundary.
    Capture mode pauses before terminal work. Resume uses the saved logical clock.
    A committed terminal prefix rolls back an incomplete draw before handoff.
    """
    controller = None if upper_hooks is None else upper_hooks.controller
    committed_state = committed_terminal_prefix or (
        upper_hooks is not None and upper_hooks.committed_state
    )
    active_controller = (
        controller if upper_hooks is not None and not upper_hooks.observe_only else None
    )
    post_pass1 = resume is not None and resume.stage == "post-pass1"
    pre_terminal = resume is not None and resume.stage == "pre-terminal"
    terminal_boundary = capture_post_pass1 or post_pass1 or capture_pre_terminal or pre_terminal
    if committed_terminal_prefix and not terminal_polish:
        raise ValueError("A committed terminal prefix requires terminal polishing")
    if capture_pre_terminal and (capture_post_pass1 or resume is not None):
        raise ValueError("Select a single fresh terminal capture boundary")
    if on_archive_admission is not None and (
        not terminal_boundary or extra_os or selective_os or not est_only
    ):
        raise ValueError("Admission audit requires the single EST terminal fork")
    if terminal_boundary and (
        not est_only
        or not terminal_polish
        or not reclaim_tail
        or terminal_fork
        or upper_hooks is not None
        or spatial_proposer is not None
        or on_front_change is not None
        or on_proposal is not None
        or (on_progress is not None and not committed_terminal_prefix)
        or second_est_mode != "off"
        or order_a_boundary is not None
        or certified_by_ms is not None
        or single_os
        or spatial_exact_limit is not None
        or (capture_post_pass1 and resume is not None)
    ):
        raise ValueError("Post-Pass-1 forks require the self-contained terminal research path")
    if (reclaim_chained_a7 or resume_pass1 or chained_a7_seconds is not None) and not post_pass1:
        raise ValueError("Terminal fork controls require a Pass 1 snapshot")
    if (resume_pass1 and reclaim_chained_a7) or (
        chained_a7_seconds is not None and not reclaim_chained_a7
    ):
        raise ValueError("Select one terminal continuation")
    traced_observation = on_proposal is not None or upper_hooks is not None
    if resume is not None and upper_hooks is None and not terminal_boundary:
        raise ValueError("Resume requires explicit spatial boundary hooks")
    if upper_hooks is not None:
        if committed_state and (
            not upper_hooks.capture
            or upper_hooks.controller is not None
            or order_a_boundary is not None
            or terminal_polish
            or second_est_mode != "off"
            or (resume is not None and resume.pending is not None)
        ):
            raise ValueError("Committed-state capture requires a clean, passive EST search")
        if upper_hooks.future_seed is not None and upper_hooks.forced is None:
            raise ValueError("A future replica seed requires a forced block head")
        if upper_hooks.capture_reclaimed and (not upper_hooks.capture or not reclaim_tail):
            raise ValueError("A reclaimed snapshot requires capture and tail reclamation")
        if (
            not est_only
            or terminal_fork
            or extra_os
            or selective_os
            or native_prescreen
            or single_os
            or certified_by_ms is not None
        ):
            raise ValueError("Upper-v2 hooks require the single-EST research path")
        if spatial_proposer is not None or (macro_selector is not None and active_controller):
            raise ValueError("Upper-v2 hooks do not replace another active proposer")
        if active_controller is None and (
            upper_hooks.prepared is not None or upper_hooks.forced is not None
        ):
            raise ValueError("A forced or prepared head requires an active upper-v2 controller")
    if not math.isfinite(budget_seconds) or budget_seconds <= 0 or not 2 <= capacity <= 16:
        raise ValueError("Positive finite budget and pool capacity from 2 to 16 required")
    if max_proposals is not None and max_proposals < 0:
        raise ValueError("Proposal cap must be nonnegative")
    if terminal_fork and terminal_polish:
        raise ValueError("Single terminal polishing and a shared-prefix fork are distinct modes")
    if polish_first and not terminal_fork:
        raise ValueError("Polish-first order requires a shared-prefix fork")
    if est_only and supplement is not None:
        raise ValueError("EST-only search does not support a learning supplement")
    if selective_k4 and (est_only or supplement is not None or terminal_fork):
        raise ValueError("Selective K4 requires its own rule-only search arm")
    if (
        spatial_proposer is not None
        or macro_selector is not None
        or terminal_pass is not None
        or reclaim_tail
    ) and (
        not est_only
        or terminal_fork
        or ((terminal_pass is not None or reclaim_tail) and not terminal_polish)
    ):
        raise ValueError("Space policy and custom tail require a compatible EST search")
    if spatial_exact_limit is not None and (
        spatial_exact_limit <= capacity
        or not est_only
        or not terminal_polish
        or not math.isfinite(diagnostic_tail_seconds)
        or diagnostic_tail_seconds <= 0
    ):
        raise ValueError("An exact-budget diagnostic requires an EST prefix and a positive tail")
    if macro_selector is not None and spatial_proposer is not None:
        raise ValueError("A state selector requires exclusive action selection")
    if (
        protect_macro_parent_slots
        and spatial_proposer is None
        and macro_selector is None
        and active_controller is None
    ):
        raise ValueError("The parent guard requires a macro policy")
    if (optimize_est or extra_os) and (not est_only or terminal_fork):
        raise ValueError("Optimized scoring and extra OS witnesses require the EST research path")
    if defer_archive_diagnostics and (
        not optimize_est or (terminal_polish and terminal_pass is None)
    ):
        raise ValueError("Deferred diagnostics require optimized EST and a compatible custom tail")
    if (native_prescreen or selective_os) and (not optimize_est or extra_os):
        raise ValueError("The independent switches require optimized single-EST search")
    if single_os and (
        not est_only or extra_os or selective_os or native_prescreen or terminal_fork
    ):
        raise ValueError("Single OS requires the independent exact EST research path")
    if second_est_mode not in ("off", "archive", "tight_lib", "lib"):
        raise ValueError("Unknown second EST mode")
    order_a = second_est_mode != "off" or order_a_boundary is not None
    if (order_a or second_est_screen is not None) and (
        not est_only
        or not optimize_est
        or single_os
        or extra_os
        or selective_os
        or native_prescreen
        or terminal_polish
        or terminal_fork
        or upper_hooks is not None
    ):
        raise ValueError("Order A requires the independent optimized EST path")
    if dual_witness not in ("off","archive","lib"):
        raise ValueError("Unknown dual-witness mode")
    if dual_witness!="off" and (not est_only or not optimize_est or order_a
                                or single_os or extra_os or selective_os or native_prescreen):
        raise ValueError("Dual EST requires isolated optimized EST")
    if not os_library and not single_os and dual_witness!="archive":
        raise ValueError("Archive-only single OS requires single_os")
    if actor_checkpoint is not None and (spatial_proposer is None or actor_checkpoint[0] < 0):
        raise ValueError("An actor checkpoint needs a proposer and a nonnegative draw")
    if certified_by_ms:
        raise ValueError("The live parent certificate map must start empty")
    track_ms = single_os or certified_by_ms is not None
    certificates: dict[MS, ParentCertificate] = {} if certified_by_ms is None else certified_by_ms
    if terminal_fork and (on_front_change is not None or compact_seen or track_ms):
        raise ValueError("The shared-prefix fork requires materialized history and skeletons")
    extended_trace = spatial_proposer is not None or terminal_pass is not None or reclaim_tail
    policy_trace = (
        spatial_exact_limit is not None or macro_selector is not None or protect_macro_parent_slots
    )
    policy_trace = policy_trace or upper_hooks is not None
    extended_trace = extended_trace or policy_trace
    began = clock() if started_at is None else started_at
    spatial_cutoff = (
        budget_seconds * spatial_fraction
        if terminal_polish or terminal_fork
        else budget_seconds
    )

    tail_started: float | None = None
    tail_offset = 0.0

    resume_offset = 0.0

    def elapsed() -> float:
        if tail_started is not None:
            return tail_offset + (clock() - tail_started)
        now = clock() - began
        return now if resume is None else resume_offset + now

    def check() -> None:
        if elapsed() >= spatial_cutoff:
            raise _Deadline

    counts: Counter[str] = Counter()
    initial: Counter[str] = Counter()
    ops: dict[str, Counter[str]] = defaultdict(Counter)
    families: dict[str, Counter[str]] = defaultdict(Counter)
    archive = Archive()
    archive_front: list[tuple[float, float]] = []
    members: tuple[SkeletonCurve, ...] = ()
    frame: Frame | None = None
    initial_frame: Frame | None = None
    history: list[dict[str, Any]] = []
    record_front = history.append if on_front_change is None else on_front_change
    seed_rows: list[dict[str, Any]] = []
    initial_front: list[Point] = []
    seed_second: dict[MS, SecondEST] = {}
    active_second_mode = second_est_mode
    proposal_rows: list[dict[str, Any]] = []
    k4_events: list[dict[str, Any]] = []
    k4_weights = FLOW_WEIGHTS[list(K4_SLOTS)] if selective_k4 else None
    seen: set[MS | bytes] = set()
    machine_count = len(problem.instances)
    storage = "B" if machine_count <= 256 else ("H" if machine_count <= 65536 else "I")
    packed = Struct(f"<{problem.operation_count}{storage}") if compact_seen else None
    iso = CanonicalMachines(machine_groups(problem)) if canonical_seen else None

    def encode(ms: MS) -> MS | bytes:
        return ms if packed is None else packed.pack(*ms)

    def seen_key(ms: MS) -> MS | bytes:
        return encode(ms if iso is None else iso.key(ms))

    def literal_seen_key(ms: MS) -> MS | bytes:
        return (-1,*ms) if packed is None else b"L"+packed.pack(*ms)

    pending: Mutation | None = None
    stopped = "budget"
    stage = "initialization"
    initial_elapsed: float | None = None
    seed_os_elapsed: float | None = None
    last_report = float("-inf")
    proposal_rng = random.Random(derive(seed, "step3-proposals"))
    init_rng = random.Random(derive(seed, "step3-initialization"))
    macro_rng = random.Random(derive(seed, "spatial-macro-proposals"))
    feedback = SpatialFeedback() if macro_selector is not None else None
    transfers = RegionTransfer() if feedback is not None else None

    def exact_index() -> int:
        return (
            counts["bill4_exact_trials"]
            + counts["python_exact_checks"]
            + counts["custom_tail_exact"]
            + counts["native_prescreen_skipped"]
        )

    cursor = None

    if upper_hooks is not None or terminal_boundary:
        from geo_llm_scheduler.neural_timing.upper_v2_snapshot import (
            SCHEMA,
            Boundary,
            Commit,
            EventCursor,
            SearchLayout,
            SearchSnapshot,
            physical_fingerprint,
        )

        cursor = EventCursor()
        hook_start_draw = -1
        if (
            terminal_boundary
            or (upper_hooks is not None and upper_hooks.capture)
            or resume is not None
        ):
            layout = SearchLayout(
                physical_fingerprint(problem),
                seed,
                capacity,
                tuple(
                    dict(
                        est_only=est_only,
                        optimize_est=optimize_est,
                        protect=protect_macro_parent_slots,
                        defer=defer_archive_diagnostics,
                        trace=retain_proposal_trace,
                        terminal=terminal_polish,
                        terminal_pass=terminal_pass is not None,
                        diagnostic_tail=diagnostic_tail_seconds,
                        reclaim=reclaim_tail,
                        macro_selector=repr(macro_selector),
                        controller=active_controller is not None,
                        sink=on_front_change is not None,
                        progress=on_progress is not None,
                        proposal_callback=on_proposal is not None,
                        **({"canonical_seen": True} if canonical_seen else {}),
                        **({"dual_witness": dual_witness} if dual_witness!="off" else {}),
                        **(
                            dict(
                                native_prescreen=native_prescreen,
                                selective_os=selective_os,
                                extra_os=extra_os,
                                os_library=os_library,
                                **({"committed_prefix": True} if committed_terminal_prefix else {}),
                            )
                            if terminal_boundary
                            else {}
                        ),
                    ).items()
                ),
                ("pre-terminal" if capture_pre_terminal or pre_terminal else "post-pass1")
                if upper_hooks is None
                else upper_hooks.source,
                packed.format if packed is not None else None,
                problem.operation_count,
                machine_count,
            )
        prior_terminal = None
        if resume is not None:
            same_layout = resume.layout == layout
            if (
                not same_layout
                and active_controller is not None
                and upper_hooks is not None
                and upper_hooks.future_seed is not None
            ):
                old_flags, new_flags = dict(resume.layout.flags), dict(layout.flags)
                # A passive v2fast snapshot can explicitly fork into the upper-v2 policy.
                change_policy = (
                    old_flags.pop("controller") is False
                    and new_flags.pop("controller") is True
                    and old_flags.pop("macro_selector") != "None"
                    and new_flags.pop("macro_selector") == "None"
                )
                same_layout = (
                    change_policy
                    and old_flags == new_flags
                    and replace(resume.layout, flags=layout.flags) == layout
                )
            if resume.schema != SCHEMA or not same_layout:
                raise ValueError("Incompatible search snapshot")
            if resume.stage not in ("search", "reclaimed-search", "post-pass1", "pre-terminal"):
                raise ValueError("Snapshot is outside a resumable spatial phase")
            if resume.spatial_exact_limit != spatial_exact_limit:
                raise ValueError("Cannot change the saved logical exact limit")
            if max_proposals is None:
                max_proposals = resume.max_proposals
            if max_proposals is not None and max_proposals < resume.counts["proposal_draws"]:
                raise ValueError("Resume draw cap precedes the saved state")
            if resume.stopped in ("no_moves", "no_feasible_seed"):
                raise ValueError("Cannot resume an absorbing spatial stop")
            if resume.pending is not None and (
                not resume.proposal_rows
                or resume.proposal_rows[-1]["outcome"] != "unfinished"
                or (not terminal_boundary and "reward_exact_before" not in resume.proposal_rows[-1])
                or seen_key(resume.pending.ms) not in resume.seen
            ):
                raise ValueError("Incomplete pending transaction in spatial snapshot")
            saved = resume.clone()
            archive, archive_front, members, frame, initial_frame = (
                saved.archive,
                saved.archive_front,
                saved.members,
                saved.frame,
                saved.initial_frame,
            )
            counts, initial, ops, families = saved.counts, saved.initial, saved.ops, saved.families
            seen, pending = saved.seen, saved.pending
            history, seed_rows, proposal_rows, k4_events = (
                saved.history,
                saved.seed_rows,
                saved.proposal_rows,
                saved.k4_events,
            )
            record_front = history.append if on_front_change is None else on_front_change
            init_rng.setstate(saved.init_rng)
            proposal_rng.setstate(saved.proposal_rng)
            macro_rng.setstate(saved.macro_rng)
            feedback = saved.feedback if macro_selector is not None else None
            cursor = saved.sink
            stage, initial_elapsed, last_report = (
                saved.stage,
                saved.initial_elapsed,
                saved.last_report,
            )
            if budget_seconds == saved.tail_deadline:
                spatial_cutoff = saved.spatial_cutoff
            elif stage == "reclaimed-search":
                spatial_cutoff = budget_seconds
            resume_offset = saved.elapsed
            if committed_terminal_prefix and saved.pending is not None:
                raise ValueError("A committed terminal prefix cannot carry unfinished work")
            if post_pass1 or pre_terminal:
                began = clock()
            prior_terminal = saved.terminal
            if controller is not None and saved.controller is not None:
                controller.restore(
                    problem,
                    saved.controller,
                    counterfactual=upper_hooks is not None and upper_hooks.future_seed is not None,
                )
            elif controller is not None or saved.controller is not None:
                raise ValueError("Snapshot/controller mismatch")

    def view() -> Boundary:
        assert frame is not None and initial_frame is not None
        return Boundary(
            members,
            tuple(archive_front),
            frame,
            initial_frame,
            counts["proposal_draws"],
            exact_index(),
        )

    def observe_draw(trace: dict[str, Any]) -> None:
        assert upper_hooks is not None
        d = counts["proposal_draws"]
        if controller is not None:
            controller.observations.commit(d, members, trace)
            if upper_hooks.future_seed is not None and d == hook_start_draw + 1:
                controller.rekey(upper_hooks.future_seed)
        if upper_hooks.on_commit is not None:
            upper_hooks.on_commit(
                Commit(view(), trace["outcome"] == "retained", trace["outcome"], trace["operator"])
            )

    def emit_front(event: dict[str, Any]) -> None:
        record_front(event)
        if upper_hooks is not None:
            cursor.advance(event, event.get("exact", exact_index()))

    def heartbeat() -> None:
        nonlocal last_report
        now = elapsed()
        if on_progress is not None and now - last_report >= 5.0:
            on_progress(
                {
                    "state": "running",
                    "stage": stage,
                    "elapsed_s": now,
                    "archive_size": len(archive.members),
                    "counts": dict(counts),
                }
            )
            last_report = now

    def count_bill_exact() -> None:
        counts["bill4_exact_trials"] += 1
        check()

    def work(group: NativeWitnesses) -> None:
        if track_ms:
            counts["native_decoded_rows"] += group.payload.get("decoded_rows", 0)
            counts["native_charged_rows"] += group.payload.get("charged_rows", 0)

    def certificate(rows: Iterable[Candidate]) -> ParentCertificate:
        best = min(rows, key=lambda c: (c.evaluation.bill, c.evaluation.flow))
        return ParentCertificate(
            best.schedule.starts, best.evaluation.windows, best.evaluation.objectives
        )

    def transaction(
        ms: MS, source: str, move: Mutation | None, trace: dict[str, Any] | None = None
    ) -> tuple[bool, str | None]:
        nonlocal archive, archive_front, members, frame
        check()
        evaluation_start = perf_counter() if trace is not None else 0.0
        counts["est_calls"] += 1
        evaluated = counts["evaluated_skeletons"] - len(seed_rows)
        probe_os = selective_os and move is not None and evaluated % _OS_PROBE_INTERVAL == 0
        if dual_witness!="off":
            engine.second_front=archive_front
        if probe_os:
            counts["selective_os_probes"] += 1
            group = engine.build_witnesses(ms, paired_os=True)
        elif single_os and move is not None:
            group = engine.build_witnesses(ms, single_os=True, work_metrics=True)
        elif extra_os and move is not None:
            group = engine.build_witnesses(ms, extra_os=True)
        elif est_only or selective_k4:
            group = engine.build_witnesses(ms, work_metrics=track_ms)
        else:
            group = engine.extract_est_features(ms)
        work(group)
        check()
        witness = group.fastest
        if witness is None:
            counts["no_est_witness"] += 1
            return False, None
        if est_only or selective_k4:
            counts["est_expanded_slots"] += 1
            rules = {
                "starts": [witness["starts"]],
                "flows": [witness["flow"]],
                "bills": [witness["bill"]],
                "feasible": [True],
                "commit_orders": [witness["order"]],
                "fell_back": [False],
            }
            pieces = [(rules, "est", 0)]
            additional = group.payload.get("os_ssgs", ())
            if spatial_exact_limit is not None and stage == "search":
                additional = additional[: max(0, spatial_exact_limit - exact_index() - 1)]
            for row in additional:
                counts["os_ssgs_slots"] += 1
                pieces.append(
                    (
                        {
                            "starts": [row["starts"]],
                            "flows": [row["flow"]],
                            "bills": [row["bill"]],
                            "tous": [row["tou"]],
                            "demands": [row["demand"]],
                            "feasible": [True],
                            "commit_orders": [row["order"]],
                            "fell_back": [False],
                        },
                        f"os_ssgs:{row['origin']}",
                        0,
                    )
                )
        else:
            rules = rule_curve(engine, group)
            assert len(rules["starts"]) == 20
            counts["rule_expanded_slots"] += 20
            counts["rule_fallback_slots"] += sum(bool(x) for x in rules["fell_back"])
            pieces = [(rules, "rule", 0)]
        check()
        if supplement is not None:
            learned = supplement(engine, group)
            assert len(learned["starts"]) == 7
            counts["learned_expanded_slots"] += 7
            counts["learned_fallback_slots"] += sum(bool(x) for x in learned["fell_back"])
            check()
            pieces.append((learned, "learned", 0))
        staged = copy.copy(archive)
        staged.members = list(archive.members)
        physical: dict[tuple[Any, ...], Candidate] = {}
        origins: dict[Point, str] = {}
        k4_event = None
        next_index = counts["evaluated_skeletons"] + 1
        last_k4 = k4_events[-1]["skeleton_index"] if k4_events else 0
        if k4_weights is not None and move is not None and next_index - last_k4 >= K4_INTERVAL:
            base = engine.certify_row(group, rules, 0)
            counts["python_exact_checks"] += 1
            physical[base.schedule.starts] = base
            check()
            flow, bill = base.evaluation.objectives
            eligible, incumbent = _competitive_est(archive_front, flow, bill)
            counts["k4_gate_checks"] += 1
            if eligible:
                counts["k4_started"] += 1
                features = engine.extract_est_features(ms)
                check()
                expanded = rule_curve(engine, features, weights=k4_weights)
                assert len(expanded["starts"]) == 4
                assert tuple(expanded["starts"][0]) == base.schedule.starts
                counts["k4_native_slots"] += 4
                counts["k4_fallback_slots"] += sum(bool(x) for x in expanded["fell_back"][1:])
                check()
                # The endpoint is already certified and competes exactly once.
                pieces.append((expanded, "k4", 1))
                k4_event = {
                    "skeleton_index": next_index,
                    "fingerprint": _digest(ms),
                    "est_flow": flow,
                    "est_bill": bill,
                    "incumbent_bill": incumbent,
                }
            else:
                counts["k4_gate_rejected"] += 1
        attempted: Counter[str] = Counter()
        inserted: Counter[str] = Counter()
        admissions: list[Candidate] | None = [] if on_archive_admission is not None else None
        points = []
        prescreen_choice = None
        for raw, via, first in pieces:
            for row in range(first, len(raw["starts"])):
                check()
                key: tuple[Any, ...] = tuple(map(float, raw["starts"][row]))
                if single_os:
                    key = (key, tuple(raw["commit_orders"][row]))
                is_os = via.startswith("os_ssgs:")
                if single_os and is_os:
                    counts["os_witness_rows"] += 1
                label = "est" if row == 0 and via in ("est", "rule") else via
                native_row = witness if not is_os else None
                native_point = (float(raw["flows"][row]), float(raw["bills"][row]))
                if (
                    native_prescreen
                    and move is not None
                    and any(
                        _strictly_better(c.evaluation.objectives, native_point)
                        for c in staged.members
                    )
                ):
                    if not is_os and frame is not None:
                        prescreen_choice = _prescreen_library_rejection(
                            members, SkeletonCurve(ms, (native_point,)), frame, capacity
                        )
                    if is_os or prescreen_choice is not None:
                        counts["native_prescreen_eligible"] += 1
                        if counts["native_prescreen_eligible"] % _PRESCREEN_AUDIT_INTERVAL:
                            counts["native_prescreen_skipped"] += 1
                            counts["prescreen_skipped_" + ("os" if is_os else "est")] += 1
                            if not is_os:
                                points.append(native_point)
                            attempted[label] += 1
                            staged.attempts += 1
                            continue
                        counts["native_prescreen_audits"] += 1
                if key not in physical:
                    if optimize_est or is_os:
                        physical[key] = engine.certify_row(
                            group, raw, row, diagnostics=not optimize_est, serial_order=is_os
                        )
                    else:
                        physical[key] = engine.certify_row(group, raw, row)
                    counts["python_exact_checks"] += 1
                candidate = physical[key]
                objective = candidate.evaluation.objectives
                if not (
                    close(objective[0], float(raw["flows"][row]), TOL.time)
                    and close(objective[1], float(raw["bills"][row]), TOL.cost)
                ):
                    raise AssertionError(
                        "Native objective differs from the independent exact scorer"
                    )
                if is_os and not (
                    close(candidate.evaluation.tou, float(raw["tous"][row]), TOL.cost)
                    and all(
                        close(a, float(b), TOL.cost)
                        for a, b in zip(
                            candidate.evaluation.demand, raw["demands"][row], strict=True
                        )
                    )
                ):
                    raise AssertionError("Native OS energy decomposition differs from exact")
                if native_prescreen:
                    source_rows = (
                        raw
                        if native_row is None
                        else {
                            "tous": [witness["tou"]],
                            "demands": [witness["demand"]],
                        }
                    )
                    if (
                        objective != native_point
                        or candidate.evaluation.tou != float(source_rows["tous"][row])
                        or candidate.evaluation.demand
                        != tuple(map(float, source_rows["demands"][row]))
                    ):
                        raise AssertionError(
                            "Native prescreen requires bit-exact objective decomposition"
                        )
                check()
                if via != "learned" and not ((selective_os or not os_library) and is_os):
                    points.append(objective)
                    if single_os:
                        kind = "os" if is_os else "est"
                        origins[objective] = (
                            kind if origins.get(objective, kind) == kind else "both"
                        )
                attempted[label] += 1
                admitted_point = replace(candidate, origin=label)
                kept = staged.consider(admitted_point)
                inserted[label] += int(kept)
                if kept and admissions is not None:
                    admissions.append(admitted_point)
        use_second = active_second_mode != "off"
        row2 = SecondEST.extract(group) if use_second else None
        first_est = points[0] if order_a else None
        if row2 is not None and move is not None:
            second_label = f"est2:{row2.origin}"
            liberal = active_second_mode in ("tight_lib", "lib")
            threshold = (
                1.15 * min(c.evaluation.flow for c in staged.members)
                if active_second_mode == "tight_lib"
                else math.inf
            )
            second, eligible, kept = admit_second_est(
                row2, engine, staged, counts, second_est_screen, library=liberal
            )
            attempted[second_label] += 1
            inserted[second_label] += int(kept)
            if second is not None and eligible and liberal and second.evaluation.flow <= threshold:
                assert first_est is not None
                point = second.evaluation.objectives
                origins[first_est] = "est"
                origins[point] = "both" if point == first_est else "est2"
                points.append(point)
        check()
        if trace is not None and traced_observation:
            trace["reward_library_points"] = len(members) + 1
            trace["reward_archive_points"] = len(archive.members) * sum(attempted.values())
        if trace is not None:
            trace["evaluation_s"] = perf_counter() - evaluation_start
        curve_points = local_front(points)
        child: SkeletonCurve = (
            CertifiedSkeletonCurve(ms, curve_points, tuple((p, origins[p]) for p in curve_points))
            if single_os or origins
            else SkeletonCurve(ms, curve_points)
        )
        old_frame = frame
        outcome = None
        if frame is None:
            next_members, next_frame, removed = (*members, child), None, None
            retained = True
        else:
            if prescreen_choice is not None:
                outcome = prescreen_choice
            elif optimize_est:
                outcome = update_library(members, child, frame, capacity, vectorized_distance=True)
            else:
                outcome = update_library(members, child, frame, capacity)
            next_members, next_frame, removed = outcome.members, outcome.frame, outcome.removed
            retained = removed != ms
            if (
                protect_macro_parent_slots
                and trace is not None
                and trace["family"] == "macro"
                and len(members) == capacity
                and retained
                and outcome.contributions[-1] <= 1e-12
                and len(members) not in outcome.protected
            ):
                next_members, removed, retained = members, child.ms, False
                trace["parent_guard_rejected"] = True
        changed = staged.insertions != archive.insertions
        diagnostic_before = counts["archive_diagnostics_checks"] if traced_observation else 0
        if optimize_est and not defer_archive_diagnostics and changed:
            for i, member in enumerate(staged.members):
                if not member.schedule.resource_wait:
                    check()
                    schedule = refresh_diagnostics(problem, member.genotype, member.schedule)
                    staged.members[i] = replace(member, schedule=schedule)
                    counts["archive_diagnostics_checks"] += 1
        if trace is not None and traced_observation:
            trace["reward_diagnostics"] = counts["archive_diagnostics_checks"] - diagnostic_before
        shape = _objectives(staged) if changed else None
        new_cert = certificate(physical.values()) if track_ms and retained else None
        removed_cert = removed if track_ms and retained else None
        completion = elapsed()
        if completion >= spatial_cutoff:
            raise _Deadline
        if trace is not None:
            if trace.get("family") == "coalition":
                trace["physical_ids"] = [
                    physical_id(c.genotype.ms, c.schedule.starts) for c in physical.values()
                ]
            trace["exact"] = exact_index()
            trace["elapsed_s"] = completion
            trace["est_objectives"] = (
                points[0] if extra_os or single_os or order_a else child.points[0]
            )
            if order_a and move is not None:
                trace["order_a_child_ms"] = ms
            if extra_os or selective_os or single_os:
                trace["curve_points"] = child.points
                trace["os_ssgs_insertions"] = sum(
                    n for label, n in inserted.items() if label.startswith("os_ssgs:")
                )
            trace["front_changed"] = shape is not None and shape != archive_front
            trace["exact_work_windows"] = (
                sum(map(len, witness["windows"]))
                if native_prescreen
                else sum(map(len, next(iter(physical.values())).evaluation.windows))
            )
            trace["search_reference"] = next_frame.reference if next_frame is not None else None
        archive, members, frame = staged, next_members, next_frame
        if on_archive_admission is not None:
            assert admissions is not None
            for item in admissions:
                on_archive_admission(stage, completion, item)
        counts["evaluated_skeletons"] += 1
        if track_ms:
            if removed_cert is not None:
                certificates.pop(removed_cert, None)
            if new_cert is not None:
                certificates[ms] = new_cert
            counts["distinct_ms_evaluated"] += 1
            counts["stagnant_ms"] = (
                0 if shape is not None and shape != archive_front else counts["stagnant_ms"] + 1
            )
            counts["os_archive_insertions"] += sum(
                n for k, n in inserted.items() if k.startswith("os_ssgs:")
            )
            counts["os_library_retentions"] += int(
                retained and any(child.source_for(p) == "os" for p in child.points)
            )
        counts["committed_slots"] += sum(attempted.values())
        if k4_event is not None:
            counts["k4_committed"] += 1
            k4_events.append(
                {
                    **k4_event,
                    "elapsed_s": completion,
                    "retained_in_library": retained,
                    "archive_insertions": inserted["k4"],
                }
            )
        for label in attempted:
            counts[f"archive_attempts_{label}"] += attempted[label]
            counts[f"archive_insertions_{label}"] += inserted[label]
        if move is None:
            if row2 is not None:
                seed_second[ms] = row2
            initial[source] += 1
            seed_rows.append(
                {
                    "source": source,
                    "ms": ms,
                    "fingerprint": _digest(ms),
                    "rule_points": child.points,
                }
            )
        else:
            assert outcome is not None
            ops[source]["evaluated"] += 1
            ops[source]["retained"] += int(retained)
            if extended_trace:
                ops[source]["archive_insertions"] += sum(inserted.values())
            counts["library_updates"] += int(retained)
            counts["reference_expansions"] += int(old_frame != frame)
            counts["zero_contribution_children"] += int(outcome.contributions[-1] <= 1e-12)
            for index in outcome.protected:
                counts["protected_endpoint_observations"] += 1
                counts["protected_positive_contribution"] += int(
                    outcome.contributions[index] > 1e-12
                )
        if shape is not None:
            archive_front = shape
            event: dict[str, Any] = {
                "elapsed_s": completion,
                "front": shape,
                "archive_attempts": archive.attempts,
            }
            if extended_trace:
                event["exact"] = exact_index()
            if upper_hooks is None:
                record_front(event)
            else:
                emit_front(event)
        if upper_hooks is not None and upper_hooks.on_certified is not None:
            upper_hooks.on_certified(tuple(physical.values()))
        heartbeat()
        return retained, _digest(removed)

    def seed_est2(index: int, row: SecondEST) -> None:
        nonlocal archive, archive_front, members, frame
        assert frame is not None
        check()
        staged = copy.copy(archive)
        staged.members = list(archive.members)
        liberal = active_second_mode in ("tight_lib", "lib")
        threshold = (
            1.15 * min(c.evaluation.flow for c in staged.members)
            if active_second_mode == "tight_lib"
            else math.inf
        )
        candidate, eligible, inserted = admit_second_est(
            row, engine, staged, counts, second_est_screen, library=liberal
        )
        next_members, next_frame = members, frame
        label = f"est2:{row.origin}"
        if (
            candidate is not None
            and eligible
            and liberal
            and candidate.evaluation.flow <= threshold
        ):
            previous = members[index]
            point = candidate.evaluation.objectives
            origins = {p: "est" for p in previous.points}
            origins[point] = "both" if point in origins else "est2"
            frontier = local_front((*previous.points, point))
            curve = CertifiedSkeletonCurve(
                previous.ms, frontier, tuple((p, origins[p]) for p in frontier)
            )
            next_members = (*members[:index], curve, *members[index + 1 :])
            next_frame = frame.cover(frontier)
        if inserted and not defer_archive_diagnostics:
            for i, member in enumerate(staged.members):
                if not member.schedule.resource_wait:
                    check()
                    staged.members[i] = replace(
                        member,
                        schedule=refresh_diagnostics(problem, member.genotype, member.schedule),
                    )
                    counts["archive_diagnostics_checks"] += 1
        shape = _objectives(staged) if inserted else archive_front
        completion = elapsed()
        if completion >= spatial_cutoff:
            raise _Deadline
        archive, members, frame = staged, next_members, next_frame
        counts["committed_slots"] += 1
        counts[f"archive_attempts_{label}"] += 1
        counts[f"archive_insertions_{label}"] += int(inserted)
        counts["seed_est2_committed"] += 1
        if shape != archive_front:
            archive_front = shape
            counts["stagnant_ms"] = 0
            record_front(
                {
                    "elapsed_s": completion,
                    "front": shape,
                    "archive_attempts": archive.attempts,
                    "exact": exact_index(),
                    "phase": "seed-est2",
                }
            )

    def seed_os(ms: MS, index: int) -> None:
        nonlocal archive, archive_front, members, frame
        assert frame is not None
        check()
        group = engine.build_witnesses(ms, single_os=True, work_metrics=True)
        work(group)
        rows = group.payload.get("os_ssgs", ())
        if not rows:
            return
        row = rows[0]
        counts["os_witness_rows"] += 1
        raw = {
            "starts": [row["starts"]],
            "commit_orders": [row["order"]],
            "feasible": [True],
            "fell_back": [False],
        }
        candidate = engine.certify_row(group, raw, 0, diagnostics=False, serial_order=True)
        counts["python_exact_checks"] += 1
        counts["seed_os_exact"] += 1
        e = candidate.evaluation
        if not all(
            close(a, b, tol)
            for a, b, tol in (
                (e.flow, row["flow"], TOL.time),
                (e.bill, row["bill"], TOL.cost),
                (e.tou, row["tou"], TOL.cost),
                *((a, b, TOL.cost) for a, b in zip(e.demand, row["demand"], strict=True)),
            )
        ):
            raise AssertionError("Seed OS score differs from independent exact")
        label = f"os_ssgs:{row['origin']}"
        staged = copy.copy(archive)
        staged.members = list(archive.members)
        inserted = staged.consider(replace(candidate, origin=label))
        if inserted and not defer_archive_diagnostics:
            candidate = replace(
                candidate,
                origin=label,
                schedule=refresh_diagnostics(problem, candidate.genotype, candidate.schedule),
            )
            staged.members = [
                candidate
                if c.genotype == candidate.genotype
                and c.schedule.starts == candidate.schedule.starts
                else c
                for c in staged.members
            ]
        next_members, next_frame = members, frame
        if os_library:
            old = members[index]
            point = e.objectives
            assert isinstance(old, CertifiedSkeletonCurve)
            sources = dict(old.point_origin)
            sources[point] = "both" if sources.get(point) == "est" else "os"
            front = local_front((*old.points, point))
            curve = CertifiedSkeletonCurve(ms, front, tuple((p, sources[p]) for p in front))
            next_members = (*members[:index], curve, *members[index + 1 :])
            next_frame = frame.cover(front)
        previous = certificates[ms]
        new_cert = (
            certificate((candidate,))
            if e.objectives[::-1] < previous.objectives[::-1]
            else previous
        )
        shape = _objectives(staged) if inserted else archive_front
        completion = elapsed()
        if completion >= spatial_cutoff:
            raise _Deadline
        archive, members, frame = staged, next_members, next_frame
        certificates[ms] = new_cert
        counts[f"archive_attempts_{label}"] += 1
        counts[f"archive_insertions_{label}"] += int(inserted)
        counts["committed_slots"] += 1
        counts["seed_os_insertions"] += int(inserted)
        counts["os_archive_insertions"] += int(inserted)
        counts["os_library_retentions"] += int(
            os_library and members[index].source_for(e.objectives) == "os"
        )
        if shape != archive_front:
            counts["stagnant_ms"] = 0
            archive_front = shape
            record_front(
                {
                    "elapsed_s": completion,
                    "front": shape,
                    "archive_attempts": archive.attempts,
                    "exact": exact_index(),
                    "phase": "seed-os",
                }
            )

    def finish_proposal(attempt: Mutation, trace: dict[str, Any]) -> None:
        nonlocal pending
        prior = counts["evaluated_skeletons"]
        prev_insertions = archive.insertions
        kept, evicted = transaction(
            attempt.ms,
            attempt.operator,
            attempt,
            trace if policy_trace else None,
        )
        trace["outcome"] = (
            ("retained" if kept else "rejected")
            if counts["evaluated_skeletons"] > prior
            else "no_witness"
        )
        trace["evicted"] = evicted
        if extended_trace:
            family = families[trace["family"]]
            family["evaluated"] += counts["evaluated_skeletons"] - prior
            family["retained"] += int(kept)
            family["archive_insertions"] += archive.insertions - prev_insertions
            if policy_trace:
                trace["archive_insertions"] = archive.insertions - prev_insertions
                family["parent_guard_rejected"] += int(trace.get("parent_guard_rejected", False))
            if trace["family"] == "macro":
                trace["archive_insertions"] = archive.insertions - prev_insertions
                if not policy_trace:
                    trace["exact"] = exact_index()
                    trace["elapsed_s"] = elapsed()
                regional = dict.fromkeys(domain.routing_regions, 0.0)
                for j, m in enumerate(attempt.ms[::2]):
                    job = problem.jobs[j]
                    regional[domain.regions[m]] += job.prefill.duration + job.decode.duration
                trace["regional_work_s"] = regional
        if feedback is not None:
            feedback.update(
                counts["proposal_draws"] - 1,
                exact_index(),
                trace["family"],
                trace.get("front_changed", False),
                trace.get("exact_work_windows", 0),
                trace.get("evaluation_s", 0.0),
            )
        if track_ms:
            trace["stagnant_ms"] = counts["stagnant_ms"]
        if traced_observation:
            trace["reward_exact"] = exact_index() - trace.pop("reward_exact_before")
        if on_proposal is not None:
            on_proposal(trace, archive_front)
        if upper_hooks is not None:
            observe_draw(trace)
        pending = None

    def pulse_admit(candidate: Candidate) -> float | None:
        nonlocal archive, archive_front
        check()
        # The two callers (1B and anchored decoder) create immutable candidates
        # only after exact. The run receipt is replayed separately.
        if not candidate.evaluation.feasible:
            raise AssertionError("A spatial timing feedback witness failed exact")
        staged = copy.copy(archive)
        staged.members = list(archive.members)
        inserted = staged.consider(candidate)
        shape = _objectives(staged)
        completion = elapsed()
        if completion >= spatial_cutoff:
            return None
        archive = staged
        counts["pulse_exact_reuses"] += 1
        if inserted and on_archive_admission is not None:
            on_archive_admission(stage, completion, candidate)
        if shape != archive_front:
            archive_front = shape
            record_front(dict(elapsed_s=completion, front=shape,
                              exact=exact_index(), archive_attempts=archive.attempts))
        return completion if inserted else None

    def pulse_step(label: str) -> None:
        assert pulse is not None
        started = elapsed()
        physical = getattr(pulse, "physical_frame", None)
        shadow = pulse if isinstance(pulse, ShadowPulse) else None
        if shadow is not None and shadow.initial_min_flow is None:
            shadow.initial_min_flow = min(x for x, _ in initial_front)

        def metrics() -> dict[str, float]:
            assert physical is not None and initial_frame is not None
            low, ref = physical["ideal"], physical["reference"]
            front = shadow.front(archive_front) if shadow is not None else archive_front
            values = dict(
                hv_physical=hv(front, low, tuple(b-a for a,b in zip(low,ref,strict=True)), (1.,1.)),
                hv_initial=hv(front, initial_frame.low, initial_frame.span, initial_frame.reference),
                min_bill=min(y for _,y in front),
                front_size=len(front),
            )
            if shadow is not None:
                values.update(shadow.archive_sizes(archive.members))
            return values

        previous = pulse.ledger[-1] if pulse.ledger else None
        first = metrics() if physical is not None else None
        proposals = pulse.run(label, domain, tuple(archive.members), began,
                              spatial_cutoff, pulse_admit, lambda ms: seen_key(ms) in seen)
        counts["pulse_lp_exact_checks"] += sum(
            item.get("exact_checks", 0) for item in pulse.ledger[-1]["roots"]
        )
        ledger = pulse.ledger[-1]
        mid = metrics() if first is not None else None
        try:
            for parent, block in proposals:
                check()
                ms = block.mutation.ms
                key = seen_key(ms)
                record: dict[str, Any] = {
                    "ms_id": _digest(ms), "source": block.source, "receiver": block.receiver,
                    "size": len(block.mutation.touched), "windows": block.windows,
                    "atom_sizes": block.atomic_sizes, "atom_windows": block.atom_windows,
                    "prefix_deficits": block.prefix_deficits,
                    "crossed_proxy_barrier": block.crossed_proxy_barrier,
                    "estimated_tou_saving": block.estimated_tou_saving,
                    "estimated_entry": block.estimated_entry,
                    "estimated_source_peak_saving": block.estimated_source_peak_saving,
                    "estimated_flow_change": block.estimated_flow_change,
                    "parent_objectives": parent.evaluation.objectives,
                }
                pulse.ledger[-1]["blocks"].append(record)
                if key in seen:
                    record["outcome"] = "seen"
                    continue
                before = archive.insertions
                trace: dict[str, Any] = {"family": "coalition"}
                record["outcome"] = "interrupted"
                retained, _ = transaction(ms, f"pdcs:{pulse.arm}", block.mutation, trace)
                seen.add(key)
                point = trace.get("est_objectives")
                record.update(outcome="exact" if point is not None else "failed",
                              physical_ids=trace.get("physical_ids", ()), objectives=point, library=retained,
                              committed_s=trace.get("elapsed_s"),
                              admitted=archive.insertions > before)
                if block.anchors is not None and spatial_cutoff-elapsed() > .02:
                    aligned = engine.aligned_candidate(ms, block.anchors)
                    if aligned is not None and elapsed() < spatial_cutoff:
                        counts["python_exact_checks"] += 1
                        if shadow is None:
                            committed = pulse_admit(aligned)
                        else:
                            committed = shadow.admit_timing(aligned, aligned=True)
                            if committed is not None:
                                record["aligned_archive_target"] = "aligned"
                        record.update(aligned_objectives=aligned.evaluation.objectives,
                                      aligned_witness=exact_row(aligned),
                                      aligned_id=physical_id(aligned.genotype.ms, aligned.schedule.starts),
                                      aligned_admitted=committed is not None, aligned_s=committed)
        except _Deadline:
            ledger["block_deadline"] = True
            raise
        finally:
            if first is not None:
                assert mid is not None
                after = metrics()
                if shadow is not None:
                    assert first["raw_archive_size"] == mid["raw_archive_size"]
                    assert first["raw_archive_ms"] == mid["raw_archive_ms"]
                    for key in shadow.archive_sizes(archive.members):
                        ledger[f"{key}_after_lp"] = mid[key]
                for k,v in first.items():
                    ledger[f"{k}_before"] = v
                    ledger[f"{k}_after"] = after[k]
                for frame_name in ("physical", "initial"):
                    k = f"hv_{frame_name}"
                    ledger[f"delta_hv_from_pulse_lp_{frame_name}"] = mid[k]-first[k]
                    ledger[f"delta_hv_from_blocks_{frame_name}"] = after[k]-mid[k]
                    ledger[f"inter_pulse_delta_hv_{frame_name}"] = (
                        first[k]-previous[f"{k}_after"] if previous else None)
                for k in ("delta_hv_from_pulse_lp", "delta_hv_from_blocks", "inter_pulse_delta_hv"):
                    ledger[k] = ledger[f"{k}_physical"]
                shared_flow = min(x for x,_ in initial_front)
                for block in ledger["blocks"]:
                    points = [x for x in (block.get("objectives"), block.get("aligned_objectives")) if x is not None]
                    ledger_caps = {}
                    for cap in COMMON_CAPS:
                        label = str(round(cap*100))
                        ledger_caps[label] = any(
                            flow <= shared_flow*cap+1e-7 and bill < block["parent_objectives"][1]-1e-7
                            for flow,bill in points)
                    block["common_cap_bill_hits"] = ledger_caps
                ledger["proxy_k_star"] = min((route["proxy_k_star"] for route in ledger["routes"]
                    if route.get("proxy_k_star") is not None), default=None)
                finished = elapsed()
                ledger["pulse_total_s"] = finished-started
                if shadow is not None:
                    ledger["finished_s"] = finished

    def spatial_loop() -> None:
        nonlocal stopped, pending, active_second_mode
        nonlocal counts, ops, families, feedback, cursor, last_report
        undo: tuple[Any, ...] | None = None
        added_seen_key: MS | bytes | None = None
        added_literal: MS | bytes | None = None

        def begin_draw() -> None:
            nonlocal undo
            undo = (
                proposal_rng.getstate(),
                macro_rng.getstate(),
                counts.copy(),
                defaultdict(Counter, {key: value.copy() for key, value in ops.items()}),
                defaultdict(Counter, {key: value.copy() for key, value in families.items()}),
                feedback.fork() if feedback is not None else None,
                copy.copy(cursor) if cursor is not None else None,
                archive.attempts,
                len(proposal_rows),
                None if retain_proposal_trace or not proposal_rows else proposal_rows[-1],
                len(history),
                len(k4_events),
                last_report,
            )

        def rollback() -> None:
            nonlocal counts, ops, families, feedback, cursor, pending, last_report
            assert undo is not None
            (
                proposal_state,
                macro_state,
                counts,
                ops,
                families,
                feedback,
                cursor,
                archive.attempts,
                proposal_len,
                previous,
                history_len,
                k4_len,
                last_report,
            ) = undo
            proposal_rng.setstate(proposal_state)
            macro_rng.setstate(macro_state)
            if retain_proposal_trace:
                del proposal_rows[proposal_len:]
            else:
                proposal_rows[:] = [] if previous is None else [previous]
            del history[history_len:]
            del k4_events[k4_len:]
            if added_seen_key is not None:
                seen.remove(added_seen_key)
            if added_literal is not None:
                seen.remove(added_literal)
            pending = None

        while True:
            check()
            if pending is not None:
                finish_proposal(pending, proposal_rows[-1])
                continue
            if max_proposals is not None and counts["proposal_draws"] >= max_proposals:
                stopped = "proposal_limit"
                break
            if spatial_exact_limit is not None and stage == "search":
                if exact_index() >= spatial_exact_limit:
                    stopped = "exact_limit"
                    break
            if pulse is not None and stage == "search":
                label = pulse.due(elapsed(), spatial_cutoff, counts["proposal_draws"],
                                  archive.insertions)
                if label is not None:
                    pulse_step(label)
                    check()
            if order_a_boundary is not None:
                assert frame is not None
                active_second_mode = order_a_boundary(
                    OrderABoundary(
                        archive.members,
                        archive_front,
                        members,
                        seen,
                        frame,
                        counts["proposal_draws"],
                    ),
                    proposal_rng,
                    macro_rng,
                )
            proposal = None
            state = None
            if upper_hooks is not None and upper_hooks.on_boundary is not None:
                upper_hooks.on_boundary(view())
            if committed_state:
                begin_draw()
                added_seen_key = None
                added_literal = None
            if active_controller is not None:
                assert upper_hooks is not None and frame is not None
                first = counts["proposal_draws"] == hook_start_draw
                proposal = active_controller.propose(
                    members,
                    archive_front,
                    frame,
                    counts["proposal_draws"],
                    exact_index(),
                    forced=upper_hooks.forced if first else None,
                    head=upper_hooks.prepared if first else None,
                )
            elif macro_selector is not None and feedback is not None and transfers is not None:
                state = feedback.state(counts["proposal_draws"], exact_index())
                action = macro_selector.choose(state)
                if action is not None:
                    proposal = transfers.macro(domain, members, action, macro_rng)
            elif spatial_proposer is not None:
                if actor_checkpoint is not None and counts["proposal_draws"] == actor_checkpoint[0]:
                    actor_checkpoint[1](
                        ActorCheckpoint(
                            tuple(archive.members), members, len(seen), counts["stagnant_ms"]
                        )
                    )
                proposal = spatial_proposer(
                    domain, members, counts["proposal_draws"], proposal_rng, macro_rng
                )
            if proposal is None:
                parent = members[proposal_rng.randrange(len(members))].ms
                attempt, empty = domain.propose(parent, proposal_rng)
                family_name = "micro"
            else:
                parent, attempt, empty = proposal.parent.ms, proposal.mutation, proposal.empty
                family_name = proposal.family
            counts["proposal_draws"] += 1
            if track_ms and proposal is not None:
                counts["os_parent_selections"] += int(proposal.parent_point_origin == "os")
            if order_a_boundary is not None and proposal is not None:
                counts["est2_parent_selections"] += int(proposal.parent_point_origin == "est2")
            for op in empty:
                ops[op]["empty"] += 1
            trace: dict[str, Any] = {
                "parent": _digest(parent),
                "empty": empty,
                "operator": attempt.operator if attempt else None,
                "child": _digest(attempt.ms) if attempt else None,
            }
            if extended_trace:
                trace["family"] = family_name
                families[family_name]["draws"] += 1
            if policy_trace:
                if proposal is not None and family_name == "macro":
                    trace["template"] = proposal.template
                    trace["receiver_region"] = proposal.receiver
                    if proposal.receivers:
                        trace["receivers"] = proposal.receivers
                    if proposal.secondary_parent is not None:
                        trace["secondary_parent"] = _digest(proposal.secondary_parent)
                if state is not None and (family_name == "macro" or state.draws % 64 == 0):
                    logged_state = asdict(state)
                    logged_state.pop("regions")
                    trace["decision_state"] = logged_state
            if active_controller is not None and (counts["proposal_draws"] - 1) % 32 == 0:
                decision = active_controller.latest
                assert decision is not None
                trace["head_action"] = (
                    decision.action,
                    decision.logp,
                    decision.entropy,
                    decision.forced,
                )
            if committed_state:
                trace["draw"] = counts["proposal_draws"]
                trace["parent_ms"] = parent
                trace["child_ms"] = None if attempt is None else attempt.ms
                try:
                    check()
                except _Deadline:
                    rollback()
                    raise
            if retain_proposal_trace:
                proposal_rows.append(trace)
            else:
                proposal_rows[:] = [trace]
            if attempt is None:
                if feedback is not None and family_name == "macro":
                    feedback.update(
                        counts["proposal_draws"] - 1, exact_index(), "macro", False, 0, 0.0
                    )
                if extended_trace:
                    families[family_name]["empty"] += 1
                counts["empty_draws"] += 1
                trace["outcome"] = "empty"
                if on_proposal is not None:
                    on_proposal(trace, archive_front)
                if upper_hooks is not None:
                    observe_draw(trace)
                if (
                    family_name == "micro"
                    and (proposal is None or not proposal.descent)
                    and (len(members) == 1 or not domain.active)
                ):
                    stopped = "no_moves"
                    break
                heartbeat()
                continue
            k = attempt.operator
            if not domain.valid(attempt.ms):
                raise AssertionError("Operator emitted an illegal machine pair")
            ops[k]["proposed"] += 1
            ops[k]["moved_jobs"] += len(attempt.touched)
            trace["size"] = len(attempt.touched)
            trace["kv_delta_seconds"] = attempt.kv_delta_seconds
            key = seen_key(attempt.ms)
            if key in seen:
                if iso is not None:
                    literal=literal_seen_key(attempt.ms)
                    counts["exact_duplicates" if literal in seen else "canonical_duplicates"]+=1
                    seen.add(literal)
                if feedback is not None and family_name == "macro":
                    feedback.update(
                        counts["proposal_draws"] - 1, exact_index(), "macro", False, 0, 0.0
                    )
                if extended_trace:
                    families[family_name]["duplicates"] += 1
                ops[k]["duplicate"] += 1
                counts["duplicate_proposals"] += 1
                trace["outcome"] = "duplicate"
                if on_proposal is not None:
                    on_proposal(trace, archive_front)
                if upper_hooks is not None:
                    observe_draw(trace)
                heartbeat()
                continue
            seen.add(key)
            if iso is not None:
                literal=literal_seen_key(attempt.ms)
                if literal not in seen:
                    seen.add(literal)
                    added_literal=literal
            if committed_state:
                added_seen_key = key
            trace["outcome"] = "unfinished"
            if traced_observation:
                trace["reward_exact_before"] = exact_index()
            pending = attempt
            try:
                finish_proposal(attempt, trace)
            except _Deadline:
                if committed_state:
                    rollback()
                raise

    reached_cutoff = pre_terminal
    try:
        if not (post_pass1 or pre_terminal):
            check()
        domain = SpatialDomain(problem)
        engine = BatchEngine(problem)
        if resume is None:
            heartbeat()
            for entry in initial_skeletons(domain, engine, init_rng, check, count_bill_exact):
                seen.add(seen_key(entry.ms))
                if iso is not None:
                    seen.add(literal_seen_key(entry.ms))
                transaction(entry.ms, entry.source, None)
                if len(members) == capacity:
                    break
            initial_elapsed = elapsed()
            if spatial_exact_limit is not None and exact_index() >= spatial_exact_limit:
                raise ValueError("Exact budget must exceed realized initialization evaluations")
            if not members:
                stopped = "no_feasible_seed"
            else:
                initial_front = _objectives(archive)
                initial_frame = Frame.fit([p for c in members for p in c.points])
                frame = initial_frame
                if feedback is not None:
                    feedback.last_progress = exact_index()
                    feedback.regions = regional_signals(domain)
                if controller is not None:
                    controller.initialize(problem, seed, members, exact_index())
                stage = "search"
                if seed_second:
                    for index, member in enumerate(members):
                        second_seed = seed_second.get(member.ms)
                        if second_seed is not None:
                            seed_est2(index, second_seed)
                    seed_second.clear()
                if single_os:
                    seed_os_began = elapsed()
                    try:
                        for index, member in enumerate(members):
                            seed_os(member.ms, index)
                    finally:
                        seed_os_elapsed = elapsed() - seed_os_began
        if members and not (post_pass1 or pre_terminal):
            if upper_hooks is not None:
                hook_start_draw = counts["proposal_draws"]
                if upper_hooks.forced is not None or upper_hooks.prepared is not None:
                    if pending is not None or hook_start_draw % 32:
                        raise ValueError("A forced action requires a clean block boundary")
            spatial_loop()
    except _Deadline:
        if not committed_state:
            counts["deadline_stops"] += 1
        reached_cutoff = True

    def describe_before(cutoff_s: float, observed_s: float) -> dict[str, Any]:
        return {
            "cutoff_s": cutoff_s,
            "observed_transition_s": observed_s,
            "archive": [_serialize(c) for c in archive.members],
            "archive_attempts": archive.attempts,
            "archive_insertions": archive.insertions,
            "evaluated_skeletons": counts["evaluated_skeletons"],
            "library_sha256": hashlib.sha256(
                json.dumps([asdict(c) for c in members], separators=(",", ":")).encode()
            ).hexdigest(),
        }

    def payload(terminal: dict[str, Any] | None, polished: bool) -> dict[str, Any]:
        return {
            "state": "complete" if archive.members else "no_result",
            "seed": seed,
            "budget_s": budget_seconds,
            "elapsed_s": elapsed(),
            "initialization_s": initial_elapsed,
            **({"seed_os_elapsed_s": seed_os_elapsed} if single_os else {}),
            "stop": stopped,
            "arm": (
                "selective_k4"
                if selective_k4
                else "est"
                if est_only
                else "hybrid_archive"
                if supplement is not None
                else "rule"
            ),
            "k4_events": k4_events,
            "terminal_enabled": polished,
            "terminal": terminal,
            "counts": dict(counts),
            "initial_sources": dict(initial),
            "operator_stats": {
                name: dict(ops[name])
                for name in dict.fromkeys([*(name for name, _ in OPERATORS), *ops.keys()])
            },
            "initialization": seed_rows,
            "initial_front": initial_front,
            "proposal_trace": proposal_rows,
            "history": history,
            "initial_frame": asdict(initial_frame) if initial_frame else None,
            "search_frame": asdict(frame) if frame else None,
            "library": [asdict(c) for c in members],
            "archive": [_serialize(c) for c in archive.members],
            "archive_totals": {
                "attempts": archive.attempts,
                "insertions": archive.insertions,
                "peak": archive.peak_size,
            },
            **(
                {
                    "action_families": {name: dict(row) for name, row in families.items()},
                    "exact_scoring_count": exact_index(),
                }
                if extended_trace
                else {}
            ),
            **(
                {"regional_signals": [asdict(signal) for signal in regional_signals(domain)]}
                if policy_trace and initial_frame is not None
                else {}
            ),
        }

    if terminal_fork:
        if not reached_cutoff or stage != "search" or len(members) != capacity:
            raise ValueError(
                "A shared prefix must reach the cutoff with a full initialized library"
            )
        observed = elapsed()
        branch_cutoff = spatial_cutoff
        prefix = copy.deepcopy(payload(None, False))
        prefix_archive = archive
        before = describe_before(branch_cutoff, branch_cutoff)
        proposal_state = proposal_rng.getstate()
        terminal_seed = derive(seed, "step4-terminal")
        terminal_state = random.Random(terminal_seed).getstate()
        snapshot = {
            "schema": 1,
            "prefix_elapsed_s": observed,
            "cutoff_s": branch_cutoff,
            "tail_budget_s": budget_seconds - branch_cutoff,
            "prefix": prefix,
            "exact_archive": [asdict(c) for c in archive.members],
            "seen": sorted(seen),
            "proposal_rng_state": proposal_state,
            "terminal_rng_state": terminal_state,
            "pending": asdict(pending) if pending is not None else None,
        }
        snapshot_sha = hashlib.sha256(
            json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

        def start_suffix(label: str) -> None:
            nonlocal stage, tail_started, tail_offset, last_report
            stage = label
            tail_offset = branch_cutoff
            last_report = float("-inf")
            tail_started = clock()
            heartbeat()

        def polish_suffix() -> dict[str, Any]:
            start_suffix("fork-polish")
            rng = random.Random(terminal_seed)
            rng.setstate(terminal_state)
            refined, terminal, updates = refine_archive(
                problem, prefix_archive, rng, elapsed, budget_seconds
            )
            terminal["before"] = before
            return {
                **prefix,
                "terminal_enabled": True,
                "terminal": terminal,
                "elapsed_s": elapsed(),
                "history": [*prefix["history"], *updates],
                "archive": [_serialize(c) for c in refined.members],
                "archive_totals": {
                    "attempts": refined.attempts,
                    "insertions": refined.insertions,
                    "peak": refined.peak_size,
                },
            }

        def continuation_suffix() -> dict[str, Any]:
            nonlocal spatial_cutoff
            spatial_cutoff = budget_seconds
            proposal_rng.setstate(proposal_state)
            start_suffix("fork-continuation")
            try:
                spatial_loop()
            except _Deadline:
                counts["deadline_stops"] += 1
            return payload(None, False)

        order = (
            (("polished", polish_suffix), ("continuation", continuation_suffix))
            if polish_first
            else (("continuation", continuation_suffix), ("polished", polish_suffix))
        )
        branches = {}
        for label, run_suffix in order:
            result = run_suffix()
            result["fork"] = {
                "role": label,
                "snapshot_sha256": snapshot_sha,
                "cutoff_s": branch_cutoff,
                "tail_budget_s": snapshot["tail_budget_s"],
                "tail_elapsed_s": result["elapsed_s"] - branch_cutoff,
            }
            branches[label] = result
        return {
            "state": "complete",
            "arm": prefix["arm"],
            "stop": "shared_prefix_complete",
            "snapshot": snapshot,
            "snapshot_sha256": snapshot_sha,
            "branch_order": list(branches),
            "branches": branches,
            "elapsed_s": clock() - began,
        }

    def export_snapshot(terminal_state: dict[str, Any] | None) -> dict[str, Any]:
        assert (
            (upper_hooks is not None or terminal_boundary)
            and frame is not None
            and initial_frame is not None
        )
        boundary_snapshot = SearchSnapshot(
            SCHEMA,
            layout,
            stage,
            stopped,
            elapsed(),
            spatial_cutoff,
            budget_seconds,
            max_proposals,
            spatial_exact_limit,
            initial_elapsed,
            last_report,
            archive,
            archive_front,
            members,
            frame,
            initial_frame,
            seen,
            pending,
            counts,
            initial,
            ops,
            families,
            seed_rows,
            proposal_rows,
            history,
            k4_events,
            init_rng.getstate(),
            proposal_rng.getstate(),
            macro_rng.getstate(),
            feedback,
            controller.state() if controller is not None else None,
            cursor,
            terminal_state,
        ).clone()
        return {
            **payload(terminal_state, terminal_state is not None),
            "upper_v2_snapshot": boundary_snapshot,
        }

    if (
        upper_hooks is not None
        and upper_hooks.capture
        and not upper_hooks.capture_reclaimed
        and frame is not None
        and initial_frame is not None
    ):
        return export_snapshot(prior_terminal)

    if capture_pre_terminal:
        if not reached_cutoff or stage != "search" or not members:
            raise ValueError("Terminal fork requires a committed 95% spatial boundary")
        stage = "pre-terminal"
        return export_snapshot(None)
    if pre_terminal and resume is not None and budget_seconds != resume.tail_deadline:
        raise ValueError("Terminal forks must keep the original total deadline")

    terminal = prior_terminal if resume is not None else None
    tail_deadline = budget_seconds
    finished_pass1 = False
    if stopped == "exact_limit":
        spatial_cutoff = elapsed()
        tail_deadline = min(budget_seconds, spatial_cutoff + diagnostic_tail_seconds)
    if (
        terminal_polish
        and stage != "reclaimed-search"
        and (reached_cutoff or stopped == "exact_limit")
        and archive.members
    ):
        stage = "terminal"
        before = describe_before(spatial_cutoff, elapsed())
        heartbeat()
        before_exact = exact_index()
        archive, terminal, updates = (terminal_pass or refine_archive)(
            problem, archive, random.Random(derive(seed, "step4-terminal")), elapsed, tail_deadline
        )
        terminal["before"] = before
        if extended_trace:
            if terminal_pass is not None:
                for item in updates:
                    item["exact"] += before_exact
                counts["custom_tail_exact"] += terminal["exact"]
            else:
                local_index = 0
                success = iter(updates)
                for call in terminal["calls"]:
                    for row in call["candidates"]:
                        local_index += 1
                        if row["outcome"] == "inserted":
                            next(success)["exact"] = before_exact + local_index
                assert next(success, None) is None
                counts["custom_tail_exact"] += local_index
            terminal["prefix_exact"] = before_exact
        for item in updates:
            if upper_hooks is None:
                record_front(item)
            else:
                emit_front(item)
        if spatial_exact_limit is not None or reclaim_tail:
            terminal["deadline_s"] = tail_deadline
            terminal["after"] = describe_before(tail_deadline, elapsed())
        finished_pass1 = True
        if capture_post_pass1:
            stage = "post-pass1"
            archive_front = _objectives(archive)
            return export_snapshot(terminal)
    elif post_pass1:
        assert resume is not None and terminal is not None
        if budget_seconds != resume.tail_deadline:
            raise ValueError("Terminal forks must keep the original total deadline")
        tail_deadline = resume.tail_deadline
        ledger = terminal["polish"] if terminal.get("kind") == "T1" else terminal
        pass1_cursor = ledger.pop("_pass1_cursor", None)
        if resume_pass1 and pass1_cursor is not None:
            archive, continuation, events = refine_archive(
                problem,
                archive,
                random.Random(0),
                elapsed,
                tail_deadline,
                pass1_resume=pass1_cursor,
            )
            current = exact_index()
            successful = iter(events)
            for call in continuation["calls"]:
                for row in call["candidates"]:
                    current += 1
                    if row["outcome"] == "inserted":
                        event = next(successful)
                        event["exact"] = current
                        emit_front(event)
            assert next(successful, None) is None
            added = current - exact_index()
            counts["custom_tail_exact"] += added
            ledger["calls"].extend(continuation["calls"])
            ledger["counts"] = dict(Counter(ledger["counts"]) + Counter(continuation["counts"]))
            ledger["stop"] = continuation["stop"]
            ledger["finished_s"] = continuation["finished_s"]
            if ledger is not terminal:
                terminal["exact"] += added
                terminal["finished_s"] = ledger["finished_s"]
            terminal["after"] = describe_before(tail_deadline, elapsed())
        if reclaim_chained_a7:
            prefix_exact = exact_index()
            archive, events, added = extend_terminal_refinement(
                problem,
                archive,
                elapsed,
                tail_deadline,
                terminal,
                chained_a7_seconds=chained_a7_seconds,
            )
            successful = iter(events)
            current = prefix_exact
            for call in ledger["calls"]:
                if call.get("phase") != "pass2":
                    continue
                for row in call["candidates"]:
                    current += 1
                    if row["outcome"] == "inserted":
                        event = next(successful)
                        event["exact"] = current
                        emit_front(event)
            assert next(successful, None) is None and current == prefix_exact + added
            counts["custom_tail_exact"] += added
            terminal["after"] = describe_before(tail_deadline, elapsed())
    if (
        terminal is not None
        and reclaim_tail
        and (finished_pass1 or post_pass1)
        and elapsed() < tail_deadline
    ):
        stage = "reclaimed-search"
        if track_ms:
            terminal["reclaimed_distinct_ms_start"] = counts["distinct_ms_evaluated"]
            counts["stagnant_ms"] = 0
        terminal["reclaimed_start_s"] = elapsed()
        terminal["reclaimed_prefix_exact"] = exact_index()
        archive_front = _objectives(archive)
        spatial_cutoff = tail_deadline
        try:
            spatial_loop()
        except _Deadline:
            counts["deadline_stops"] += 1
        terminal["reclaimed_exact"] = exact_index() - terminal["reclaimed_prefix_exact"]
        terminal["reclaimed_end_s"] = elapsed()
    if upper_hooks is not None and upper_hooks.capture_reclaimed and stage == "reclaimed-search":
        return export_snapshot(terminal)
    return payload(terminal, terminal_polish)
