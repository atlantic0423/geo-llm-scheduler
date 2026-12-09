"""G1 calibration, checkpoint-backed physical replay, and paired branch scoring."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.campaign.support import process_peak_rss_gb
from geo_llm_scheduler.neural_timing.curve_union import Point
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.upper_v2_candidates import BLOCK
from geo_llm_scheduler.neural_timing.upper_v2_features import MenuFeatures, UtilityFrame
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import SEED, SIZES, encoded
from geo_llm_scheduler.neural_timing.upper_v2_policy import (
    NewPoolZero,
    PreparedHead,
    PurePriorA,
    UpperV2,
)
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import Boundary, SearchSnapshot, SpatialHooks

PREFIX = {50: 570.0, 100: 1140.0, 200: 2280.0}
PHASES = (0, 20, 50, 80, 95)
HORIZONS = (128, 512)
BASE = "decb256221c0b21d5b6656ff174d629093192ee6"
_TRACE = (
    "parent",
    "child",
    "operator",
    "empty",
    "family",
    "template",
    "receiver_region",
    "head_action",
    "outcome",
    "evicted",
    "reward_exact",
    "exact_work_windows",
    "front_changed",
    "archive_insertions",
    "parent_guard_rejected",
    "search_reference",
)


def _rss() -> float:
    peak = process_peak_rss_gb()
    if not 0 < peak < 2.0:
        raise MemoryError(f"G1 worker RSS guard failed: {peak:.3f} GiB")
    return peak


def future_seed(source_id: str, stage: int, replica: int) -> int:
    """Derive the future stream using source, nominal stage and replica only."""
    if stage not in PHASES or replica not in (1, 2):
        raise ValueError("Unexpected stage or replica")
    return derive("upper-v2-g1-future", source_id, stage, replica)


def stage_draws(completed: int) -> tuple[int, ...]:
    """Select the first aligned block head at each fraction, capped at the last clean head."""
    if completed < 0:
        raise ValueError("Negative completed draw count")
    last = completed // BLOCK
    denominator = 100 * BLOCK
    return tuple(
        BLOCK * min(last, (p * completed + denominator - 1) // denominator) for p in PHASES
    )


class PrefixJournal:
    """Retain one SHA256 and timestamp per block, not copies of the seen set."""

    def __init__(self, start: float) -> None:
        self.start = start
        self.d = 0
        self._hash = sha256()
        self.blocks: list[tuple[str, float]] = []

    def front(self, event: dict[str, Any]) -> None:
        """Hash the physical commit and exact count, excluding timing-only telemetry."""
        self._hash.update(encoded(["front", event["exact"], event["front"]]))

    def boundary(self, view: Boundary) -> None:
        """Record the exact post-initialization boundary before the first proposal."""
        if view.draws == 0 and not self.blocks:
            self.mark()

    def proposal(self, row: dict[str, Any], front: list[Point]) -> None:
        """Advance the proposal journal only on a completed transaction."""
        self._hash.update(encoded([row.get(k) for k in _TRACE]))
        self.d += 1
        if self.d % BLOCK == 0:
            self.mark()
        if self.d % 1024 == 0:
            _rss()

    def mark(self) -> None:
        """Save the current clean block digest and its live elapsed offset."""
        self.blocks.append((self._hash.hexdigest(), perf_counter() - self.start))

    @property
    def fingerprint(self) -> str:
        """Return the cumulative physical trajectory digest."""
        return self._hash.hexdigest()


@dataclass(frozen=True)
class Limits:
    """Budget overrides for explicitly labeled local smoke work."""

    scale: float = 1.0
    max_proposals: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Positive finite budget scale required")
        if self.max_proposals is not None and self.max_proposals < 1:
            raise ValueError("Positive proposal cap required")

    def budget(self, jobs: int) -> float:
        """Return the optimization prefix, including initialization."""
        return self.scale * PREFIX[jobs]


@dataclass(frozen=True)
class Source:
    """Verified source instance and its preassigned treatment."""

    opaque: str
    jobs: int
    family: int
    fold: int
    arm: str


def _scorer(arm: str) -> PurePriorA | NewPoolZero:
    if arm == "zero":
        return NewPoolZero()
    if arm in ("a", "v2fast"):
        return PurePriorA()
    raise ValueError(f"Unexpected source arm: {arm}")


def _search(
    problem: ProblemInstance,
    *,
    arm: str,
    seed: int,
    budget: float,
    cap: int | None,
    control: UpperV2 | None,
    front: Callable[[dict[str, Any]], None],
    proposal: Callable[[dict[str, Any], list[Point]], None],
    capture: bool = False,
    replay: bool = False,
    base: SearchSnapshot | None = None,
    forced: int | None = None,
    head: PreparedHead | None = None,
    replica_seed: int | None = None,
    boundary: Callable[[Boundary], None] | None = None,
) -> dict[str, Any]:
    # Only a logical proposal cap terminates exact replay/fork work.
    return search_spatial(
        problem,
        seed,
        budget,
        est_only=True,
        optimize_est=True,
        protect_macro_parent_slots=True,
        defer_archive_diagnostics=True,
        compact_seen=True,
        retain_proposal_trace=False,
        max_proposals=cap,
        upper_hooks=SpatialHooks(
            control,
            capture=capture,
            observe_only=arm == "v2fast",
            forced=forced,
            prepared=head,
            future_seed=replica_seed,
            source=BASE,
            on_boundary=boundary,
        ),
        clock=(lambda: 0.0) if replay else perf_counter,
        resume=base,
        macro_selector=StateTrigger() if arm == "v2fast" else None,
        on_front_change=front,
        on_proposal=proposal,
    )


def calibrate_one(problem: ProblemInstance, limits: Limits) -> dict[str, Any]:
    """Measure live v2fast draws and post-initialization exact work on one calibration source."""
    d = 0

    def count(row: dict[str, Any], front: list[Point]) -> None:
        nonlocal d
        d += 1
        if d % 1024 == 0:
            _rss()

    start = perf_counter()
    result = _search(
        problem,
        arm="v2fast",
        seed=SEED,
        budget=limits.budget(len(problem.jobs)),
        cap=limits.max_proposals,
        control=None,
        front=lambda row: None,
        proposal=count,
    )
    if result["state"] != "complete" or not d:
        raise RuntimeError("Calibration source produced no completed search draws")
    e0 = len(result["initialization"]) + result["counts"]["bill4_exact_trials"]
    return dict(
        draws=d,
        post_init_exact=result["exact_scoring_count"] - e0,
        init_exact=e0,
        elapsed_s=perf_counter() - start,
        peak_rss_gib=_rss(),
        stop=result["stop"],
    )


def calibration_medians(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Round independent per-size medians half up, with a positive floor."""
    from statistics import median

    return {
        str(size): {
            key: max(1, math.floor(median([r[field] for r in rows if r["jobs"] == size]) + 0.5))
            for key, field in (("D", "draws"), ("E", "post_init_exact"))
        }
        for size in SIZES
    }


def _snapshot(result: dict[str, Any], expected_draw: int) -> SearchSnapshot:
    state = result["upper_v2_snapshot"]
    if not isinstance(state, SearchSnapshot) or state.pending is not None:
        raise RuntimeError("Replay did not yield a clean snapshot")
    if state.completed_draws != expected_draw:
        raise RuntimeError("Replay skipped the selected logical block head")
    return state


def _audit_archive(problem: ProblemInstance, archive: Sequence[dict[str, Any]]) -> int:
    sample = sorted({0, len(archive) // 2, len(archive) - 1}) if archive else []
    for index in sample:
        row = archive[index]
        ms = tuple(row["ms"])
        os = tuple(row.get("os", [i // 2 for i in range(len(ms))]))
        ev = evaluate(problem, Genotype(ms, os), Schedule(tuple(row["starts"])))
        if not ev.feasible or (ev.flow, ev.bill, ev.tou, ev.demand) != (
            row["flow"],
            row["bill"],
            row["tou"],
            tuple(row["demand"]),
        ):
            raise AssertionError("Independent exact archive audit disagreed")
    return len(sample)


class _BranchTape:
    def __init__(self, initial: UtilityFrame, snap: SearchSnapshot) -> None:
        self.initial = initial
        self.events = [(0, initial.scores(snap.archive_front)[2])]
        self.base = snap.exact
        self.d = self.exact = self.windows = 0
        self.start = perf_counter()
        self.horizons: dict[str, dict[str, Any]] = {}

    def front(self, row: dict[str, Any]) -> None:
        self.events.append((row["exact"] - self.base, self.initial.scores(row["front"])[2]))

    def proposal(self, row: dict[str, Any], front: list[Point]) -> None:
        self.d += 1
        self.exact += row.get("reward_exact", 0)
        self.windows += row.get("exact_work_windows", 0)
        if self.d in HORIZONS:
            self.record(self.d, front)

    def record(self, horizon: int, front: Sequence[Point]) -> None:
        h, q, u = self.initial.scores(front)
        self.horizons[str(horizon)] = dict(
            H=h,
            Q=q,
            U=u,
            realized_draws=self.d,
            exact_delta=self.exact,
            work_windows_delta=self.windows,
            elapsed_s=perf_counter() - self.start,
        )


def _fork(
    problem: ProblemInstance,
    state: SearchSnapshot,
    head: PreparedHead,
    initial: UtilityFrame,
    future: int,
    action: int,
    norms: dict[str, int],
) -> dict[str, Any]:
    tape = _BranchTape(initial, state)
    result = _search(
        problem,
        arm="a",
        seed=SEED,
        budget=1.0,
        cap=state.completed_draws + HORIZONS[-1],
        control=UpperV2(PurePriorA(), draw_scale=norms["D"], exact_scale=norms["E"]),
        front=tape.front,
        proposal=tape.proposal,
        replay=True,
        base=state,
        forced=action,
        head=head,
        replica_seed=future,
    )
    if result["exact_scoring_count"] - state.exact != tape.exact:
        raise AssertionError("Branch exact counter does not match the committed tape")
    if tape.d != HORIZONS[-1]:
        if result["stop"] != "no_moves":
            raise RuntimeError("Unexpected incomplete forced branch")
        front = [(r["flow"], r["bill"]) for r in result["archive"]]
        for horizon in HORIZONS:
            if str(horizon) not in tape.horizons:
                tape.record(horizon, front)
    audits = _audit_archive(problem, result["archive"])
    _rss()
    return dict(horizons=tape.horizons, events=tape.events, audits=audits, stop=result["stop"])


def _sensitivity(branches: list[dict[str, Any]], reference: int) -> None:
    ref = branches[reference]
    for branch in branches:
        for horizon, values in branch["horizons"].items():
            cap = min(values["exact_delta"], ref["horizons"][horizon]["exact_delta"])
            for label, b in (("U_common_exact", branch), ("ref_U_common_exact", ref)):
                events = b["events"]
                idx = bisect_right(events, cap, key=lambda event: event[0])
                values[label] = events[idx - 1][1]
            values["common_exact"] = cap
    for branch in branches:
        branch.pop("events")


def _features(x: MenuFeatures | None) -> dict[str, Any] | None:
    if x is None:
        return None
    return dict(
        global_vector=x.global_vector.tolist(),
        regions=x.regions.tolist(),
        parents=x.parents.tolist(),
        options=x.options.tolist(),
        contrast_weights=x.contrast_weights.tolist(),
        option_parents=x.option_parents,
    )


def _phase(
    problem: ProblemInstance,
    source: Source,
    chunk: SearchSnapshot,
    norms: dict[str, int],
    stage: int,
    duplicate: bool,
    wall_offset: float,
    block_sha: str,
) -> dict[str, Any]:
    assert chunk.controller is not None
    control = UpperV2(_scorer(source.arm), draw_scale=norms["D"], exact_scale=norms["E"])
    control.restore(problem, chunk.controller)
    head = control.prepare(
        chunk.members,
        chunk.archive_front,
        chunk.frame,
        chunk.completed_draws,
        chunk.exact,
    )
    logits = PurePriorA().logits(head.features).tolist() if head.features is not None else [0.0]
    r = max(range(len(logits)), key=logits.__getitem__)
    replicas = []
    for replica in (1, 2):
        future = future_seed(source.opaque, stage, replica)
        branches = [
            _fork(problem, chunk, head, control.initial, future, action, norms)
            for action in range(len(head.menu))
        ]
        _sensitivity(branches, r)
        replicas.append(dict(seed=future, branches=branches))
    return dict(
        stage=stage,
        draw=chunk.completed_draws,
        duplicate_stage=duplicate,
        live_wall_offset_s=wall_offset,
        live_block_sha256=block_sha,
        prefix_exact=chunk.exact,
        singleton=len(logits) == 1,
        reference=r,
        prior_logits=logits,
        menu=[
            dict(
                parent=o.proposal.parent.ms,
                child=o.child,
                kind=o.kind,
                operator=o.proposal.mutation.operator if o.proposal.mutation is not None else None,
            )
            for o in head.menu
        ],
        features=_features(head.features),
        replicas=replicas,
    )


def run_source(
    problem: ProblemInstance,
    source: Source,
    norms: dict[str, int],
    limits: Limits,
) -> dict[str, Any]:
    """Run one real timed source, verified clean-boundary replay, and its two-replica forks."""
    start = perf_counter()
    live = PrefixJournal(start)
    live_result = _search(
        problem,
        arm=source.arm,
        seed=SEED,
        budget=limits.budget(source.jobs),
        cap=limits.max_proposals,
        control=UpperV2(
            _scorer(source.arm),
            draw_scale=norms["D"],
            exact_scale=norms["E"],
        ),
        front=live.front,
        proposal=live.proposal,
        boundary=live.boundary,
    )
    if live_result["state"] != "complete" or live_result["stop"] not in (
        "budget",
        "proposal_limit",
        "no_moves",
    ):
        raise RuntimeError("Source did not reach a valid spatial prefix")
    live_seconds = perf_counter() - start
    live_stop = live_result["stop"]
    del live_result
    if not live.blocks:
        live.mark()
    replay = PrefixJournal(perf_counter())
    state = None
    stages = []
    last = -1
    replay_s = fork_s = 0.0
    for stage, draw in zip(PHASES, stage_draws(live.d), strict=True):
        duplicate = draw == last
        if not duplicate:
            time = perf_counter()
            first_block = len(replay.blocks)
            result = _search(
                problem,
                arm=source.arm,
                seed=SEED,
                budget=1.0,
                cap=draw,
                control=UpperV2(_scorer(source.arm), draw_scale=norms["D"], exact_scale=norms["E"]),
                front=replay.front,
                proposal=replay.proposal,
                replay=True,
                capture=True,
                base=state,
            )
            state = _snapshot(result, draw)
            del result
            if draw == 0:
                replay.mark()
            for block in range(first_block, len(replay.blocks)):
                if replay.blocks[block][0] != live.blocks[block][0]:
                    raise RuntimeError(f"Live/replay trajectory mismatch at draw {block * BLOCK}")
            replay_s += perf_counter() - time
        assert state is not None
        _rss()
        time = perf_counter()
        block_sha, offset = live.blocks[draw // BLOCK]
        stages.append(_phase(problem, source, state, norms, stage, duplicate, offset, block_sha))
        last = draw
        fork_s += perf_counter() - time
    return dict(
        live_completed_draws=live.d,
        live_stop=live_stop,
        live_seconds=live_seconds,
        replay_seconds=replay_s,
        forks_seconds=fork_s,
        wall_seconds=perf_counter() - start,
        rss_peak_gib=_rss(),
        boundary_mode="live verified physical replay",
        logical_replay_clock="fixed; source elapsed offset retained separately",
        stages=stages,
    )
