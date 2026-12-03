"""G1.5 additive candidate-pool, seen-avoidance, peak-shave, and block-leverage diagnostics."""

from __future__ import annotations

import itertools
import math
import struct
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from random import Random
from statistics import mean
from time import perf_counter
from typing import Any

import numpy as np

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.experiments.campaign.support import process_peak_rss_gb
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, SkeletonCurve
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal, regional_signals
from geo_llm_scheduler.neural_timing.spatial_moves import Pair, apply_moves
from geo_llm_scheduler.neural_timing.upper_v2_candidates import (
    BLOCK,
    KINDS,
    CandidateMenu,
    Option,
    Parent,
    _receiver_route,
    _shortlist,
    select_parents,
)
from geo_llm_scheduler.neural_timing.upper_v2_features import UtilityFrame
from geo_llm_scheduler.neural_timing.upper_v2_g1 import (
    BASE,
    PHASES,
    PREFIX,
    Limits,
    PrefixJournal,
    Source,
    _audit_archive,
    _scorer,
    _search,
    _snapshot,
    future_seed,
    stage_draws,
)
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import ARMS, FAMILIES, SEED, SIZES, encoded
from geo_llm_scheduler.neural_timing.upper_v2_g1_stats import ReplicateScores, tuple_argmax
from geo_llm_scheduler.neural_timing.upper_v2_policy import (
    ControllerState,
    PreparedHead,
    PurePriorA,
    UpperV2,
)
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot

DIAG_ARMS = (
    "M0_baseline",
    "M1_seen_filter_coloc",
    "M2_peak_shave_op",
    "M3_block32_steer",
)
DIAG_HORIZONS = (32, 128, 512)
EVACUATE = "macro_evacuate_heavy"
SHIFT_TOU = "macro_shift_tou"
PEAK = "macro_peak_shave_exact"
NO_CERT = "macro_evacuate_fallback_no_cert"
NO_MOVE = "macro_evacuate_fallback_no_move"
PEAK_OPERATORS = (PEAK, NO_CERT, NO_MOVE)
KIND_NAMES = {
    0: "micro_delegate",
    1: "targeted_cross_micro",
    2: "macro_transfer_or_peak",
    3: "macro_evacuate_or_shift_tou",
    4: "macro_colocate_intra",
    5: "macro_balance_intra",
}


def select_diag_18(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically select 18 balanced G1 sources (6/size, 2/arm/size, 10 families, 5 folds)."""
    g1_rows = list(manifest["g1_60"])
    if len(g1_rows) != 60:
        raise ValueError("Manifest g1_60 must contain exactly 60 sources")
    per_size_combos: list[list[tuple[dict[str, Any], ...]]] = []
    for size in SIZES:
        size_rows = sorted(
            (r for r in g1_rows if r["jobs"] == size),
            key=lambda r: (r["family"], r["fold"], r["arm"], r["opaque"]),
        )
        by_arm = {arm: [r for r in size_rows if r["arm"] == arm] for arm in ARMS}
        eligible: list[tuple[dict[str, Any], ...]] = []
        for a_pair in itertools.combinations(by_arm["a"], 2):
            for z_pair in itertools.combinations(by_arm["zero"], 2):
                for v_pair in itertools.combinations(by_arm["v2fast"], 2):
                    candidate: tuple[dict[str, Any], ...] = (*a_pair, *z_pair, *v_pair)
                    if len({r["family"] for r in candidate}) == 6:
                        eligible.append(candidate)
        if not eligible:
            raise ValueError(f"No valid 6-source balanced subset for size {size}")
        eligible.sort(key=lambda c: tuple(r["opaque"] for r in c))
        per_size_combos.append(eligible)

    best_score: tuple[int, int, int, tuple[str, ...]] | None = None
    best_selection: list[dict[str, Any]] = []
    # Keep at most one sorted representative per unique family subset (preferring 5-fold coverage).
    reduced: list[list[tuple[frozenset[int], frozenset[int], tuple[dict[str, Any], ...]]]] = []
    for combos in per_size_combos:
        by_fams: dict[frozenset[int], tuple[int, frozenset[int], tuple[dict[str, Any], ...]]] = {}
        for combo in combos:
            fams = frozenset(r["family"] for r in combo)
            folds = frozenset(r["fold"] for r in combo)
            prev = by_fams.get(fams)
            if prev is None or len(folds) > prev[0]:
                by_fams[fams] = (len(folds), folds, combo)
        reduced.append([(fams, val[1], val[2]) for fams, val in by_fams.items()])

    all_families = frozenset(FAMILIES)
    # Fast exact search: iterate family-deduped 50/100 pairs (<= 210^2) and match 200 buckets.
    for f50, folds50, c50 in reduced[0]:
        for f100, folds100, c100 in reduced[1]:
            f50_100 = f50 | f100
            need = all_families - f50_100
            if len(need) > 6:
                continue
            overlap = f50 & f100
            for f200, folds200, c200 in reduced[2]:
                if not need <= f200:
                    continue
                if (overlap & f200) and best_score is not None and best_score[2] == -2:
                    continue
                merged = [*c50, *c100, *c200]
                fams = f50_100 | f200
                folds = folds50 | folds100 | folds200
                fam_counts = Counter(r["family"] for r in merged)
                score = (
                    len(fams),
                    len(folds),
                    -max(fam_counts.values()),
                    tuple(r["opaque"] for r in merged),
                )
                if (
                    best_score is None
                    or score[:3] > best_score[:3]
                    or (score[:3] == best_score[:3] and score[3] < best_score[3])
                ):
                    best_score = score
                    best_selection = sorted(merged, key=lambda r: (r["jobs"], r["opaque"]))
                    if best_score[:3] == (10, 5, -2):
                        return best_selection

    if best_score is None or best_score[0] < len(FAMILIES) or best_score[1] < 5:
        raise ValueError("Unable to cover all 10 families and 5 folds in 18-source selection")
    return best_selection


def snapshot_seen_key(snapshot: SearchSnapshot, ms: MS) -> MS | bytes:
    """Compute the exact membership key matching snapshot's seen storage format."""
    fmt = snapshot.layout.seen_format
    return struct.Struct(fmt).pack(*ms) if fmt is not None else ms


def _make_menu_option(
    candidates: CandidateMenu,
    occupied: set[MS],
    parents: Sequence[Parent],
    parent_idx: int,
    kind: int,
    operator: str,
    moves: dict[int, Pair],
    *,
    min_changed: int,
    empty: tuple[str, ...] = (),
    receiver: int | None = None,
) -> Option | None:
    parent = parents[parent_idx].curve
    effective = {
        j: pair for j, pair in sorted(moves.items()) if parent.ms[2 * j : 2 * j + 2] != pair
    }
    if len(effective) < min_changed:
        return None
    mutation = apply_moves(candidates.domain.problem, parent.ms, operator, effective)
    assert mutation is not None
    if not candidates.domain.valid(mutation.ms) or mutation.ms in occupied:
        return None
    changed = tuple(
        index
        for j in mutation.touched
        for index in (2 * j, 2 * j + 1)
        if parent.ms[index] != mutation.ms[index]
    )
    label = candidates.region_labels[receiver] if receiver is not None else None
    proposal = SpatialProposal(
        parent,
        "macro" if kind >= 2 else "micro",
        mutation,
        empty,
        label,
        kind - 2 if kind >= 2 else None,
    )
    return Option(parent_idx, kind, proposal, changed)


def _m1_macro_move(
    candidates: CandidateMenu,
    ms: MS,
    kind: int,
    block: int,
    retry: int,
    rng: Random,
) -> tuple[dict[int, Pair], int | None]:
    """Generate a heavy evacuation, cheaper-TOU shift, or within-region colocation."""
    domain = candidates.domain
    by_region: dict[int, list[int]] = {r: [] for r in domain.routing_regions}
    for j, p in enumerate(ms[::2]):
        by_region[domain.regions[p]].append(j)
    fractions = (0.25, 0.45, 0.70, 0.90)
    fraction = fractions[(block // 3 + retry) % len(fractions)]
    if kind == 4:
        eligible = [
            (rows, r)
            for r, jobs in by_region.items()
            if len(
                rows := [
                    j for j in jobs if ms[2 * j] != ms[2 * j + 1] and candidates.colocated[j][r]
                ]
            )
            >= 2
        ]
        if not eligible:
            return {}, None
        rows, receiver = rng.choice(eligible)
        target = min(len(rows), max(2, math.ceil(fraction * len(rows))))
        order = _order_jobs(domain.work, rows, retry, rng)
        load = candidates.loads(ms)
        moves: dict[int, Pair] = {}
        for j in order[:target]:
            incumbent = (ms[2 * j], ms[2 * j + 1])
            wp, wd = candidates.op_work[2 * j : 2 * j + 2]
            load[incumbent[0]] -= wp
            load[incumbent[1]] -= wd
            routes = _shortlist(candidates.colocated[j][receiver], block + retry + j, None)
            pair = _receiver_route(
                routes,
                load,
                wp,
                wd,
                domain.problem.jobs[j].kv_delay,
                incumbent,
                balance=False,
            )
            load[pair[0]] += wp
            load[pair[1]] += wd
            if pair != incumbent:
                moves[j] = pair
        return moves, receiver

    pairs: list[tuple[list[int], int, float]] = []
    for source, jobs in by_region.items():
        for sink in domain.routing_regions:
            if sink == source:
                continue
            if kind == 3 and domain.region_tariff_proxy[sink] >= domain.region_tariff_proxy[source]:
                continue
            rows = [j for j in jobs if sink in domain.groups[j]]
            if len(rows) >= 2:
                pairs.append((rows, sink, len(rows) / len(jobs)))
    if not pairs:
        return {}, None
    if kind == 2:
        max_cov = max(pair[2] for pair in pairs)
        pairs = [pair for pair in pairs if pair[2] == max_cov]
    rows, sink, _ = rng.choice(pairs)
    target = len(rows) if kind == 2 else min(len(rows), max(2, math.ceil(fraction * len(rows))))
    order = _order_jobs(domain.work, rows, retry, rng)
    return _reconstruct_transfer(candidates, ms, order[:target], sink, block + retry), sink


def _order_jobs(work: Sequence[float], rows: Sequence[int], retry: int, rng: Random) -> list[int]:
    if retry == 0:
        return sorted(rows, key=lambda j: (-work[j], j))
    noisy = list(rows)
    rng.shuffle(noisy)
    return sorted(noisy, key=lambda j: -work[j] * (0.75 + 0.5 * rng.random()))


def _reconstruct_transfer(
    candidates: CandidateMenu,
    ms: MS,
    selected_jobs: Sequence[int],
    sink: int,
    shift: int,
) -> dict[int, Pair]:
    domain = candidates.domain
    load = candidates.loads(ms)
    moves: dict[int, Pair] = {}
    for j in selected_jobs:
        incumbent = (ms[2 * j], ms[2 * j + 1])
        wp, wd = candidates.op_work[2 * j : 2 * j + 2]
        routes = _shortlist(domain.groups[j][sink], shift + j, None)
        pair = _receiver_route(
            routes,
            load,
            wp,
            wd,
            domain.problem.jobs[j].kv_delay,
            incumbent,
            balance=False,
        )
        load[pair[0]] += wp
        load[pair[1]] += wd
        if pair != incumbent:
            moves[j] = pair
    return moves


def _peak_shave_move(
    candidates: CandidateMenu,
    parent_ms: MS,
    ref: Candidate,
    block: int,
    retry: int,
    rng: Random,
) -> tuple[dict[int, Pair], int | None]:
    """Target peak 900s-window jobs in highest-demand region from already-certified archive."""
    domain = candidates.domain
    regions = domain.routing_regions
    if len(regions) < 2:
        return {}, None
    labels = candidates.region_labels
    demand_regions = sorted(
        (r for r in regions if ref.evaluation.demand[labels[r]] > 0.0),
        key=lambda r: (-ref.evaluation.demand[labels[r]], r),
    )
    if not demand_regions:
        return {}, None
    by_region: dict[int, list[int]] = {r: [] for r in regions}
    for j, p in enumerate(parent_ms[::2]):
        by_region[domain.regions[p]].append(j)
    src = next(
        (r for r in demand_regions if sum(len(domain.groups[j]) > 1 for j in by_region[r]) >= 2),
        None,
    )
    if src is None:
        return {}, None

    movable = [j for j in by_region[src] if len(domain.groups[j]) > 1]
    orig_src = labels[src]
    win_tuple = ref.evaluation.windows[orig_src]
    w_peak = max(range(len(win_tuple)), key=lambda w: (win_tuple[w], -w)) if win_tuple else 0
    w_lo, w_hi = 900.0 * w_peak, 900.0 * (w_peak + 1)
    problem = domain.problem
    overlaps: dict[int, float] = {}
    for j in movable:
        ov = 0.0
        for op in (2 * j, 2 * j + 1):
            a = ref.schedule.starts[op]
            b = a + problem.profile(op).duration
            ov += max(0.0, min(b, w_hi) - max(a, w_lo))
        overlaps[j] = ov

    signals = {s.region: s for s in regional_signals(domain)}
    ranked_sinks = sorted(
        (
            dst
            for dst in regions
            if dst != src
            and sum(dst in domain.groups[j] and overlaps[j] > 0.0 for j in movable) >= 2
        ),
        key=lambda r: (signals[r].demand_rate, signals[r].mean_tou, r),
    )
    if not ranked_sinks:
        return {}, None
    sink = ranked_sinks[retry % len(ranked_sinks)]
    eligible = [j for j in movable if sink in domain.groups[j]]
    eligible = [j for j in eligible if overlaps[j] > 0.0]
    if len(eligible) < 2:
        return {}, None
    if retry == 0:
        ordered = sorted(eligible, key=lambda j: (-overlaps[j], -domain.work[j], j))
    else:
        shuffled = list(eligible)
        rng.shuffle(shuffled)
        ordered = sorted(
            shuffled,
            key=lambda j: (
                -(overlaps[j] > 0.0),
                -overlaps[j] * (0.7 + 0.6 * rng.random()),
                -domain.work[j],
            ),
        )
    frac = (0.35, 0.60, 0.85, 1.0)[retry % 4]
    target = min(len(ordered), max(2, math.ceil(frac * len(ordered))))
    return _reconstruct_transfer(candidates, parent_ms, ordered[:target], sink, block + retry), sink


def _build_diag_menu(
    candidates: CandidateMenu,
    parents: Sequence[Parent],
    block: int,
    root_seed: int,
    seen_check: Callable[[MS], bool],
    *,
    peak_shave: bool,
    archive_members: Sequence[Candidate],
    telemetry: dict[str, Any],
) -> tuple[Option, ...]:
    """Build the shared slots first, reserving their children against slot 6 collisions."""
    started = perf_counter()
    occupied: set[MS] = set()
    slots: dict[int, Option] = {}
    counts: Counter[str] = Counter(attempts=0, retries=0, exhausted=0, fallback_seen=0)

    def build_slot(slot: int, parent_idx: int, kind: int) -> None:
        parent = parents[parent_idx].curve.ms
        ref = None
        if slot == 6 and peak_shave:
            ref = next((c for c in archive_members if c.genotype.ms == parent), None)
        fallback = None
        for retry in range(4):
            counts["attempts"] += 1
            counts["retries"] += int(retry > 0)
            seed = derive(root_seed, "g15-m1", block, slot, parent, retry)
            rng = Random(seed)
            empty: tuple[str, ...] = ()
            receiver = None
            if kind == 0:
                move, empty = candidates.domain.propose(parent, rng)
                if move is None:
                    continue
                operator = move.operator
                moves = {j: (move.ms[2 * j], move.ms[2 * j + 1]) for j in move.touched}
            elif kind == 1:
                operator = KINDS[1]
                moves = candidates._cross(parent, rng)
            elif slot == 6 and peak_shave and ref is not None:
                operator = PEAK
                moves, receiver = _peak_shave_move(candidates, parent, ref, block, retry, rng)
            else:
                operator = {2: EVACUATE, 3: SHIFT_TOU, 4: KINDS[4]}[kind]
                if slot == 6 and peak_shave:
                    operator = NO_CERT
                moves, receiver = _m1_macro_move(candidates, parent, kind, block, retry, rng)

            option = make_option(parent_idx, kind, operator, moves, receiver, empty)
            if operator == PEAK and option is None:
                moves, receiver = _m1_macro_move(
                    candidates, parent, kind, block, retry, Random(seed)
                )
                option = make_option(parent_idx, kind, NO_MOVE, moves, receiver, ())
            if option is None:
                continue
            assert option.child is not None
            if not seen_check(option.child):
                slots[slot] = option
                occupied.add(option.child)
                return
            if fallback is None:
                fallback = option
        counts["exhausted"] += 1
        if fallback is not None:
            assert fallback.child is not None
            slots[slot] = fallback
            occupied.add(fallback.child)
            counts["fallback_seen"] += 1

    def make_option(
        parent_idx: int,
        kind: int,
        operator: str,
        moves: dict[int, Pair],
        receiver: int | None,
        empty: tuple[str, ...],
    ) -> Option | None:
        return _make_menu_option(
            candidates,
            occupied,
            parents,
            parent_idx,
            kind,
            operator,
            moves,
            min_changed=2 if kind >= 2 else 1,
            receiver=receiver,
            empty=empty,
        )

    p_count = len(parents)
    for i in range(p_count):
        build_slot(i, i, 0)
    for offset in range(min(2, p_count)):
        build_slot(4 + offset, (block + offset) % p_count, 1)
    # Reserve slot 7 before constructing slot 6 so a new peak child cannot displace slot 7.
    build_slot(7, (block + 1) % p_count, 3 + block % 2)
    build_slot(6, block % p_count, 2)
    telemetry.update(
        elapsed_ms=(perf_counter() - started) * 1_000,
        **counts,
        slots=list(sorted(slots)),
    )
    if slots:
        return tuple(option for _, option in sorted(slots.items()))
    return (Option(0, 0, SpatialProposal(parents[0].curve, "micro", None), ()),)


class _BlockSteerUpperV2(UpperV2):
    """UpperV2 controller steering offsets 1..31 of block 0 before reverting cleanly."""

    def __init__(
        self,
        scorer: PurePriorA,
        *,
        draw_scale: int,
        exact_scale: int,
        steer_start: int,
        seen_set: set[MS | bytes],
        seen_format: str | None,
        matched_continuation: tuple[Any, ...] | None = None,
    ) -> None:
        super().__init__(scorer, draw_scale=draw_scale, exact_scale=exact_scale)
        self.steer_start = steer_start
        self.steer_end = steer_start + BLOCK
        self._seen = seen_set
        self._struct = struct.Struct(seen_format) if seen_format is not None else None
        self._matched_continuation = matched_continuation
        self._local_seen: set[MS | bytes] = set()
        self.steer_parent_ms: MS | None = None
        self.steer_child_ms: MS | None = None
        self.steer_kind: int = 0
        self._steer_rng = Random(derive(SEED, "upper-v2", "g15-m3-steer"))
        self.steering: Counter[str] = Counter(
            steered_steps=0,
            continuation_steps=0,
            child_alive_steps=0,
            parent_fallback_steps=0,
            random_fallback_steps=0,
            macro16_fired=0,
        )

    def restore(
        self, problem: ProblemInstance, state: ControllerState, *, counterfactual: bool = False
    ) -> None:
        """Restore the standard state with a deterministic pre-rekey steering stream."""
        super().restore(problem, state, counterfactual=counterfactual)
        self._steer_rng = Random(derive(state.candidate_seed, "upper-v2", "g15-m3-steer"))

    def rekey(self, seed: int) -> None:
        """Isolate the first block intervention from all later standard draws."""
        super().rekey(seed)
        self._steer_rng = Random(derive(seed, "upper-v2", "g15-m3-steer"))

    def _is_seen(self, ms: MS) -> bool:
        key: MS | bytes = self._struct.pack(*ms) if self._struct is not None else ms
        return key in self._seen or key in self._local_seen

    def _mark_local(self, ms: MS) -> None:
        key: MS | bytes = self._struct.pack(*ms) if self._struct is not None else ms
        self._local_seen.add(key)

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
        if d == self.steer_start and head is not None and forced is not None:
            proposal = super().propose(members, front, frame, d, exact, forced=forced, head=head)
            chosen = head.menu[forced]
            self.steer_parent_ms = chosen.proposal.parent.ms
            self.steer_child_ms = chosen.child
            self.steer_kind = chosen.kind
        elif self.steer_start < d < self.steer_end:
            if forced is not None or head is not None:
                raise ValueError("Forcing a continuation action would change the action space")
            proposal = self._steer(members, d)
        else:
            if d >= self.steer_end:
                self._local_seen.clear()
                if self._matched_continuation is not None:
                    self.continuation_rng.setstate(self._matched_continuation)
                    self._matched_continuation = None
            return super().propose(members, front, frame, d, exact, forced=forced, head=head)
        if proposal.mutation is not None:
            self._mark_local(proposal.mutation.ms)
        return proposal

    def _steer(self, members: Sequence[SkeletonCurve], d: int) -> SpatialProposal:
        rng = self._steer_rng
        by_ms = {m.ms: m for m in members}
        child = by_ms.get(self.steer_child_ms) if self.steer_child_ms is not None else None
        self.steering["child_alive_steps"] += int(child is not None)
        if rng.random() >= 0.75:
            self.steering["continuation_steps"] += 1
            return self.candidates.continuation(members, rng)
        self.steering["steered_steps"] += 1
        focused = child
        if focused is None:
            focused = by_ms.get(self.steer_parent_ms) if self.steer_parent_ms is not None else None
            if focused is not None:
                self.steering["parent_fallback_steps"] += 1
            else:
                self.steering["random_fallback_steps"] += 1
                focused = members[rng.randrange(len(members))]
        proposal = self._steered_move(focused, d, rng)
        self.steering["macro16_fired"] += int(proposal.family == "macro")
        return proposal

    def _steered_move(self, focused: SkeletonCurve, d: int, rng: Random) -> SpatialProposal:
        domain = self.candidates.domain
        fallback: SpatialProposal | None = None
        for retry in range(2):
            proposal: SpatialProposal | None = None
            if self.steer_kind in (2, 3) and d == self.steer_start + 16:
                moves, rec = _m1_macro_move(
                    self.candidates,
                    focused.ms,
                    self.steer_kind,
                    self.steer_start // BLOCK,
                    retry,
                    rng,
                )
                eff = {
                    j: pair for j, pair in moves.items() if focused.ms[2 * j : 2 * j + 2] != pair
                }
                if len(eff) >= 2:
                    operator = EVACUATE if self.steer_kind == 2 else SHIFT_TOU
                    mut = apply_moves(domain.problem, focused.ms, operator, eff)
                    if mut is not None and domain.valid(mut.ms):
                        label = self.candidates.region_labels[rec] if rec is not None else None
                        proposal = SpatialProposal(
                            focused, "macro", mut, (), label, self.steer_kind - 2
                        )
            elif self.steer_kind == 1 and rng.random() < 0.5:
                moves = self.candidates._cross(focused.ms, rng)
                if moves:
                    mut = apply_moves(domain.problem, focused.ms, KINDS[1], moves)
                    if mut is not None and domain.valid(mut.ms):
                        proposal = SpatialProposal(focused, "micro", mut, ())
            elif self.steer_kind == 4 and rng.random() < 0.5:
                proposal = self._single_colocate(focused, rng)
            if proposal is None:
                mut, empty = domain.propose(focused.ms, rng)
                proposal = SpatialProposal(focused, "micro", mut, empty)
            if fallback is None:
                fallback = proposal
            if proposal.mutation is None or not self._is_seen(proposal.mutation.ms):
                return proposal
        assert fallback is not None
        return fallback

    def _single_colocate(self, focused: SkeletonCurve, rng: Random) -> SpatialProposal | None:
        domain = self.candidates.domain
        eligible = []
        for j, (p, d) in enumerate(zip(focused.ms[::2], focused.ms[1::2], strict=True)):
            if p != d:
                r = domain.regions[p]
                colocs = self.candidates.colocated[j].get(r, ())
                if colocs:
                    eligible.append((j, colocs))
        if not eligible:
            return None
        j, colocs = rng.choice(eligible)
        pair = rng.choice(colocs)
        mut = apply_moves(domain.problem, focused.ms, "micro_steer_coloc", {j: pair})
        if mut is None or not domain.valid(mut.ms):
            return None
        return SpatialProposal(focused, "micro", mut, ())


def prepare_arm_head(
    arm: str,
    problem: ProblemInstance,
    chunk: SearchSnapshot,
    norms: dict[str, int],
    telemetry: dict[str, Any] | None = None,
) -> tuple[UpperV2, PreparedHead, list[float], int]:
    """Construct the frozen arm controller and physical menu on an exact snapshot."""
    if arm not in DIAG_ARMS:
        raise ValueError(f"Unknown G1.5 diagnostic arm: {arm}")
    assert chunk.controller is not None
    started = perf_counter()
    control = UpperV2(PurePriorA(), draw_scale=norms["D"], exact_scale=norms["E"])
    control.restore(problem, chunk.controller, counterfactual=True)
    d = chunk.completed_draws
    exact = chunk.exact
    if arm == "M0_baseline":
        head = control.prepare(chunk.members, chunk.archive_front, chunk.frame, d, exact)
    else:
        parents, gap, diversity = select_parents(chunk.members)
        menu = _build_diag_menu(
            control.candidates,
            parents,
            d // BLOCK,
            control.candidate_seed,
            lambda ms: snapshot_seen_key(chunk, ms) in chunk.seen,
            peak_shave=(arm == "M2_peak_shave_op"),
            archive_members=chunk.archive.members,
            telemetry=telemetry if telemetry is not None else {},
        )
        features = (
            control.features.build(
                chunk.members,
                chunk.archive_front,
                chunk.frame,
                control.initial,
                d,
                exact,
                control.observations,
                parents,
                gap,
                diversity,
                menu,
            )
            if menu[0].child is not None
            else None
        )
        head = PreparedHead(
            parents,
            menu,
            features,
            (
                d,
                exact,
                control.candidate_seed,
                chunk.frame,
                chunk.members,
                tuple(chunk.archive_front),
            ),
        )
    logits = PurePriorA().logits(head.features).tolist() if head.features is not None else [0.0]
    ref_idx = tuple_argmax(logits)
    if telemetry is not None:
        telemetry["prepare_ms"] = (perf_counter() - started) * 1_000
    return control, head, logits, ref_idx


class _DiagBranchTape:
    def __init__(self, initial: UtilityFrame, snap: SearchSnapshot) -> None:
        self.initial = initial
        self.events = [(0, initial.scores(snap.archive_front)[2])]
        self.base = snap.exact
        self.d = self.exact = self.windows = 0
        self.start = perf_counter()
        self.horizons: dict[str, dict[str, Any]] = {}
        self.head_telemetry: dict[str, Any] = {}

    def front(self, row: dict[str, Any]) -> None:
        event = (row["exact"] - self.base, self.initial.scores(row["front"])[2])
        if event[0] == self.events[-1][0]:
            self.events[-1] = event
        else:
            self.events.append(event)

    def proposal(self, row: dict[str, Any], front: list[Point]) -> None:
        self.d += 1
        reward_exact = int(row.get("reward_exact", 0))
        self.exact += reward_exact
        self.windows += int(row.get("exact_work_windows", 0))
        if self.d == 1:
            outcome = str(row["outcome"])
            self.head_telemetry = {
                "outcome": outcome,
                "hit_seen": outcome == "duplicate",
                "empty": outcome == "empty",
                "evaluated": outcome in ("retained", "rejected"),
                "retained_library": outcome == "retained",
                "archive_inserted": int(row.get("archive_insertions", 0)) > 0,
                "front_changed": bool(row.get("front_changed", False)),
                "parent_guard_rejected": bool(row.get("parent_guard_rejected", False)),
                "no_witness": outcome == "no_witness",
                "head_exact_delta": reward_exact,
            }
        if self.d in DIAG_HORIZONS:
            self.record(self.d, front)

    def record(self, horizon: int, front: Sequence[Point]) -> None:
        h, q, u = self.initial.scores(front)
        self.horizons[str(horizon)] = {
            "H": h,
            "Q": q,
            "U": u,
            "realized_draws": self.d,
            "exact_delta": self.exact,
            "work_windows_delta": self.windows,
            "elapsed_s": perf_counter() - self.start,
        }


def _fork_diag_branch(
    arm: str,
    problem: ProblemInstance,
    state: SearchSnapshot,
    head: PreparedHead,
    initial: UtilityFrame,
    future: int,
    action: int,
    norms: dict[str, int],
    *,
    matched_continuation: tuple[Any, ...] | None = None,
    capture_continuation: list[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    tape = _DiagBranchTape(initial, state)
    if arm == "M3_block32_steer":
        control: UpperV2 = _BlockSteerUpperV2(
            PurePriorA(),
            draw_scale=norms["D"],
            exact_scale=norms["E"],
            steer_start=state.completed_draws,
            seen_set=state.seen,
            seen_format=state.layout.seen_format,
            matched_continuation=matched_continuation,
        )
    else:
        control = UpperV2(PurePriorA(), draw_scale=norms["D"], exact_scale=norms["E"])

    def observe(row: dict[str, Any], front: list[Point]) -> None:
        tape.proposal(row, front)
        if capture_continuation is not None and tape.d == BLOCK:
            capture_continuation.append(control.continuation_rng.getstate())

    result = _search(
        problem,
        arm="a",
        seed=SEED,
        budget=1.0,
        cap=state.completed_draws + DIAG_HORIZONS[-1],
        control=control,
        front=tape.front,
        proposal=observe,
        replay=True,
        base=state,
        forced=action,
        head=head,
        replica_seed=future,
    )
    if result["exact_scoring_count"] - state.exact != tape.exact:
        raise AssertionError("Diagnostic branch exact counter mismatch")
    if capture_continuation is not None and tape.d < BLOCK:
        capture_continuation.append(control.continuation_rng.getstate())
    if tape.d != DIAG_HORIZONS[-1]:
        if result["stop"] != "no_moves":
            raise RuntimeError("Unexpected incomplete diagnostic branch")
        front = [(r["flow"], r["bill"]) for r in result["archive"]]
        for horizon in DIAG_HORIZONS:
            if str(horizon) not in tape.horizons:
                tape.record(horizon, front)
    audits = _audit_archive(problem, result["archive"])
    _rss()
    return {
        "horizons": tape.horizons,
        "events": tape.events,
        "head": tape.head_telemetry,
        "audits": audits,
        "stop": result["stop"],
        "steering": dict(control.steering) if isinstance(control, _BlockSteerUpperV2) else {},
    }


def _attach_common_exact(branches: list[dict[str, Any]], reference: int) -> None:
    ref = branches[reference]
    for branch in branches:
        for horizon, values in branch["horizons"].items():
            cap = min(values["exact_delta"], ref["horizons"][horizon]["exact_delta"])
            for label, b in (("U_common_exact", branch), ("ref_U_common_exact", ref)):
                values[label] = _event_utility(b, cap)
            values["common_exact"] = cap


def _event_utility(branch: dict[str, Any], cap: int) -> float:
    events = branch["events"]
    return float(events[bisect_right(events, cap, key=lambda event: event[0]) - 1][1])


def _rss() -> float:
    peak = process_peak_rss_gb()
    if not 0 < peak < 2.0:
        raise MemoryError(f"G1.5 worker RSS guard failed: {peak:.3f} GiB")
    return peak


def _verify_historical_m0(current: dict[str, Any], exact: int, historical: dict[str, Any]) -> None:
    if (
        encoded(current["menu"]) != encoded(historical["menu"])
        or current["reference"] != historical["reference"]
        or exact != historical["prefix_exact"]
    ):
        raise ValueError("M0-vs-G1 menu, reference or prefix exact mismatch")
    for now, prev in zip(current["replicas"], historical["replicas"], strict=True):
        if now["seed"] != prev["seed"]:
            raise ValueError("M0-vs-G1 replica seed mismatch")
        for branch, old in zip(now["branches"], prev["branches"], strict=True):
            for horizon in ("128", "512"):
                a, b = branch["horizons"][horizon], old["horizons"][horizon]
                if a["exact_delta"] != b["exact_delta"] or any(
                    not math.isclose(a[key], b[key], rel_tol=0.0, abs_tol=1e-12)
                    for key in ("H", "Q", "U")
                ):
                    raise ValueError(f"M0-vs-G1 terminal metrics mismatch at {horizon}")


def _verify_heads(replicas: Sequence[dict[str, Any]]) -> None:
    first, second = replicas
    for a, b in zip(first["branches"], second["branches"], strict=True):
        if a["head"] != b["head"]:
            raise ValueError("Replica step-0 telemetry diverged before rekey")


def run_diag_source(
    problem: ProblemInstance,
    source: Source,
    norms: dict[str, int],
    *,
    stage_targets: Sequence[tuple[int, int, str | None]] | None = None,
    limits: Limits | None = None,
    historical_stages: Sequence[dict[str, Any]] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Replay one source to its 5 clean boundaries and evaluate all 4 diagnostic arms."""
    start = perf_counter()
    targets: list[tuple[int, int, str | None]]
    if stage_targets is None:
        lim = limits or Limits(max_proposals=32)
        live = PrefixJournal(start)
        res = _search(
            problem,
            arm=source.arm,
            seed=SEED,
            budget=lim.budget(source.jobs) if source.jobs in PREFIX else 60.0 * lim.scale,
            cap=lim.max_proposals,
            control=UpperV2(_scorer(source.arm), draw_scale=norms["D"], exact_scale=norms["E"]),
            front=live.front,
            proposal=live.proposal,
            boundary=live.boundary,
        )
        if res["state"] != "complete":
            raise RuntimeError("Smoke prefix did not complete cleanly")
        if not live.blocks:
            live.mark()
        targets = [
            (ph, dr, live.blocks[dr // BLOCK][0])
            for ph, dr in zip(PHASES, stage_draws(live.d), strict=True)
        ]
    else:
        targets = list(stage_targets)

    replay = PrefixJournal(perf_counter())
    state: SearchSnapshot | None = None
    last_draw = -1
    stage_rows = []
    for index, (stage_ph, draw, expected_sha) in enumerate(targets):
        stage_start = perf_counter()
        duplicate = draw == last_draw
        if not duplicate:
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
        assert state is not None
        if expected_sha is not None and replay.blocks[draw // BLOCK][0] != expected_sha:
            raise RuntimeError(f"G1.5 replay block SHA mismatch at stage {stage_ph}% draw {draw}")
        _rss()
        arms_data: dict[str, Any] = {}
        # Match each M3 branch to the M1 continuation stream at the end of its
        # first block. Only a random state is transferred, after the intervention.
        m1_continuations: dict[int, list[tuple[Any, ...]]] = {}
        for arm in DIAG_ARMS:
            menu_telemetry: dict[str, Any] = {}
            control, head, logits, ref_idx = prepare_arm_head(
                arm, problem, state, norms, menu_telemetry
            )
            replicas = []
            for replica in (1, 2):
                future = future_seed(source.opaque, stage_ph, replica)
                if arm == DIAG_ARMS[1]:
                    m1_continuations[replica] = []
                branches = [
                    _fork_diag_branch(
                        arm,
                        problem,
                        state,
                        head,
                        control.initial,
                        future,
                        action,
                        norms,
                        capture_continuation=m1_continuations[replica]
                        if arm == DIAG_ARMS[1]
                        else None,
                        matched_continuation=m1_continuations[replica][action]
                        if arm == DIAG_ARMS[3]
                        else None,
                    )
                    for action in range(len(head.menu))
                ]
                _attach_common_exact(branches, ref_idx)
                replicas.append({"seed": future, "branches": branches})
            _verify_heads(replicas)
            arms_data[arm] = {
                "singleton": len(logits) == 1,
                "reference": ref_idx,
                "prior_logits": logits,
                "menu": [
                    {
                        "parent": opt.proposal.parent.ms,
                        "child": opt.child,
                        "kind": opt.kind,
                        "operator": opt.proposal.mutation.operator
                        if opt.proposal.mutation is not None
                        else None,
                    }
                    for opt in head.menu
                ],
                "replicas": replicas,
                "menu_telemetry": menu_telemetry,
            }
            if arm == DIAG_ARMS[0] and historical_stages is not None:
                _verify_historical_m0(arms_data[arm], state.exact, historical_stages[index])
                if progress is not None:
                    progress(f"M0-vs-G1 PASS stage={stage_ph} draw={draw}")
        stage_rows.append(
            {
                "stage": stage_ph,
                "draw": draw,
                "duplicate_stage": duplicate,
                "prefix_exact": state.exact,
                "arms": arms_data,
            }
        )
        last_draw = draw
        if progress is not None:
            progress(
                f"stage={stage_ph} done draw={draw} elapsed_s={perf_counter() - stage_start:.3f}"
            )

    return {
        "source": {
            "opaque": source.opaque,
            "jobs": source.jobs,
            "family": source.family,
            "fold": source.fold,
            "arm": source.arm,
            "code_base": BASE,
        },
        "wall_seconds": perf_counter() - start,
        "rss_peak_gib": _rss(),
        "stages": stage_rows,
    }


def _arm_stage_metrics(arm_blob: dict[str, Any]) -> dict[str, Any]:
    _verify_heads(arm_blob["replicas"])
    ref = arm_blob["reference"]
    menu = arm_blob["menu"]
    rep0 = arm_blob["replicas"][0]["branches"]
    rep1 = arm_blob["replicas"][1]["branches"]
    u512_0 = tuple(b["horizons"]["512"]["U"] for b in rep0)
    u512_1 = tuple(b["horizons"]["512"]["U"] for b in rep1)
    u128_0 = tuple(b["horizons"]["128"]["U"] for b in rep0)
    u128_1 = tuple(b["horizons"]["128"]["U"] for b in rep1)
    p512 = ReplicateScores(u512_0, u512_1, ref)
    p128 = ReplicateScores(u128_0, u128_1, ref)
    one, two = p512.winners()
    non_tie = (len(set(u512_0)) > 1) or (len(set(u512_1)) > 1)
    has_dual_win = any(
        u512_0[i] > u512_0[ref] and u512_1[i] > u512_1[ref] for i in range(len(menu))
    )
    one_b = rep1[one]["horizons"]["512"]
    two_b = rep0[two]["horizons"]["512"]
    oracle_common = 0.5 * (
        (one_b["U_common_exact"] - one_b["ref_U_common_exact"])
        + (two_b["U_common_exact"] - two_b["ref_U_common_exact"])
    )
    heads = [b["head"] for b in rep0]
    return {
        "oracle": p512.oracle(),
        "oracle_128": p128.oracle(),
        "oracle_common_exact": oracle_common,
        "non_tie": float(non_tie),
        "dual_win": float(has_dual_win),
        "singleton": float(arm_blob["singleton"]),
        "menu_size": float(len(menu)),
        "hit_seen_rate": mean(float(h["hit_seen"]) for h in heads),
        "empty_rate": mean(float(h["empty"]) for h in heads),
        "evaluated_rate": mean(float(h["evaluated"]) for h in heads),
        "retained_lib_rate": mean(float(h["retained_library"]) for h in heads),
        "archive_ins_rate": mean(float(h["archive_inserted"]) for h in heads),
        "front_changed_rate": mean(float(h["front_changed"]) for h in heads),
        "guard_rej_rate": mean(float(h["parent_guard_rejected"]) for h in heads),
        "heads_by_kind": [
            (
                int(m["kind"]),
                m["operator"] or "empty",
                h,
                u512_0[i] != u512_0[ref] or u512_1[i] != u512_1[ref],
                u512_0[i] > u512_0[ref] and u512_1[i] > u512_1[ref],
            )
            for i, (m, h) in enumerate(zip(menu, heads, strict=True))
        ],
    }


def _absolute_contrast(
    arm: dict[str, Any], baseline: dict[str, Any], horizon: int
) -> dict[str, float]:
    """Decompose the held-out winner relative to M0 at fixed draws and common exact."""
    key = str(horizon)
    replicas = [r["branches"] for r in arm["replicas"]]
    winners = [
        tuple_argmax([branch["horizons"][key]["U"] for branch in branches]) for branches in replicas
    ]
    draws, exact = [], []
    for i, branches in enumerate(replicas):
        compared = (
            baseline["replicas"][i]["branches"][baseline["reference"]],
            branches[arm["reference"]],
            branches[winners[1 - i]],
        )
        endpoints = [branch["horizons"][key] for branch in compared]
        draws.append(tuple(endpoint["U"] for endpoint in endpoints))
        cap = min(endpoint["exact_delta"] for endpoint in endpoints)
        exact.append(tuple(_event_utility(branch, cap) for branch in compared))
    result: dict[str, float] = {}
    for suffix, points in (("", draws), ("_eq", exact)):
        u0, ref, best = map(mean, zip(*points, strict=True))
        result.update(
            {f"B_M{suffix}": ref - u0, f"G_M{suffix}": best - ref, f"T_M{suffix}": best - u0}
        )
    return result


def _stratified_ci(rows: Sequence[dict[str, Any]], key: str, draws: int = 10_000) -> list[float]:
    by_size: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        by_size[r["jobs"]].append(float(r[key]))
    rng = np.random.default_rng(SEED)
    samples = np.zeros(draws, dtype=np.float64)
    for _, grp in sorted(by_size.items()):
        arr = np.asarray(grp, dtype=np.float64)
        picks = rng.integers(0, len(arr), (draws, len(arr)))
        samples += arr[picks].sum(axis=1)
    samples /= max(1, len(rows))
    return [float(x) for x in np.quantile(samples, (0.025, 0.975))]


def analyze_diag_sources(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize step-0 head telemetry, cross-replica Oracle U, and paired arm contrasts."""
    if not results:
        raise ValueError("Cannot analyze zero G1.5 diagnostic sources")
    arm_summaries: dict[str, Any] = {}
    kind_tables: dict[str, Any] = {}
    operator_tables: dict[str, Any] = {}
    absolute: dict[str, Any] = {}

    metric_keys = (
        "oracle",
        "oracle_128",
        "oracle_common_exact",
        "non_tie",
        "dual_win",
        "singleton",
        "menu_size",
        "hit_seen_rate",
        "empty_rate",
        "evaluated_rate",
        "retained_lib_rate",
        "archive_ins_rate",
        "front_changed_rate",
        "guard_rej_rate",
    )

    per_arm_source_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for arm in DIAG_ARMS:
        init_stage_rows = []
        op_counts: dict[str, dict[str, Counter[str]]] = {
            "init": defaultdict(Counter),
            "late": defaultdict(Counter),
        }
        kind_counts: dict[str, dict[int, Counter[str]]] = {
            "init": defaultdict(Counter),
            "late": defaultdict(Counter),
        }
        absolute_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
        work: Counter[str] = Counter()
        steering: Counter[str] = Counter()
        overview_times = []
        peak_slots = 0
        for res in results:
            src = res["source"]
            s_rows = []
            source_absolute: dict[int, list[dict[str, float]]] = defaultdict(list)
            for st in res["stages"]:
                blob = st["arms"][arm]
                m = _arm_stage_metrics(blob)
                bucket = "init" if st["stage"] == 0 else "late"
                for kd, operator, hd, diff_u, win_both in m["heads_by_kind"]:
                    counts = dict(
                        total=1,
                        hit_seen=int(hd["hit_seen"]),
                        empty=int(hd["empty"]),
                        evaluated=int(hd["evaluated"]),
                        retained_lib=int(hd["retained_library"]),
                        archive_ins=int(hd["archive_inserted"]),
                        front_changed=int(hd["front_changed"]),
                        guard_rej=int(hd["parent_guard_rejected"]),
                        diff_u=int(diff_u),
                        win_both=int(win_both),
                    )
                    for tally in (op_counts[bucket][operator], kind_counts[bucket][kd]):
                        tally.update(counts)
                mt = blob["menu_telemetry"]
                work.update(
                    {
                        k: mt[k]
                        for k in ("attempts", "retries", "exhausted", "fallback_seen")
                        if k in mt
                    }
                )
                overview_times.append(
                    mt["prepare_ms"] - st["arms"][DIAG_ARMS[0]]["menu_telemetry"]["prepare_ms"]
                )
                if arm == DIAG_ARMS[2]:
                    peak_slots += 1
                for replica in blob["replicas"]:
                    for branch in replica["branches"]:
                        steering.update(branch["steering"])
                for horizon in DIAG_HORIZONS:
                    source_absolute[horizon].append(
                        _absolute_contrast(blob, st["arms"][DIAG_ARMS[0]], horizon)
                    )
                s_rows.append(m)
                if st["stage"] == 0:
                    init_stage_rows.append({"jobs": src["jobs"], **m})
            for horizon, values in source_absolute.items():
                absolute_rows[horizon].append(
                    dict(
                        jobs=src["jobs"],
                        opaque=src["opaque"],
                        **{k: mean(v[k] for v in values) for k in values[0]},
                    )
                )
            avg_all = {k: mean(r[k] for r in s_rows) for k in metric_keys}
            late_only = [r for st, r in zip(res["stages"], s_rows, strict=True) if st["stage"] > 0]
            avg_late = (
                {k: mean(r[k] for r in late_only) for k in metric_keys} if late_only else avg_all
            )
            per_arm_source_rows[arm].append(
                {
                    "opaque": src["opaque"],
                    "jobs": src["jobs"],
                    "arm": src["arm"],
                    "late": avg_late,
                    **avg_all,
                }
            )

        src_rows = per_arm_source_rows[arm]
        late_src_rows = [{"jobs": r["jobs"], **r["late"]} for r in src_rows]
        arm_summaries[arm] = {
            "overall": {k: mean(r[k] for r in src_rows) for k in metric_keys},
            "overall_oracle_ci95": _stratified_ci(src_rows, "oracle"),
            "init_0": {k: mean(r[k] for r in init_stage_rows) for k in metric_keys},
            "late_20_95": {k: mean(r[k] for r in late_src_rows) for k in metric_keys},
            "late_oracle_ci95": _stratified_ci(late_src_rows, "oracle"),
            "by_size": {
                str(n): {k: mean(r[k] for r in src_rows if r["jobs"] == n) for k in metric_keys}
                for n in SIZES
                if any(r["jobs"] == n for r in src_rows)
            },
            "menu_work": dict(work),
            "prepare_delta_ms_per_block": mean(overview_times),
            "prepare_delta_ms_per_draw": mean(overview_times) / BLOCK,
            "steering": dict(steering),
            "peak_slots": peak_slots,
        }
        kind_tables[arm] = {
            split: {str(k): dict(counts) for k, counts in sorted(tbl.items())}
            for split, tbl in kind_counts.items()
        }
        operator_tables[arm] = {
            split: {k: dict(counts) for k, counts in sorted(tbl.items())}
            for split, tbl in op_counts.items()
        }
        absolute[arm] = {
            str(h): {
                k: dict(mean=mean(r[k] for r in rows), ci95=_stratified_ci(rows, k))
                for k in ("B_M", "G_M", "T_M", "B_M_eq", "G_M_eq", "T_M_eq")
            }
            for h, rows in absolute_rows.items()
        }

    paired_contrasts: dict[str, Any] = {}
    for left, right in (
        ("M1_seen_filter_coloc", "M0_baseline"),
        ("M2_peak_shave_op", "M1_seen_filter_coloc"),
        ("M3_block32_steer", "M1_seen_filter_coloc"),
        ("M2_peak_shave_op", "M0_baseline"),
        ("M3_block32_steer", "M0_baseline"),
    ):
        all_diffs = [
            {"jobs": a["jobs"], "diff": a["oracle"] - b["oracle"]}
            for a, b in zip(per_arm_source_rows[left], per_arm_source_rows[right], strict=True)
        ]
        late_diffs = [
            {"jobs": a["jobs"], "diff": a["late"]["oracle"] - b["late"]["oracle"]}
            for a, b in zip(per_arm_source_rows[left], per_arm_source_rows[right], strict=True)
        ]
        paired_contrasts[f"{left}_minus_{right}"] = {
            "overall_mean": mean(d["diff"] for d in all_diffs),
            "overall_ci95": _stratified_ci(all_diffs, "diff"),
            "late_mean": mean(d["diff"] for d in late_diffs),
            "late_ci95": _stratified_ci(late_diffs, "diff"),
        }

    return {
        "sources": len(results),
        "arms": arm_summaries,
        "paired_contrasts": paired_contrasts,
        "operator_telemetry": kind_tables,
        "operator_by_name": operator_tables,
        "absolute_contrasts": absolute,
    }


def render_diag_report(report: dict[str, Any]) -> str:
    """Format human-readable Markdown summary for G1.5 diagnostic campaign."""
    lines = [
        "# Upper RL v2 G1.5 候选池诊断与块杠杆快测报告",
        "",
        f"源实例数：{report['sources']}（每例 5 阶段，4 臂共享完全相同的物理快照与双副本未来随机流）",
        "",
        "## 一、四臂核心对比（512 提议跨随机未来 Oracle Delta U 与首步精确去重/入库率）",
        "",
        "| 臂 | 全阶段 Oracle (95% CI) | 初始化 0% Oracle | 中后期 20–95% Oracle (95% CI) | 中后期非平局状态率 | 中后期撞 seen 率 | 中后期真进库率 | 中后期推前沿率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in DIAG_ARMS:
        s = report["arms"][arm]
        ov, ci = s["overall"], s["overall_oracle_ci95"]
        in0, lt, lci = s["init_0"], s["late_20_95"], s["late_oracle_ci95"]
        lines.append(
            f"| `{arm}` | {ov['oracle']:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] | "
            f"{in0['oracle']:+.6f} | {lt['oracle']:+.6f} [{lci[0]:+.6f}, {lci[1]:+.6f}] | "
            f"{lt['non_tie']:.1%} | {lt['hit_seen_rate']:.1%} | "
            f"{lt['retained_lib_rate']:.1%} | {lt['front_changed_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## 二、配对方案增量（逐源同快照的臂内 Oracle 差）",
            "",
            "M1 vs M0 衡量候选池联合改造。M2 vs M1 衡量削峰槽替换。"
            "M3 vs M1 衡量相同菜单下的块内引导。",
            "",
            "| 对比项 | 全阶段均值 (95% CI) | 中后期 20–95% 均值 (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for name, c in report["paired_contrasts"].items():
        oci, lci = c["overall_ci95"], c["late_ci95"]
        lines.append(
            f"| `{name}` | {c['overall_mean']:+.6f} [{oci[0]:+.6f}, {oci[1]:+.6f}] | "
            f"{c['late_mean']:+.6f} [{lci[0]:+.6f}, {lci[1]:+.6f}] |"
        )
    lines.extend(["", "## 三、M0 基线中后期 (20–95%) 分算子真实遥测", ""])
    lines.append(
        "| 算子 | 出现次数 | 撞 seen | 完成 exact | 宏保护拒收 | 进库 | 进外档 | 推前沿 | 双未来胜 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    m0_late = report["operator_telemetry"]["M0_baseline"]["late"]
    for kd_str, row in sorted(m0_late.items(), key=lambda kv: int(kv[0])):
        name = KIND_NAMES.get(int(kd_str), kd_str)
        lines.append(
            f"| `{name}` | {row['total']} | {row['hit_seen']} | {row['evaluated']} | "
            f"{row['guard_rej']} | {row['retained_lib']} | {row['archive_ins']} | "
            f"{row['front_changed']} | {row['win_both']} |"
        )
    lines.extend(
        [
            "",
            "## 四、相对 M0 参考的效用分解",
            "",
            "每个视野在另一随机未来选优。共同 exact 在同一副本取 M0 参考、本臂参考、"
            "本臂所选分支三者达到的最小评价数。95% 区间按规模分层重抽样源实例。",
            "",
            "| 臂 | 提议数 | 口径 | $B_M$ 参考增益 | $G_M$ Oracle 余量 | $T_M$ 总潜力 |",
            "|---|---:|---|---:|---:|---:|",
        ]
    )
    for arm in DIAG_ARMS:
        for h, metrics in report["absolute_contrasts"][arm].items():
            for suffix, label in (("", "固定提议"), ("_eq", "同 exact")):
                cells = []
                for key in ("B_M", "G_M", "T_M"):
                    metric = metrics[key + suffix]
                    lo, hi = metric["ci95"]
                    cells.append(f"{metric['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
                lines.append(f"| `{arm}` | {h} | {label} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 五、削峰槽与块内遥测",
            "",
            "| 削峰槽产出 | 命中数 / 尝试槽 | 比例 | 进库 | 进外档 | 推前沿 | 双未来胜 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    m2 = report["operator_by_name"][DIAG_ARMS[2]]
    slots = report["arms"][DIAG_ARMS[2]]["peak_slots"]
    for name in PEAK_OPERATORS:
        total: Counter[str] = Counter()
        for bucket in m2.values():
            total.update(bucket.get(name, {}))
        lines.append(
            f"| `{name}` | {total['total']} / {slots} | {total['total'] / slots:.1%} | "
            f"{total['retained_lib']} | {total['archive_ins']} | "
            f"{total['front_changed']} | {total['win_both']} |"
        )
    lines.extend(
        [
            "",
            "| 臂 | 生成尝试 | 重试 | 耗尽 | 回退撞 seen | 块首增量 ms | 摊销 ms/draw |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, data in report["arms"].items():
        work = data["menu_work"]
        counts = " | ".join(
            str(work.get(k, "–")) for k in ("attempts", "retries", "exhausted", "fallback_seen")
        )
        lines.append(
            f"| `{arm}` | {counts} | {data['prepare_delta_ms_per_block']:+.3f} | "
            f"{data['prepare_delta_ms_per_draw']:+.4f} |"
        )
    lines.append("")
    lines.extend(
        f"- M3 `{k}` 合计 {v:,}" for k, v in report["arms"][DIAG_ARMS[3]]["steering"].items()
    )
    return "\n".join(lines) + "\n"
