"""Fixed-assignment zero-wait diagnostics for the isolated Order B Stage B0."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.pools import MS, _bill4_ms, legal_paths
from geo_llm_scheduler.operators.active_pack import ActivePack
from geo_llm_scheduler.scheduling.resources import ResourceView
from geo_llm_scheduler.scheduling.ssgs import decode, refresh_diagnostics
from geo_llm_scheduler.scheduling.timing import move, packing_moves
from geo_llm_scheduler.utils.numeric import TOL

Order = tuple[int, ...]
L0 = ("zero_target", "short_remaining", "all_prefill_then_decode", "paired_lpt", "paired_spt")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
WINDOWS = (4, 8, 16, 32)
L1 = tuple(f"urgent_{a:g}" for a in ALPHAS) + tuple(f"window_{w}" for w in WINDOWS)
RULE_RANK = {name: i for i, name in enumerate((*L0, *L1))}
B0_EARLY = 1024
B0_FULL = 2048
EARLY = 4096
FULL = 8192
B01_PREFIXES = (B0_EARLY, B0_FULL, EARLY, FULL)
COLOC_LOAD_LIMIT = 1.10
F04_TIMES = (0.25, 0.50, 1.00, 3.00)


@dataclass(frozen=True)
class Witness:
    """An order and its raw native score or independently certified objective."""

    order: Order
    flow: float
    bill: float
    horizon: float
    tou: float
    demand: tuple[float, ...]
    rule: str = "l2"
    starts: tuple[float, ...] = ()

    @property
    def key(self) -> tuple[float, float, float]:
        """Return the minimizing bill, horizon and Flow ordering."""
        return self.bill, self.horizon, self.flow


class OrderEngine(BatchEngine):
    """Research-only wrappers for native order construction and batch scoring."""

    def priority(
        self, ms: MS, alpha: float, window: int = 0, bias: Sequence[float] = ()
    ) -> Order | None:
        """Construct one zero-wait topological order or report an unavailable row."""
        value = self._engine.priority_order(ms, alpha, window, tuple(bias))
        return None if value is None else tuple(value)

    def score(
        self, ms: MS, orders: Sequence[Order], *, workers: int = 1, starts: bool = False
    ) -> list[Witness | None]:
        """Score a batch, preserving its input row order and explicit feasibility."""
        if not orders:
            return []
        matrix = np.asarray(orders)
        if (
            matrix.dtype.kind not in "iu"
            or np.any(matrix < 0)
            or np.any(matrix >= self.problem.operation_count)
        ):
            raise ValueError("Order entries must be valid integer operation indices")
        raw = self._engine.score_orders(ms, matrix.astype(np.int32), workers, starts)
        return [
            None
            if failed
            else Witness(
                orders[i],
                float(raw["flows"][i]),
                float(raw["bills"][i]),
                float(raw["horizons"][i]),
                float(raw["tous"][i]),
                tuple(map(float, raw["demands"][i])),
                starts=tuple(map(float, raw["starts"][i])) if starts else (),
            )
            for i, failed in enumerate(raw["fell_back"])
        ]


@dataclass
class OrderAudit:
    """Counters and maximum error for independent order replay and exact checks."""

    exact: int = 0
    replay: int = 0
    maximum: float = 0.0

    def certify(self, engine: OrderEngine, ms: MS, witness: Witness) -> Witness:
        """Require identical starts and compare native results before returning exact values."""
        (row,) = engine.score(ms, (witness.order,), starts=True)
        if row is None:
            raise AssertionError("A scored winner became unavailable")
        g = Genotype(ms, tuple(o // 2 for o in witness.order))
        sched = decode(engine.problem, g)
        self.replay += 1
        start_bits = np.asarray(sched.starts, dtype=np.float64).view(np.uint64)
        for expected_starts in (row.starts, witness.starts):
            if expected_starts and not np.array_equal(
                start_bits, np.asarray(expected_starts, dtype=np.float64).view(np.uint64)
            ):
                raise AssertionError("OS does not reproduce native starts bit for bit")
        if not row.starts:
            raise AssertionError("OS does not reproduce native starts")
        true = evaluate(engine.problem, g, sched)
        self.exact += 1
        if not true.feasible:
            raise AssertionError(f"Order is independently infeasible: {true.violations}")
        horizon = sched.horizon(engine.problem)
        expected = (true.flow, true.bill, horizon, true.tou, *true.demand)
        actual = (witness.flow, witness.bill, witness.horizon, witness.tou, *witness.demand)
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            self.maximum = max(self.maximum, abs(a - b))
            if abs(a - b) > (TOL.time if i in (0, 2) else TOL.cost):
                raise AssertionError(f"Native/exact objective mismatch: {a!r} vs {b!r}")
        return Witness(
            witness.order,
            true.flow,
            true.bill,
            horizon,
            true.tou,
            true.demand,
            witness.rule,
            sched.starts,
        )


def _paired(jobs: Sequence[int]) -> Order:
    return tuple(op for j in jobs for op in (2 * j, 2 * j + 1))


def rule_witnesses(
    engine: OrderEngine,
    ms: MS,
    audit: OrderAudit,
) -> tuple[dict[str, Witness | None], dict[str, float]]:
    """Measure each rule's online construction and scoring, then certify each legal result."""
    problem = engine.problem
    n = len(problem.jobs)
    start = perf_counter()
    group = engine.build_witnesses(ms)
    seconds = perf_counter() - start
    raw: dict[str, Witness | None] = dict.fromkeys((*L0, *L1))
    timing = dict.fromkeys(raw, 0.0)
    for row in group.payload["frontier"]:
        name = row["origin"]
        if name in L0:
            raw[name] = Witness(
                tuple(row["order"]),
                row["flow"],
                row["bill"],
                row["horizon"],
                row["tou"],
                tuple(row["demand"]),
                name,
                tuple(row["starts"]),
            )
    # prepare is a single shared call. Both exported rows reference that same cost.
    timing["zero_target"] = timing["short_remaining"] = seconds

    def score(name: str, make: Callable[[], Order | None]) -> None:
        start = perf_counter()
        order = make()
        if order is not None:
            (row,) = engine.score(ms, (order,))
            if row is not None:
                raw[name] = replace(row, rule=name)
        timing[name] = perf_counter() - start

    def length(j: int) -> float:
        p = problem.jobs[j]
        return (
            p.prefill.duration
            + p.decode.duration
            + (p.kv_delay if ms[2 * j] != ms[2 * j + 1] else 0)
        )

    score("all_prefill_then_decode", lambda: tuple(range(0, 2 * n, 2)) + tuple(range(1, 2 * n, 2)))
    score("paired_lpt", lambda: _paired(sorted(range(n), key=lambda j: (-length(j), j))))
    score("paired_spt", lambda: _paired(sorted(range(n), key=lambda j: (length(j), j))))
    for a in ALPHAS:
        score(f"urgent_{a:g}", partial(engine.priority, ms, a))
    for w in WINDOWS:
        score(f"window_{w}", partial(engine.priority, ms, 0.10, w))
    return {
        name: None if row is None else audit.certify(engine, ms, row) for name, row in raw.items()
    }, timing


def machine_lb(problem: ProblemInstance, ms: MS) -> float:
    """Compute maximum assigned compute area, VRAM area and operation duration."""
    load = [[0.0, 0.0, 0.0] for _ in problem.instances]
    for o, m in enumerate(ms):
        p = problem.profile(o)
        load[m][0] += p.duration * p.compute
        load[m][1] += p.duration * p.vram / problem.instances[m].vram
        load[m][2] = max(load[m][2], p.duration)
    return max(max(row) for row in load)


def _static_job_order(problem: ProblemInstance, rng: random.Random) -> list[int]:
    return sorted(
        range(len(problem.jobs)),
        key=lambda j: (
            -(
                problem.jobs[j].prefill.duration * problem.jobs[j].prefill.compute
                + problem.jobs[j].decode.duration * problem.jobs[j].decode.compute
            )
            + 1e-6 * rng.random(),
            j,
        ),
    )


def static_balanced(problem: ProblemInstance, rng: random.Random) -> MS:
    """Construct one legal low-load assignment without decoding or evaluating a schedule."""
    return _static_assignment(problem, _static_job_order(problem, rng))


@dataclass(frozen=True)
class StaticColocation:
    """A guarded assignment and the matched seed's static lower bound."""

    ms: MS
    reference_lb: float
    fallback_to_static_v1: bool


def static_coloc_balanced(problem: ProblemInstance, rng: random.Random) -> StaticColocation:
    """Prefer legal co-location within 110% of the same-order static load bound."""
    jobs = _static_job_order(problem, rng)
    reference = _static_assignment(problem, jobs)
    reference_lb = machine_lb(problem, reference)
    limit = COLOC_LOAD_LIMIT * reference_lb
    proposed = _static_assignment(problem, jobs, coloc_limit=limit)
    fallback = machine_lb(problem, proposed) > limit
    return StaticColocation(reference if fallback else proposed, reference_lb, fallback)


def _static_assignment(
    problem: ProblemInstance, jobs: Sequence[int], *, coloc_limit: float | None = None
) -> MS:
    routes = legal_paths(problem)
    load = [[0.0, 0.0, 0.0] for _ in problem.instances]
    ms = [-1] * (2 * len(routes))
    for j in jobs:
        job = problem.jobs[j]
        pre, dec = job.prefill, job.decode
        previous = max(max(row) for row in load)

        def key(pair: tuple[int, int]) -> tuple[float, float, float, int, int]:
            p, d = pair
            row_p = [
                load[p][0] + pre.duration * pre.compute,
                load[p][1] + pre.duration * pre.vram / problem.instances[p].vram,
                max(load[p][2], pre.duration),
            ]
            row_d = row_p if p == d else load[d].copy()
            row_d[0] += dec.duration * dec.compute
            row_d[1] += dec.duration * dec.vram / problem.instances[d].vram
            row_d[2] = max(row_d[2], dec.duration)
            imbalance = abs(row_p[0] - row_p[1]) - abs(load[p][0] - load[p][1])
            if p != d:
                imbalance += abs(row_d[0] - row_d[1]) - abs(load[d][0] - load[d][1])
            return max(previous, *row_p, *row_d), imbalance, job.kv_delay * (p != d), p, d

        legal = routes[j]
        if coloc_limit is not None:
            eligible = [
                route for route in legal if route[0] == route[1] and key(route)[0] <= coloc_limit
            ]
            if eligible:
                legal = tuple(eligible)
        p, d = min(legal, key=key)
        for m, op in ((p, pre), (d, dec)):
            load[m][0] += op.duration * op.compute
            load[m][1] += op.duration * op.vram / problem.instances[m].vram
            load[m][2] = max(load[m][2], op.duration)
        ms[2 * j : 2 * j + 2] = (p, d)
    return tuple(ms)


def bill4_reference(
    problem: ProblemInstance, engine: OrderEngine, rng: random.Random, slot: int
) -> MS:
    """Return one existing four-trial BILL4 seed, separate from static construction."""
    return _bill4_ms(problem, engine, rng, slot)


def feasible(row: Witness | None, cap: float) -> bool:
    """Check the frozen hard Flow bound."""
    return row is not None and row.flow <= cap + TOL.time


def best_at(rows: Sequence[Witness], cap: float) -> Witness | None:
    """Return the lowest bill witness within the shared physical Flow cap."""
    eligible = [row for row in rows if feasible(row, cap)]
    return min(eligible, key=lambda row: row.key) if eligible else None


def _seeds(rows: Sequence[Witness], cap: float) -> list[Witness]:
    unique = {(row.order, row.starts): row for row in reversed(rows)}
    available = list(unique.values())
    starters: list[Witness] = []
    band = 1.25 * cap

    def choose(predicate: Callable[[Witness], bool], key: Callable[[Witness], Any]) -> bool:
        row = min((row for row in available if predicate(row)), key=key, default=None)
        if row is None:
            return False
        starters.append(row)
        available.remove(row)
        return True

    def fast(row: Witness) -> tuple[float, float, float, int]:
        return row.flow, row.bill, row.horizon, RULE_RANK.get(row.rule, -1)

    choose(lambda r: feasible(r, cap), lambda r: (*r.key, RULE_RANK.get(r.rule, -1)))
    if not choose(
        lambda r: feasible(r, band),
        lambda r: (r.bill, max(0.0, r.flow - cap), r.horizon, r.flow, RULE_RANK.get(r.rule, -1)),
    ):
        choose(lambda _: True, fast)
    choose(lambda _: True, fast)
    return starters


def _neighbor(
    order: Order, ms: MS, positions: list[int], rng: random.Random
) -> tuple[Order, str] | None:
    n = len(order)
    mode = rng.randrange(3)
    i = rng.randrange(n)
    op = order[i]
    row = list(order)
    if mode == 0:
        other = positions[op ^ 1]
        lo, hi = (other + 1, n - 1) if op % 2 else (0, other - 1)
        if lo > hi:
            return None
        j = rng.randint(lo, hi)
        row.insert(j, row.pop(i))
        return tuple(row), "insert"
    size = 1
    if mode == 1:
        other_indices = [j for j, val in enumerate(order) if j != i and ms[val] == ms[op]]
        if not other_indices:
            return None
        j = rng.choice(other_indices)
        row[i], row[j] = row[j], row[i]
    else:
        size = min(n - i, rng.randint(2, 6))
        chunk = row[i : i + size]
        del row[i : i + size]
        j = rng.randrange(len(row) + 1)
        row[j:j] = chunk
    moved = set(row[min(i, j) : max(i, j) + max(1, 1 if mode == 1 else size)])
    pos = positions.copy()
    for j, val in enumerate(row):
        pos[val] = j
    if any(pos[o & ~1] >= pos[(o & ~1) + 1] for o in moved):
        return None
    return tuple(row), ("swap_same_machine" if mode == 1 else f"move_block_{size}")


@dataclass(frozen=True)
class SearchResult:
    """Fixed-prefix scores and a ledger of attempts and completed native work."""

    early: Witness | None
    full: Witness | None
    early_n: int
    completed: int
    early_digest: str
    full_digest: str
    lane_a: int
    lane_b: int
    lane_b_skipped_no_bridge_state: int
    attempted_proposals: int
    duplicate_skipped: int
    boundary_checks: int
    early_exhausted: bool
    status: str


@dataclass(frozen=True)
class OrderImprovement:
    """Trace an accepted hard-cap incumbent to its single sampled edit and parent."""

    step: int
    lane: str
    edit: str
    parent: Witness
    previous: Witness | None
    winner: Witness


def explore(
    engine: OrderEngine,
    ms: MS,
    rows: Sequence[Witness],
    cap: float,
    rng: random.Random,
    audit: OrderAudit,
    *,
    early: int = EARLY,
    full: int = FULL,
    on_best: Callable[[Witness], None] | None = None,
    on_improvement: Callable[[OrderImprovement], None] | None = None,
    on_scored: Callable[[int], None] | None = None,
    extra_prefixes: tuple[int, ...] = (),
    on_prefix: Callable[[int, int, Witness | None, str], None] | None = None,
    stop: Callable[[], bool] | None = None,
) -> SearchResult:
    """Evaluate fixed batches with hard output and a separate capped crossing lane.

    Prefix observations carry the requested and actual counts, winner and order digest.
    If the search stops early, outstanding requests share the final observed state.
    """
    if not 0 < early <= full:
        raise ValueError("Expected positive and ordered budgets")
    if any(c <= 0 or c > full for c in extra_prefixes):
        raise ValueError("Prefix must lie within the evaluation budget")
    checkpoints = {early, *extra_prefixes}
    ordered_checkpoints = sorted(checkpoints)
    emitted = set()
    starters = _seeds(rows, cap)
    assert not rows or starters
    hard = best_at(rows, cap)
    band = 1.25 * cap
    best_band = min(
        (row for row in rows if feasible(row, band)),
        key=lambda row: (
            row.bill,
            max(0.0, row.flow - cap),
            row.horizon,
            row.flow,
            RULE_RANK.get(row.rule, -1),
        ),
        default=None,
    )
    bridge = hard or best_band
    depleted_a: set[int] = set()
    depleted_b = False
    visited = {row.order for row in rows}
    n = attempted = duplicates = skipped = a_n = b_n = boundary = 0
    turn = a_turn = b_turn = repairs = 0
    digest = hashlib.sha256()
    snapshot: tuple[int, Witness | None, str] | None = None

    def inward(row: Witness) -> tuple[float, float, float, float]:
        return (max(0.0, row.flow - cap), *row.key)

    while n < full and (stop is None or not stop()):
        a_live = len(depleted_a) < len(starters)
        b_live = not depleted_b and bridge is not None
        if bridge is None and turn % 4 == 3 and a_live:
            skipped += 1
        lane_b = b_live and (turn % 4 == 3 or not a_live)
        turn += 1
        if lane_b:
            assert bridge is not None
            current = bridge
            b_turn += 1
        elif a_live:
            while a_turn % len(starters) in depleted_a:
                a_turn += 1
            starter = a_turn % len(starters)
            a_turn += 1
            current = starters[starter]
        else:
            break
        positions = [0] * len(current.order)
        for i, o in enumerate(current.order):
            positions[o] = i
        batch: list[Order] = []
        edits: list[str] = []
        for _ in range(256):
            if stop is not None and stop():
                break
            attempted += 1
            proposal = _neighbor(current.order, ms, positions, rng)
            if proposal is None:
                continue
            candidate, edit = proposal
            if candidate in visited:
                duplicates += 1
                continue
            visited.add(candidate)
            batch.append(candidate)
            if on_improvement is not None:
                edits.append(edit)
            if len(batch) == min(32, full - n):
                break
        if not batch:
            if lane_b:
                depleted_b = True
            else:
                depleted_a.add(starter)
            continue
        scored = []
        cuts = [0, *(c - n for c in ordered_checkpoints if n < c < n + len(batch)), len(batch)]
        batch_start = n
        for left, right in zip(cuts, cuts[1:]):
            chunk = batch[left:right]
            result = engine.score(ms, chunk)
            if on_scored is not None:
                on_scored(n + len(chunk))
            for order, row in zip(chunk, result, strict=True):
                digest.update(np.asarray(order, dtype="<i4").tobytes())
                n += 1
                if row is not None:
                    if abs(row.flow - cap) <= 10 * TOL.time:
                        row = audit.certify(engine, ms, row)
                        boundary += 1
                    scored.append(row)
                    if feasible(row, band) and (best_band is None or row.key < best_band.key):
                        best_band = row
                    if feasible(row, cap) and (hard is None or row.key < hard.key):
                        previous = hard
                        hard = row
                        if on_best is not None:
                            on_best(row)
                        if on_improvement is not None:
                            on_improvement(
                                OrderImprovement(
                                    n,
                                    "B" if lane_b else "A",
                                    edits[n - batch_start - 1],
                                    current,
                                    previous,
                                    row,
                                )
                            )
                if n == early:
                    snapshot = n, hard, digest.hexdigest()
                if on_prefix is not None and n in checkpoints:
                    on_prefix(n, n, hard, digest.hexdigest())
                    emitted.add(n)
        if lane_b:
            b_n += len(batch)
            eligible = [row for row in scored if feasible(row, band)]
            if b_turn % 2:
                next_bridge: Witness = min(
                    (row for row in eligible if row.bill < current.bill),
                    key=lambda r: (r.bill, inward(r)[0], r.horizon, r.flow),
                    default=current,
                )
                bridge = next_bridge
            else:
                bridge = min([current, *eligible], key=inward)
                found_lower_bill = any(row.bill < current.bill for row in eligible)
                repairs = 0 if feasible(bridge, cap) or found_lower_bill else repairs + 1
                if repairs >= 2:
                    bridge = hard or best_band
                    repairs = 0
        else:
            a_n += len(batch)
            starters[starter] = min([current, *scored], key=inward)
            if bridge is None:
                bridge = hard or best_band
    if on_prefix is not None:
        for checkpoint in ordered_checkpoints:
            if checkpoint not in emitted:
                on_prefix(checkpoint, n, hard, digest.hexdigest())
    n1, first, sha1 = snapshot if snapshot is not None else (n, hard, digest.hexdigest())
    base = best_at([r for r in rows if r.rule in L0], cap)
    if not starters:
        status = "no_valid_seed"
    elif hard is None:
        status = "no_feasible_witness"
    elif base is None or hard.bill < base.bill - TOL.cost:
        status = "improved"
    else:
        status = "feasible_no_saving"
    return SearchResult(
        first,
        hard,
        n1,
        n,
        sha1,
        digest.hexdigest(),
        a_n,
        b_n,
        skipped,
        attempted,
        duplicates,
        boundary,
        n < full and (stop is None or not stop()),
        status,
    )


def a7_probe(
    problem: ProblemInstance,
    source: Candidate,
    cap: float,
    rng: random.Random,
    *,
    chain: bool,
    seconds: float = 3.0,
) -> dict[str, Any]:
    """Evaluate a private or one-step A7 probe with exact point and time accounting."""
    began = perf_counter()
    if not source.evaluation.feasible or source.evaluation.flow > cap + TOL.time:
        return {
            "status": "start_infeasible_at_cap",
            "events": [],
            "exact": 0,
            "accepted": 0,
            "seconds": perf_counter() - began,
        }
    incumbent = source
    archive = Archive()
    archive.consider(source)
    events = [(0.0, incumbent.evaluation.bill)]
    steps = calls = count = feasible_count = 0
    refreshed = 0.0
    proposal_worst = evaluation_worst = 0.0
    a7 = ActivePack()
    cfg = Config()

    def room_for(observed: float) -> bool:
        # A synchronous call cannot be preempted. Reserve its worst observed
        # cost plus 25% and 5 ms before dispatching more work.
        return perf_counter() - began + 1.25 * observed + 0.005 < seconds

    while perf_counter() - began < seconds and count < 240 and steps < 40 and (chain or calls == 0):
        mark = perf_counter()
        if not incumbent.schedule.resource_wait:
            incumbent = replace(
                incumbent,
                schedule=refresh_diagnostics(problem, incumbent.genotype, incumbent.schedule),
            )
        refreshed += perf_counter() - mark
        if not room_for(proposal_worst):
            break
        mark = perf_counter()
        batch = a7.propose(problem, incumbent, min(3, 240 - count), cfg, rng)
        proposal_worst = max(proposal_worst, perf_counter() - mark)
        calls += 1
        winner = incumbent
        for proposal in batch.proposals:
            if not room_for(evaluation_worst):
                break
            evaluation_start = perf_counter()
            schedule = proposal.schedule
            if schedule is None or proposal.genotype != incumbent.genotype:
                raise AssertionError("A7 changed the fixed genotype")
            if any(
                a != b and i not in proposal.selected
                for i, (a, b) in enumerate(
                    zip(schedule.starts, incumbent.schedule.starts, strict=True)
                )
            ):
                raise AssertionError("A7 changed an unselected operation")
            exact = evaluate(problem, incumbent.genotype, schedule)
            count += 1
            if not exact.feasible or exact.flow > cap + TOL.time:
                evaluation_worst = max(evaluation_worst, perf_counter() - evaluation_start)
                continue
            feasible_count += 1
            point = Candidate(incumbent.genotype, schedule, exact, "a7_probe")
            tentative = copy(archive)
            inserted = tentative.consider(point)
            improves = exact.bill < winner.evaluation.bill - TOL.cost
            if improves and chain:
                mark = perf_counter()
                diagnostics = refresh_diagnostics(problem, incumbent.genotype, schedule)
                refreshed += perf_counter() - mark
                if diagnostics.starts != schedule.starts:
                    raise AssertionError("Refreshing diagnostic fields changed the timing")
                point = replace(point, schedule=diagnostics)
            finished = perf_counter()
            evaluation_worst = max(evaluation_worst, finished - evaluation_start)
            elapsed = finished - began
            if elapsed >= seconds:
                break
            if inserted:
                archive = tentative
            if improves:
                winner = point
                events.append((elapsed, exact.bill))
        if winner is incumbent:
            break
        incumbent = winner
        steps += 1
    elapsed = perf_counter() - began
    return dict(
        status="complete" if elapsed <= seconds else "wall_deadline_exceeded",
        events=events,
        exact=count,
        accepted=steps,
        calls=calls,
        feasible_candidates=feasible_count,
        archive_insertions=archive.insertions - 1,
        admitted_improvements=len(events) - 1,
        diagnostics_seconds=refreshed,
        proposal_max_seconds=proposal_worst,
        evaluation_max_seconds=evaluation_worst,
        seconds=elapsed,
        winner=dict(
            flow=incumbent.evaluation.flow,
            bill=incumbent.evaluation.bill,
            starts=incumbent.schedule.starts,
            os=incumbent.genotype.os,
        ),
    )


def _efficient_pool(
    moves: Sequence[tuple[int, float, float, float]], flow: float, cap: float
) -> list[tuple[int, float, float, float]]:
    allowed = {
        (op, t): (op, t, gain, delta)
        for op, t, gain, delta in moves
        if gain > TOL.time and flow + delta <= cap + TOL.time
    }
    ranked = sorted(
        allowed.values(),
        key=lambda x: (-int(x[3] <= TOL.time), -x[2] / max(1.0, x[3]), x[3], -x[2], x[0], x[1]),
    )
    distinct_ops: dict[int, tuple[int, float, float, float]] = {}
    for row in ranked:
        distinct_ops.setdefault(row[0], row)
    top = list(distinct_ops.values())[:3]
    top.extend([row for row in ranked if row not in top][: 3 - len(top)])
    remaining = sorted(
        (row for row in allowed.values() if row not in top), key=lambda x: (x[3], -x[2], x[0], x[1])
    )
    return top + remaining[:3]


def a7_probe_efficient(
    problem: ProblemInstance, source: Candidate, cap: float, *, seconds: float = 3.0
) -> dict[str, Any]:
    """Run the private A7 chain with exact cap checks and Flow-aware acceptance."""
    began = perf_counter()
    if not source.evaluation.feasible or source.evaluation.flow > cap + TOL.time:
        return dict(
            status="start_infeasible_at_cap",
            events=[],
            exact=0,
            accepted=0,
            seconds=perf_counter() - began,
        )
    incumbent = source
    archive = Archive()
    archive.consider(source)
    events = [(0.0, source.evaluation.bill)]
    chain: list[dict[str, Any]] = []
    count = calls = shortlisted = feasible_count = 0
    proposal_worst = exact_worst = refresh_worst = refreshed = 0.0

    def room_for(observed: float) -> bool:
        return perf_counter() - began + 1.25 * observed + 0.005 < seconds

    def refresh(point: Candidate) -> Candidate:
        nonlocal refresh_worst, refreshed
        mark = perf_counter()
        updated = refresh_diagnostics(problem, point.genotype, point.schedule)
        elapsed = perf_counter() - mark
        refreshed += elapsed
        refresh_worst = max(refresh_worst, elapsed)
        if updated.starts != point.schedule.starts:
            raise AssertionError("Refreshing A7 diagnostics changed the timing")
        return replace(point, schedule=updated)

    if not incumbent.schedule.resource_wait and room_for(refresh_worst):
        incumbent = refresh(incumbent)
    while len(chain) < 40 and count < 240 and room_for(proposal_worst):
        mark = perf_counter()
        resources = ResourceView(problem, incumbent.genotype, incumbent.schedule)
        moves = packing_moves(problem, incumbent.genotype, incumbent.schedule, resources=resources)
        pool = _efficient_pool(moves, incumbent.evaluation.flow, cap)
        proposal_worst = max(proposal_worst, perf_counter() - mark)
        calls += 1
        shortlisted += len(pool)
        eligible: list[tuple[tuple[float, ...], int, Candidate]] = []
        for op, t, _, _ in pool[: 240 - count]:
            if not room_for(exact_worst):
                break
            mark = perf_counter()
            schedule = move(
                problem, incumbent.genotype, incumbent.schedule, op, t, resources=resources
            )
            if schedule is None:
                raise AssertionError("A legal packing move became unavailable")
            if any(
                a != b and i != op
                for i, (a, b) in enumerate(
                    zip(incumbent.schedule.starts, schedule.starts, strict=True)
                )
            ):
                raise AssertionError("A7 changed an unselected operation")
            exact = evaluate(problem, incumbent.genotype, schedule)
            count += 1
            if exact.feasible and exact.flow <= cap + TOL.time:
                feasible_count += 1
                point = Candidate(incumbent.genotype, schedule, exact, "a7_efficient")
                if perf_counter() - began < seconds:
                    archive.consider(point)
                stamp = perf_counter() - began
                if stamp < seconds:
                    if exact.bill < events[-1][1] - TOL.cost:
                        events.append((stamp, exact.bill))
                    saving = incumbent.evaluation.bill - exact.bill
                    delta = exact.flow - incumbent.evaluation.flow
                    if saving > TOL.cost:
                        key = (
                            (0.0, exact.bill, exact.flow, op, t)
                            if delta <= TOL.time
                            else (1.0, -saving / max(1.0, delta), exact.bill, exact.flow, op, t)
                        )
                        eligible.append((key, op, point))
            exact_worst = max(exact_worst, perf_counter() - mark)
        if not eligible or not room_for(refresh_worst):
            break
        _, op, point = min(eligible, key=lambda row: row[0])
        updated = refresh(point)
        stamp = perf_counter() - began
        if stamp >= seconds:
            break
        chain.append(
            dict(
                op=op,
                start=updated.schedule.starts[op],
                previous_start=incumbent.schedule.starts[op],
                flow=updated.evaluation.flow,
                bill=updated.evaluation.bill,
                delta_flow=updated.evaluation.flow - incumbent.evaluation.flow,
                seconds=stamp,
            )
        )
        incumbent = updated
    elapsed = perf_counter() - began
    return dict(
        status="complete" if elapsed <= seconds else "wall_deadline_exceeded",
        events=events,
        exact=count,
        accepted=len(chain),
        calls=calls,
        shortlisted=shortlisted,
        feasible_candidates=feasible_count,
        chain=chain,
        archive_insertions=archive.insertions - 1,
        seconds=elapsed,
        diagnostics_seconds=refreshed,
        proposal_max_seconds=proposal_worst,
        evaluation_max_seconds=exact_worst,
        winner=dict(
            flow=incumbent.evaluation.flow,
            bill=incumbent.evaluation.bill,
            starts=incumbent.schedule.starts,
            os=incumbent.genotype.os,
        ),
    )


def cutoff_bills(events: Sequence[tuple[float, float]]) -> dict[str, float | None]:
    """Read the best independently certified bill available at each common time."""
    return {
        f"{t:.2f}": min((bill for second, bill in events if second <= t), default=None)
        for t in F04_TIMES
    }
