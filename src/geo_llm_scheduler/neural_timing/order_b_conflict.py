"""Assignment-only conflict repair for the isolated Order B experiment."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from heapq import nlargest
from importlib import import_module

import numpy as np
import numpy.typing as npt

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.neural_timing.pools import MS, legal_paths
from geo_llm_scheduler.utils.numeric import TOL

Array = npt.NDArray
_ADD_AXES = 5
_A_MOVE_LIMIT = 12
_ORIGINAL_AXES = (0, 1, 2, 3, 5)


def _capacity(capacity: float, absolute: float) -> float:
    return max(capacity + absolute, capacity / (1.0 - TOL.relative))


@dataclass(frozen=True)
class ConflictAxes:
    """Seven machine axes and the three regional pool maxima, in seconds."""

    machine: Array
    pools: Array

    @property
    def peak(self) -> float:
        """Return the global maximum machine axis."""
        return float(self.machine.max(initial=0.0))

    @property
    def original_peak(self) -> float:
        """Return the five-axis maximum on the same effective-capacity basis."""
        return float(self.machine[:, _ORIGINAL_AXES].max(initial=0.0))

    @property
    def region(self) -> Array:
        """Return the maximum of the all-machine, Prefill and Decode pools per region."""
        return self.pools.max(axis=1)


@dataclass(frozen=True)
class RepairResult:
    """Returned skeleton and completed or rolled-back move counts."""

    ms: MS
    a_moves: int
    b_moves: int
    b_rolled_back: int
    a_limit_reached: bool


class ConflictRepair:
    """Cache only data shared by every repair of one immutable problem."""

    def __init__(self, problem: ProblemInstance, *, compiled: bool = False) -> None:
        self.problem = problem
        self.jobs = len(problem.jobs)
        self.machines = len(problem.instances)
        self.regions = np.array([m.region for m in problem.instances], dtype=np.intp)
        self.job_indices = np.arange(self.jobs)
        self.duration = np.array(
            [problem.profile(o).duration for o in range(problem.operation_count)]
        ).reshape(self.jobs, 2)
        self.chain = self.duration.sum(axis=1)
        self.kv = np.array([job.kv_delay for job in problem.jobs])
        self.pools = np.zeros((len(problem.regions), 3), dtype=np.intp)
        for server in problem.instances:
            self.pools[server.region, 0] += 1
            for phase in server.phases:
                self.pools[server.region, 1 + phase] += 1
        self.divisors = self.pools.clip(min=1)[..., None]
        routes = legal_paths(problem)
        self.routes = tuple(frozenset(route) for route in routes)
        a = [(j, p) for j, route in enumerate(routes) for p, d in route if p == d]
        b = [
            (j, source, target, phase)
            for j, route in enumerate(routes)
            for p, d in route
            if p != d
            for source, target, phase in ((p, d, 1), (d, p, 0))
            if (source, source) in self.routes[j]
        ]
        self.a_jobs, self.a_targets = np.array(a, dtype=np.intp).reshape(-1, 2).T
        self.b_jobs, self.b_sources, self.b_targets, self.b_phases = (
            np.array(b, dtype=np.intp).reshape(-1, 4).T
        )
        self.problem = problem
        self._prepare_work(problem)
        self.scan: Callable[..., tuple[Array, int, int, int]] | None = None
        if compiled:
            self._prepare_scan()

    def _prepare_work(self, problem: ProblemInstance) -> None:
        compute = _capacity(1.0, TOL.compute)
        vram = [_capacity(m.vram, TOL.vram) for m in problem.instances]
        self.weights = np.zeros((self.jobs, self.machines, 2, _ADD_AXES))
        for j in range(self.jobs):
            for phase in range(2):
                p = problem.profile(2 * j + phase)
                c = p.compute / compute
                for machine, capacity in enumerate(vram):
                    v = p.vram / capacity
                    d = p.duration
                    self.weights[j, machine, phase] = (
                        d * c,
                        d * v,
                        d if p.compute > 0.5 * compute else 0.0,
                        d if p.vram > 0.5 * capacity else 0.0,
                        d if c + v > 1.0 + 1e-12 else 0.0,
                    )

        # Each binary64 term is a dyadic number. Integer addition keeps removal
        # and reinsertion exact, with a single rounding when reading an axis.
        ratios = [
            [float(x).as_integer_ratio() for x in axis]
            for axis in self.weights.reshape(-1, _ADD_AXES).T
        ]
        bits = [max((d.bit_length() - 1 for _, d in axis), default=0) for axis in ratios]
        ticks = [
            [n << (shift - (d.bit_length() - 1)) for n, d in axis]
            for axis, shift in zip(ratios, bits, strict=True)
        ]
        extent = self.jobs * 2 * max((max(axis, default=0) for axis in ticks), default=0)
        dtype = np.int64 if extent <= np.iinfo(np.int64).max else object
        self.ticks = np.array(ticks, dtype=dtype).T.reshape(self.weights.shape)
        self.bits = np.array(bits, dtype=np.intp)

    def _prepare_scan(self) -> None:
        radix = 1 << 30
        words = [(int(x) >> 30, int(x) & (radix - 1)) for x in self.ticks.flat]
        if self.jobs * 2 * max((max(w) for w in words), default=0) > (1 << 53):
            raise ValueError("The compiled accumulator needs two losslessly convertible limbs")
        self.words = np.array(words, dtype=np.int64).reshape(*self.ticks.shape, 2)
        profiles = {
            tuple(self.problem.profile(2 * j + t) for t in range(2)): j for j in range(self.jobs)
        }
        self.groups = np.array(
            [
                profiles[tuple(self.problem.profile(2 * j + t) for t in range(2))]
                for j in range(self.jobs)
            ],
            dtype=np.int64,
        )
        self.a_proposals = np.column_stack(
            (self.a_jobs, self.a_jobs, self.a_targets, np.full(len(self.a_jobs), 2))
        )
        self.b_proposals = np.column_stack(
            (self.b_jobs, self.b_sources, self.b_targets, self.b_phases)
        )
        types: dict[tuple[int, float], int] = {}
        self.pool_class = np.array(
            [types.setdefault((m.region, m.vram), len(types)) for m in self.problem.instances],
            dtype=np.int64,
        )
        self.scales = np.exp2(-self.bits.astype(np.float64))
        self.scan = import_module(
            "geo_llm_scheduler.neural_timing.order_b_conflict_kernel"
        ).scan_repair

    def seconds(self, ticks: Array) -> Array:
        """Convert the exact additive ledger to binary64 seconds."""
        if ticks.dtype == object and int(self.bits.max()) > 1023:
            return np.stack(
                [
                    np.array([x / (1 << int(b)) for x in ticks[..., i].flat]).reshape(
                        ticks.shape[:-1]
                    )
                    for i, b in enumerate(self.bits)
                ],
                axis=-1,
            )
        return np.ldexp(ticks.astype(np.float64), -self.bits)

    def _check(self, ms: MS) -> None:
        if len(ms) != 2 * self.jobs or any(
            ms[2 * j : 2 * j + 2] not in options for j, options in enumerate(self.routes)
        ):
            raise ValueError("Illegal machine skeleton")

    def _pool_axes(self, region_stages: Array, divisors: Array) -> Array:
        pool_work = np.concatenate(
            (region_stages.sum(axis=-2, keepdims=True), region_stages), axis=-2
        )
        return self.seconds(pool_work) / divisors

    def recompute(self, ms: MS) -> ConflictAxes:
        """Compute the metrics independently with full, correctly rounded sums."""
        self._check(ms)
        machine_terms: list[list[list[float]]] = [
            [[] for _ in range(7)] for _ in range(self.machines)
        ]
        pools: list[list[list[list[float]]]] = [
            [[[] for _ in range(5)] for _ in range(3)] for _ in self.pools
        ]
        for o, m in enumerate(ms):
            j, phase = divmod(o, 2)
            r = self.regions[m]
            for axis, work in enumerate(self.weights[j, m, phase]):
                machine_terms[m][axis].append(work)
                pools[r][0][axis].append(work)
                pools[r][phase + 1][axis].append(work)
            machine_terms[m][5].append(self.duration[j, phase])
            if phase and ms[o - 1] == m:
                machine_terms[m][6].append(self.chain[j])
        machine = np.array(
            [
                [*(math.fsum(a) for a in axes[:5]), *(max(a, default=0) for a in axes[5:])]
                for axes in machine_terms
            ]
        ).reshape(self.machines, 7)
        regional = np.array(
            [[[math.fsum(a) for a in pool] for pool in region] for region in pools]
        ).reshape(len(self.pools), 3, 5)
        return ConflictAxes(machine, (regional / self.divisors).max(axis=2))

    def repair(
        self, ms: MS, *, allow_a: bool, allow_b: bool, max_extra_splits_frac: float = 0.15
    ) -> RepairResult:
        """Repair a legal skeleton using the cached routes and workload terms."""
        self._check(ms)
        if not 0.0 <= max_extra_splits_frac <= 1.0:
            raise ValueError("Expected a finite split fraction in [0, 1]")
        a_limit = min(_A_MOVE_LIMIT, self.jobs)
        if self.scan is not None:
            final, a, b, rolled = self.scan(
                np.array(ms, dtype=np.int64).reshape(self.jobs, 2),
                self.words,
                self.scales,
                self.duration,
                self.chain,
                self.kv,
                self.regions,
                self.pools,
                self.a_proposals,
                self.b_proposals,
                self.groups,
                self.pool_class,
                allow_a,
                allow_b,
                a_limit,
                max(1, round(max_extra_splits_frac * self.jobs)),
                TOL.time,
            )
            return RepairResult(
                tuple(final.ravel().tolist()),
                a,
                b,
                rolled,
                allow_a and a == a_limit and bool(a_limit),
            )
        state = _State(self, ms)
        peaks = np.zeros((self.machines, self.machines))
        a_moves = 0
        if allow_a:
            for _ in range(a_limit):
                move = self._best_move(state, peaks, phase_a=True)
                if move is None:
                    break
                state.apply(*move)
                a_moves += 1
        committed = state.skeleton()
        committed_peak = state.axes().peak
        b_moves = retained = 0
        if allow_b:
            cap = max(1, round(max_extra_splits_frac * self.jobs))
            for b_moves in range(cap):
                move = self._best_move(state, peaks, phase_a=False)
                if move is None:
                    break
                state.apply(*move)
                peak = state.axes().peak
                if peak < committed_peak - TOL.time:
                    committed = state.skeleton()
                    committed_peak = peak
                    retained = b_moves + 1
            else:
                b_moves = cap
        return RepairResult(
            committed,
            a_moves,
            retained,
            b_moves - retained,
            allow_a and a_moves == a_limit and bool(a_limit),
        )

    def _best_move(
        self, state: _State, peak_scratch: Array, *, phase_a: bool
    ) -> tuple[int, int, int] | None:
        stages = state.assignments
        axes = state.axes()
        peak = axes.peak
        colocated = stages[:, 0] == stages[:, 1]
        phase: Array
        if phase_a:
            j, dst = self.a_jobs, self.a_targets
            keep = colocated[j] & (stages[j, 0] != dst)
            j, dst = j[keep], dst[keep]
            src = stages[j, 0]
            phase = np.full(len(j), 2, dtype=np.intp)
        else:
            j, src, dst, phase = self.b_jobs, self.b_sources, self.b_targets, self.b_phases
            bottleneck = axes.machine.max(axis=1) >= peak - TOL.time
            keep = colocated[j] & (stages[j, 0] == src) & bottleneck[src]
            j, src, dst, phase = j[keep], src[keep], dst[keep], phase[keep]
        if not len(j):
            return None

        stage_mask = (phase[:, None] == 2) | (phase[:, None] == np.arange(2))
        removed = self.ticks[j, src] * stage_mask[..., None]
        added = self.ticks[j, dst] * stage_mask[..., None]
        from_machine = state.stages[src] - removed
        to_machine = state.stages[dst] + added
        from_axes = np.column_stack(
            (self.seconds(from_machine.sum(axis=1)), state.without(j, src, stage_mask))
        )
        to_axes = np.column_stack(
            (self.seconds(to_machine.sum(axis=1)), state.with_job(j, dst, stage_mask))
        )

        machine_peaks = axes.machine.max(axis=1)
        for m in range(self.machines):
            elsewhere = np.arange(self.machines) != m
            scratch = np.where(elsewhere, machine_peaks, 0)
            best = int(scratch.argmax())
            peak_scratch[m] = scratch[best]
            scratch[best] = 0
            peak_scratch[m, best] = scratch.max(initial=0)
        row_peak = np.maximum.reduce(
            (from_axes.max(axis=1), to_axes.max(axis=1), peak_scratch[src, dst])
        )
        candidates: Array
        if phase_a:
            candidates = np.flatnonzero(row_peak <= peak + TOL.time)
        else:
            ties = (axes.machine >= peak - TOL.time).sum(axis=1)
            new_ties = (from_axes >= peak - TOL.time).sum(axis=1) + (
                to_axes >= peak - TOL.time
            ).sum(axis=1)
            candidates = np.flatnonzero(
                (row_peak < peak - TOL.time)
                | ((row_peak <= peak + TOL.time) & (new_ties < ties[src] + ties[dst]))
            )
        if not len(candidates):
            return None

        if phase_a:
            rs, rd = self.regions[src[candidates]], self.regions[dst[candidates]]
            same = rs == rd
            source_delta = -removed[candidates] + added[candidates] * same[:, None, None]
            source_work = state.regions[rs] + source_delta
            target_work = state.regions[rd] + added[candidates]
            rows = np.broadcast_to(axes.region, (len(rs), len(axes.region))).copy()
            ii = np.arange(len(rs))
            rows[ii, rs] = self._pool_axes(source_work, self.divisors[rs]).max(axis=(1, 2))
            rows[ii[~same], rd[~same]] = self._pool_axes(
                target_work[~same], self.divisors[rd[~same]]
            ).max(axis=(1, 2))
            regional_keys = _keys(rows)
            best = regional_keys[np.lexsort(regional_keys.T[::-1])[0]]
            region_key: tuple[float, ...] = tuple(np.asarray(best).tolist())
            previous_region = tuple(_keys(axes.region[None, :])[0])
            if region_key > previous_region:
                return None
            candidates = candidates[(regional_keys == best).all(axis=1)]
        else:
            region_key = previous_region = ()

        rr = np.arange(len(candidates))
        rows = np.broadcast_to(axes.machine, (len(candidates), *axes.machine.shape)).copy()
        rows[rr, src[candidates]] = from_axes[candidates]
        rows[rr, dst[candidates]] = to_axes[candidates]
        keys = _keys(rows.reshape(len(rr), -1))
        jobs, targets, phases = j[candidates], dst[candidates], phase[candidates]
        p = np.where(phases == 1, src[candidates], targets)
        d = np.where(phases == 0, src[candidates], targets)
        costs = np.zeros(len(rr)) if phase_a else self.kv[jobs]
        pick = int(np.lexsort((d, p, jobs, costs, *keys.T[::-1]))[0])
        previous = tuple(_keys(axes.machine.reshape(1, -1))[0])
        if (region_key, tuple(keys[pick])) >= (previous_region, previous):
            # A sub-quantum change in another axis cannot license a flat move.
            if phase_a or row_peak[candidates[pick]] >= peak - TOL.time:
                return None
        return int(jobs[pick]), int(targets[pick]), int(phases[pick])


def _keys(values: Array) -> Array:
    # Fixed time ticks make near-tie comparison deterministic and transitive.
    return np.sort(np.rint(values * (1.0 / TOL.time)), axis=1)[:, ::-1]


class _State:
    def __init__(self, config: ConflictRepair, ms: MS) -> None:
        self.config = config
        self.assignments = np.array(ms, dtype=np.intp).reshape(config.jobs, 2)
        self.stages = np.zeros((config.machines, 2, 5), dtype=config.ticks.dtype)
        self.regions = np.zeros((len(config.pools), 2, 5), dtype=config.ticks.dtype)
        self.members: list[tuple[set[int], set[int]]] = [(set(), set()) for _ in self.stages]
        self.top = np.zeros((config.machines, 3, 2))
        self.leader = np.full((config.machines, 3), -1, dtype=np.intp)
        for t in range(2):
            m = self.assignments[:, t]
            np.add.at(self.stages[:, t], m, config.ticks[config.job_indices, m, t])
            for j, host in enumerate(m):
                self.members[host][t].add(j)
        np.add.at(self.regions, config.regions, self.stages)
        for machine in range(config.machines):
            self._refresh(machine)

    def skeleton(self) -> MS:
        return tuple(self.assignments.ravel().tolist())

    def axes(self) -> ConflictAxes:
        machine = np.column_stack(
            (
                self.config.seconds(self.stages.sum(axis=1)),
                self.top[:, :2, 0].max(axis=1),
                self.top[:, 2, 0],
            )
        )
        pools = self.config._pool_axes(self.regions, self.config.divisors).max(axis=2)
        return ConflictAxes(machine, pools)

    def _refresh(self, m: int) -> None:
        prefill, decode = self.members[m]
        times = self.config.duration
        for axis, (members, values) in enumerate(
            ((prefill, times[:, 0]), (decode, times[:, 1]), (prefill & decode, self.config.chain))
        ):
            top = nlargest(2, ((values[j], j) for j in members))
            first, second = (top + [(0.0, -1), (0.0, -1)])[:2]
            self.top[m, axis] = first[0], second[0]
            self.leader[m, axis] = first[1]

    def without(self, j: Array, m: Array, moved: Array) -> Array:
        exclude = np.column_stack((moved, np.ones(len(j), dtype=bool)))
        use_second = exclude & (self.leader[m] == j[:, None])
        remaining = np.where(use_second, self.top[m, :, 1], self.top[m, :, 0])
        return np.column_stack((remaining[:, :2].max(axis=1), remaining[:, 2]))

    def with_job(self, j: Array, m: Array, moved: Array) -> Array:
        duration = (self.config.duration[j] * moved).max(axis=1)
        chain = self.config.chain[j] * moved.all(axis=1)
        return np.column_stack(
            (
                np.maximum(self.top[m, :2, 0].max(axis=1), duration),
                np.maximum(self.top[m, 2, 0], chain),
            )
        )

    def apply(self, job: int, target: int, phase: int) -> None:
        source = int(self.assignments[job, 0])
        for t in (0, 1) if phase == 2 else (phase,):
            self.members[source][t].remove(job)
            self.members[target][t].add(job)
            self.assignments[job, t] = target
            w1, w2 = self.config.ticks[job, source, t], self.config.ticks[job, target, t]
            self.stages[source, t] -= w1
            self.stages[target, t] += w2
            self.regions[self.config.regions[source], t] -= w1
            self.regions[self.config.regions[target], t] += w2
        self._refresh(source)
        self._refresh(target)


def repair_conflict_parity(
    problem: ProblemInstance,
    ms: MS,
    *,
    allow_a: bool,
    allow_b: bool,
    max_extra_splits_frac: float = 0.15,
) -> MS:
    """Repair one skeleton. Reuse ConflictRepair when processing multiple skeletons."""
    return (
        ConflictRepair(problem)
        .repair(ms, allow_a=allow_a, allow_b=allow_b, max_extra_splits_frac=max_extra_splits_frac)
        .ms
    )
