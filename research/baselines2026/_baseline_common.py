"""Guarded evaluators shared by the paper adaptations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.engine.evaluation import CommitDeadlineReached, EvaluationGateway
from geo_llm_scheduler.experiments.trans_common import Array, Individual, SearchContext
from geo_llm_scheduler.moead.variation import paths
from geo_llm_scheduler.scheduling.timing import legal_bounds, move
from geo_llm_scheduler.utils.rng import RNGManager


@dataclass(frozen=True)
class Genome:
    """Inherit legal P/D pairs, a twice-repeated job priority and Prefill slack fractions."""

    genotype: Genotype
    waits: tuple[float, ...]


class ExactRun:
    """Own a run's RNG and deadline and expose candidates without reading the passive archive."""

    def __init__(
        self,
        problem: ProblemInstance,
        seed: int,
        seconds: float,
        max_steps: int | None,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.started = clock()
        if not isfinite(seconds) or seconds <= 0 or (max_steps is not None and max_steps < 1):
            raise ValueError("Positive wall budget and step limit required")
        self.problem = problem
        self.clock = clock
        self.seconds = seconds
        self.deadline = self.started + seconds
        self.max_steps = max_steps
        streams = RNGManager(seed)
        self.random = streams.stream("native")
        self.rng = np.random.default_rng(streams.stream("arrays").getrandbits(64))
        self.gateway = EvaluationGateway(problem, Archive(), decode_cache_size=256)
        self.gateway.commit_guard = self._guard
        self.gateway.candidate_sink = self._commit
        self.last_guard = self.started
        self.commits: dict[str, float] = {}
        self.stats: Counter[str] = Counter()
        self.steps = 0
        self.init_seconds = 0.0
        self.initial: list[Candidate] = []
        self.heartbeat: Callable[[int], None] | None = None
        self.next_beat = self.started
        self.wait_rejections = 0
        self.legal = tuple(tuple(paths(problem, j)) for j in range(len(problem.jobs)))
        if not self.legal or not all(self.legal):
            raise ValueError("Each job must have a legal P/D path")

    def _guard(self) -> bool:
        self.last_guard = self.clock()
        return self.last_guard < self.deadline

    def _commit(self, _candidate: Candidate) -> None:
        self.commits["raw"] = self.last_guard - self.started
        if self.heartbeat is not None and self.last_guard >= self.next_beat:
            self.heartbeat(self.gateway.counts["exact"])
            self.next_beat = self.last_guard + 15

    def ensure_time(self) -> None:
        """Cancel work before another operation or bounded subproblem begins."""
        if self.clock() >= self.deadline:
            raise CommitDeadlineReached

    def running(self) -> bool:
        """Apply the wall clock and optional deterministic unit-test limit."""
        return self.clock() < self.deadline and (
            self.max_steps is None or self.steps < self.max_steps
        )

    def random_genome(self) -> Genome:
        """Generate a fresh native genome with an unshifted starting schedule."""
        os = list(range(len(self.legal))) * 2
        self.random.shuffle(os)
        ms = tuple(machine for legal in self.legal for machine in self.random.choice(legal))
        return Genome(Genotype(ms, tuple(os)), (0.0,) * len(self.legal))

    def evaluate(self, genome: Genome, origin: str) -> Candidate:
        """Decode and use objective-blind Prefill slack repair before exact evaluation."""
        self.ensure_time()
        g = genome.genotype
        current = self.gateway.evaluate(g, origin=origin)
        schedule = current.schedule
        self.wait_rejections = 0
        for j, fraction in enumerate(genome.waits):
            if fraction <= 0.0:
                continue
            self.ensure_time()
            op = 2 * j
            start = schedule.starts[op]
            _, latest = legal_bounds(self.problem, g, schedule, op)
            shifted = move(
                self.problem, g, schedule, op, start + fraction * max(0.0, latest - start)
            )
            if shifted is not None:
                schedule = shifted
            elif latest - start > 1e-9:
                self.wait_rejections += 1
        if schedule.starts != current.schedule.starts:
            return self.evaluate_timing(g, schedule, origin + ":wait")
        if not current.evaluation.feasible:
            raise AssertionError("Invalid native schedule")
        return current

    def evaluate_timing(self, g: Genotype, schedule: Schedule, origin: str) -> Candidate:
        """Verify a repaired or explicitly reconstructed timing witness."""
        current = self.gateway.evaluate(g, schedule, origin)
        if not current.evaluation.feasible:
            raise AssertionError(f"Invalid native timing witness: {current.evaluation.violations}")
        return current

    def output(
        self, stop: str, diagnostics: dict[str, Any]
    ) -> tuple[dict[str, Any], list[Candidate]]:
        """Materialize the observer archive only after search has ended."""
        elapsed = self.clock() - self.started
        ledger = dict(
            elapsed_s=elapsed,
            raw_cutoff_s=self.seconds,
            raw_stop=stop,
            raw_exact=self.gateway.counts["exact"],
            raw_processed=self.steps,
            raw_late_uncommitted=self.gateway.counts["late_uncommitted"],
            last_commit=self.commits,
            commits_after_deadline=int(self.commits.get("raw", 0.0) >= self.seconds),
            seconds=dict(
                init=self.init_seconds,
                evo=max(0.0, elapsed - self.init_seconds),
                ls=0.0,
                pulse=0.0,
                p1=0.0,
                terminal_lp=0.0,
                other=0.0,
            ),
            counts=dict(self.gateway.counts),
            evaluation_seconds=dict(self.gateway.seconds),
            diagnostics={**self.stats, **diagnostics},
        )
        return ledger, list(self.gateway.archive.members)


class GuardedKeys(SearchContext):
    """Use the existing 4N key semantics with guarded exact evaluations and waiting repair."""

    def __init__(self, run: ExactRun, seed: int) -> None:
        super().__init__(run.problem, seed, run.seconds)
        self.gateway = run.gateway
        self.rng = run.rng
        self.run = run

    def _initial_keys(self, size: int) -> list[Individual]:
        # Invert the decoder exactly. Each job owns two adjacent priority keys.
        n = len(self.legal)
        result = []
        for c in self.run.initial[:size]:
            x = np.zeros(4 * n)
            g = c.genotype
            for j, legal in enumerate(self.legal):
                x[j] = (legal.index((g.ms[2 * j], g.ms[2 * j + 1])) + 0.5) / len(legal)
            seen = [0] * n
            for rank, j in enumerate(g.os):
                x[n + 2 * j + seen[j]] = (rank + 0.5) / (2 * n)
                seen[j] += 1
            result.append(Individual(x, c))
        if len(result) != size:
            raise ValueError("Insufficient shared population")
        return result

    def evaluate(self, genes: Array) -> Individual:
        """Evaluate bounded keys with a time check between each waiting repair."""
        self.run.ensure_time()
        x = np.clip(np.asarray(genes, dtype=float), 0.0, 1.0)
        if x.shape != (self.dimensions,) or not np.all(np.isfinite(x)):
            raise ValueError("Invalid scheduling keys")
        n = len(self.legal)
        ms = tuple(
            machine
            for legal, key in zip(self.legal, x[:n], strict=True)
            for machine in legal[min(int(float(key) * len(legal)), len(legal) - 1)]
        )
        os = tuple(int(i) // 2 for i in np.argsort(x[n : 3 * n], kind="stable"))
        current = self.run.evaluate(Genome(Genotype(ms, os), tuple(map(float, x[3 * n :]))), "keys")
        return Individual(x, current)


def select_indices(
    values: Array, size: int, cv: Array | None = None
) -> tuple[list[int], NDArray[np.int64], Array]:
    """Rank points by Pareto or feasibility-first dominance and objective crowding."""
    left, right = values[:, None, :], values[None, :, :]
    matrix = np.all(left <= right, axis=2) & np.any(left < right, axis=2)
    if cv is not None:
        matrix = (cv[:, None] < cv[None, :]) | ((cv[:, None] == cv[None, :]) & matrix)
    pending = matrix.sum(axis=0)
    ranks = np.zeros(len(values), dtype=np.int64)
    crowd = np.zeros(len(values))
    layer = np.flatnonzero(pending == 0)
    index = 0
    order = []
    while len(layer):
        ranks[layer] = index
        for coordinate in range(values.shape[1]):
            indices = layer[np.argsort(values[layer, coordinate], kind="stable")]
            spread = values[indices[-1], coordinate] - values[indices[0], coordinate]
            if spread <= 0:
                continue
            crowd[indices[[0, -1]]] = np.inf
            crowd[indices[1:-1]] += (
                values[indices[2:], coordinate] - values[indices[:-2], coordinate]
            ) / spread
        order.extend(sorted(map(int, layer), key=lambda i: -crowd[i]))
        pending[layer] = -1
        pending -= matrix[layer].sum(axis=0)
        layer = np.flatnonzero(pending == 0)
        index += 1
    return order[:size], ranks, crowd
