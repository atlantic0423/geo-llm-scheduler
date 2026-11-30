"""Batched native research timing with independently checked Python reference modes."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate, tied_peaks
from geo_llm_scheduler.io.validation import validate_problem
from geo_llm_scheduler.neural_timing.decoder import Reservation, certify, reserve
from geo_llm_scheduler.neural_timing.witness import WitnessSet
from geo_llm_scheduler.utils.numeric import TOL


def _compare(
    name: str,
    actual: Iterable[float],
    expected: Iterable[float],
    atol: float,
) -> dict[str, float]:
    absolute = relative = 0.0
    for a, b in zip(actual, expected, strict=True):
        a, b = float(a), float(b)
        if not math.isclose(a, b, rel_tol=TOL.relative, abs_tol=atol):
            raise AssertionError(f"{name}: native {a!r}, reference {b!r}")
        absolute = max(absolute, abs(a - b))
        if b != 0.0:
            relative = max(relative, abs(a - b) / abs(b))
    return {"absolute": absolute, "relative_nonzero_reference": relative}


class BatchEngine:
    """Compile one immutable Python instance to the native v8 engine.

    Set PYTHONPATH to include build/neural_timing from the supplied build script.
    """

    def __init__(self, problem: ProblemInstance) -> None:
        validate_problem(problem)
        if not problem.power_model.legacy:
            raise ValueError("Native Step 1 supports only the v8 two-state power model")
        self.problem = problem
        profiles = [problem.profile(o) for o in range(problem.operation_count)]
        self._engine = importlib.import_module("_neural_timing").Engine(
            [(p.duration, p.compute, p.vram) for p in profiles],
            [(m.region, m.vram, m.idle_kw, m.active_kw) for m in problem.instances],
            [[(t.start, t.end, t.price) for t in r.tariffs] for r in problem.regions],
            [j.release for j in problem.jobs],
            [j.kv_delay for j in problem.jobs],
            [r.demand_rate for r in problem.regions],
            TOL.relative,
            TOL.compute,
            TOL.vram,
        )

    def expand(
        self,
        witnesses: WitnessSet,
        offsets: ArrayLike,
        *,
        workers: int = 1,
        windows: bool = False,
        verify: str | Iterable[int] = "none",
        profile: bool = False,
    ) -> dict[str, Any]:
        """Expand [K,2N] offsets in one native call or return explicit MS rejection.

        Verification accepts 'none', 'all', or explicit row indices. Native-only
        timings omit the Python verification work. The frozen exact check is
        mandatory when a downstream caller certifies a Candidate for the archive.
        Do not modify the input array while the native call is running.
        """
        actions = np.ascontiguousarray(offsets, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != self.problem.operation_count:
            raise ValueError("Expected a [K, 2N] offset matrix")
        if witnesses.problem is not self.problem:
            raise ValueError("Fallback witnesses belong to a different input")
        if workers < 1:
            raise ValueError("workers must be positive")
        if isinstance(verify, str):
            if verify not in ("none", "all"):
                raise ValueError("verify must be 'none', 'all', or row indices")
            rows = tuple(range(len(actions))) if verify == "all" else ()
        else:
            rows = tuple(verify)
        if any(not 0 <= i < len(actions) for i in rows):
            raise ValueError("Verification index out of range")
        if witnesses.fastest is None:
            if not np.all(np.isfinite(actions)) or np.any(actions < 0):
                raise ValueError("Offsets must be finite and nonnegative")
            return {
                "feasible": np.zeros(len(actions), dtype=bool),
                "fell_back": np.zeros(len(actions), dtype=bool),
                "reason": "no_feasible_witness",
                "verified": [],
            }
        fastest = witnesses.fastest
        result: dict[str, Any] = self._engine.run(
            witnesses.genotype.ms,
            actions,
            fastest.candidate.schedule.starts,
            fastest.commit_order,
            windows or bool(rows),
            workers,
            profile,
        )
        result["feasible"] = np.ones(len(actions), dtype=bool)
        result["reason"] = None
        result["verified"] = [self._verify(witnesses, actions, result, i) for i in rows]
        if not windows:
            result.pop("windows")
        return result

    def certify_row(self, witnesses: WitnessSet, batch: dict[str, Any], row: int) -> Candidate:
        """Materialize one native row through the exact archive gateway."""
        if witnesses.problem is not self.problem:
            raise ValueError("Fallback witnesses belong to a different input")
        if not 0 <= row < len(batch["feasible"]) or not batch["feasible"][row]:
            raise ValueError("Cannot certify a rejected or missing batch row")
        starts = tuple(float(value) for value in batch["starts"][row])
        order = tuple(int(value) for value in batch["commit_orders"][row])
        proposal = Reservation(starts, order)
        origin = "target_cpp_fallback" if batch["fell_back"][row] else "target_cpp"
        return certify(self.problem, witnesses.genotype, proposal, origin)

    def _verify(
        self,
        witnesses: WitnessSet,
        actions: np.ndarray,
        result: dict[str, Any],
        i: int,
    ) -> dict[str, Any]:
        ms = witnesses.genotype.ms
        reference = reserve(self.problem, ms, actions[i])
        fallback = reference.reason is not None
        if fallback:
            assert witnesses.fastest is not None
            starts = witnesses.fastest.candidate.schedule.starts
            order = witnesses.fastest.commit_order
        else:
            starts, order = reference.starts, reference.commit_order
        assert bool(result["fell_back"][i]) == fallback
        assert tuple(result["commit_orders"][i]) == order
        native_starts = tuple(float(x) for x in result["starts"][i])
        reference_schedule = Schedule(starts)
        ref = evaluate(self.problem, witnesses.genotype, reference_schedule)
        native_exact = evaluate(self.problem, witnesses.genotype, Schedule(native_starts))
        assert ref.feasible and native_exact.feasible and result["feasible"][i]
        windows = result["windows"][i]
        assert len(windows) == len(ref.windows)
        native_peaks = [tied_peaks(tuple(row)) for row in windows]
        assert native_peaks == [tied_peaks(row) for row in ref.windows]
        assert native_peaks == [tied_peaks(row) for row in native_exact.windows]
        window_errors = [
            _compare("regional_windows", a, b, TOL.power)
            for a, b in zip(windows, ref.windows, strict=True)
        ]
        scale = ("absolute", "relative_nonzero_reference")
        errors = {
            "starts": _compare("starts", native_starts, starts, TOL.time),
            "flow": _compare("flow", [result["flows"][i]], [ref.flow], TOL.time),
            "horizon": _compare(
                "horizon",
                [result["horizons"][i]],
                [reference_schedule.horizon(self.problem)],
                TOL.time,
            ),
            "tou": _compare("tou", [result["tous"][i]], [ref.tou], TOL.cost),
            "demand": _compare("demand", result["demands"][i], ref.demand, TOL.cost),
            "bill": _compare("bill", [result["bills"][i]], [ref.bill], TOL.cost),
            "windows": {key: max((w[key] for w in window_errors), default=0.0) for key in scale},
        }
        return {
            "row": i,
            "fallback": fallback,
            "window_counts": list(map(len, windows)),
            "errors": errors,
        }
