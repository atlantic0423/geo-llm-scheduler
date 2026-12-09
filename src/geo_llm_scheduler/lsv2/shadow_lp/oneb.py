"""One zero-gap solve, deterministic reconstruction, recorded primal certificate."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeWarning, linprog  # type: ignore[import-untyped]

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate

from . import lp1b_kernel as kernel
from .duals import DualMap, extract_duals

EPS = 1e-7


def f(candidate: Candidate) -> float:
    """Return exact Total Flow Time."""
    return candidate.evaluation.flow


def b(candidate: Candidate) -> float:
    """Return exact Electricity Bill."""
    return candidate.evaluation.bill


def certify(
    problem: ProblemInstance,
    genotype: Genotype,
    starts: Sequence[float] | NDArray[np.float64],
    origin: str,
) -> Candidate:
    """Construct a candidate through the independent exact evaluator."""
    schedule = Schedule(tuple(map(float, starts)))
    return Candidate(genotype, schedule, evaluate(problem, genotype, schedule), origin)


def cert(problem: ProblemInstance, record: dict[str, Any]) -> Candidate:
    """Recreate an exact candidate from its serialized schedule."""
    g = Genotype(tuple(record["ms"]), tuple(record["os"]))
    return certify(problem, g, record["starts"], record.get("origin", "pdcs"))


def row(candidate: Candidate) -> dict[str, Any]:
    """Pack a complete candidate for audit or replay."""
    e = candidate.evaluation
    return dict(
        ms=candidate.genotype.ms,
        os=candidate.genotype.os,
        starts=candidate.schedule.starts,
        flow=e.flow,
        bill=e.bill,
        demand=e.demand,
        tou=e.tou,
        origin=candidate.origin,
    )


def cap_anchor(rows: list[dict[str, Any]], cap: float) -> dict[str, Any]:
    """Choose the cheapest on-cap anchor using a uniform in-memory/JSON tie key."""

    def key(candidate: dict[str, Any]) -> tuple[Any, ...]:
        flow, bill = candidate["flow"], candidate["bill"]
        identity = tuple(candidate["ms"]), tuple(candidate["os"])
        return (0, bill, flow, *identity) if flow <= cap + EPS else (1, flow, bill, *identity)

    return min(rows, key=key)


def proven_lower(model: kernel.ModelTuple, n: int) -> float:
    """Propagate lower bounds without the Flow or free-peak rows of 1B."""
    _, a, rhs_vec, bounds, tags, _ = model
    lo = np.array([float(x[0]) if x[0] is not None else -np.inf for x in bounds[:n]])
    hi = np.array([float(x[1]) if x[1] is not None else np.inf for x in bounds[:n]])
    move_from: list[int] = []
    move_to: list[int] = []
    cost_list: list[float] = []
    for i, lab in enumerate(tags):
        if lab[0] in ("flow", "IV_peak"):
            continue
        row_start, row_stop = a.indptr[i : i + 2]
        units = a.data[row_start:row_stop]
        idx = a.indices[row_start:row_stop]
        rhs = rhs_vec[i]
        if len(idx) == 1:
            j = int(idx[0])
            if units[0] < 0:
                lo[j] = max(lo[j], float(-rhs))
            else:
                hi[j] = min(hi[j], float(rhs))
        elif len(idx) == 2:
            pos = int(units[1] > 0)
            move_from.append(int(idx[pos]))
            move_to.append(int(idx[1 - pos]))
            cost_list.append(float(rhs))
        else:
            raise AssertionError("Unexpected difference row in frozen 1B")
    src = np.asarray(move_from, dtype=int)
    dst = np.asarray(move_to, dtype=int)
    cost = np.asarray(cost_list, dtype=np.float64)
    for _ in range(n):
        if np.any(lo > hi + 1e-6):
            return float("inf")
        old = lo.copy()
        np.maximum.at(lo, dst, old[src] - cost)
        if np.array_equal(old, lo):
            break
    return float(lo[1::2].sum()) - n * 1e-7


def projection(
    p: ProblemInstance, q: Candidate, cell: kernel.Cell, raw: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int]:
    """Project LP starts onto machine-order and KV precedence constraints."""
    times = raw.copy()
    n = p.operation_count
    d = np.array([p.profile(o).duration for o in range(n)], dtype=np.float64)
    ms = q.genotype.ms
    iteration = 0
    for iteration in range(1, 7):
        prior = times.copy()
        for j in range(n // 2):
            a = 2 * j
            k = a + 1
            times[k] = max(
                times[k], times[a] + d[a] + (p.jobs[j].kv_delay if ms[a] != ms[k] else 0.0)
            )
        for order in cell.orders:
            end = -1.0
            for o, start in order:
                if start:
                    times[o] = max(times[o], end)
                else:
                    end = max(end, times[o] + d[o])
        if np.array_equal(prior, times):
            break
    return times, iteration


def bound_violation(
    x: Sequence[float] | NDArray[np.float64],
    bounds: Sequence[tuple[float | None, float | None]],
) -> float:
    """Return maximum variable bound violation across a solution vector."""
    return max(
        0.0,
        max(
            (
                max(
                    0.0,
                    lb - float(v) if lb is not None else 0.0,
                    float(v) - ub if ub is not None else 0.0,
                )
                for v, (lb, ub) in zip(x, bounds, strict=True)
            ),
            default=0.0,
        ),
    )


def classify(status: int) -> str:
    """Map scipy/HiGHS exit code to outcome label."""
    return {0: "certified", 1: "solver_timeout", 2: "solver_infeasible"}.get(status, "solver_other")


def oneb(
    p: ProblemInstance,
    q: Candidate | None,
    cap: float,
    deadline: float | None = None,
    clock: Callable[[], float] = perf_counter,
    solver: Callable[..., Any] = linprog,
    *,
    diagnostics: bool = True,
    corner: str | None = None,
    dual_out: list[DualMap] | None = None,
) -> tuple[Candidate | None, dict[str, Any]]:
    """Solve one fixed cell, with zero gap and independent exact certification."""
    start = clock()
    stop = min(start + 2.0, deadline) if deadline is not None else start + 2.0
    info: dict[str, Any] = dict(
        fired=0,
        solves=0,
        status=None,
        displacement=0.0,
        passes=0,
        reconstructed=False,
        safe_gap=0.0,
        solve_s=0.0,
        initial_failure=None,
        exact_checks=0,
    )

    def done(why: str, v: Candidate | None = None) -> tuple[Candidate | None, dict[str, Any]]:
        info.update(outcome=why, wall_s=clock() - start)
        if v is not None and clock() >= stop:
            info["outcome"] = "deadline"
            return None, info
        return v, info

    if start >= stop:
        return done("deadline")
    if q is None:
        return done("decode_failure")
    if not q.evaluation.feasible:
        return done("raw_infeasible")
    ce = kernel.initial_cell(p, q.genotype, q.schedule)
    if ce is None:
        return done("no_cell")
    model = kernel.build_model(p, q.genotype, q.schedule, q.evaluation, cap, ce, 0.0)
    if model is None:
        return done("no_model")
    n = p.operation_count
    low = proven_lower(model, n) + f(q)
    info["lower_flow"] = float(low) if np.isfinite(low) else None
    if low > cap + EPS:
        return done("bound_over_cap")
    cost, a, z, bounds, labels, offset = model
    t = clock()
    info["build_s"] = t - start
    if t >= stop:
        return done("deadline")
    info.update(fired=1, solves=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        try:
            fit = solver(
                cost,
                A_ub=a,
                b_ub=z,
                bounds=bounds,
                method="highs-ds",
                options=dict(
                    threads=1,
                    time_limit=min(1.5, stop - t),
                    primal_feasibility_tolerance=1e-9,
                    dual_feasibility_tolerance=1e-9,
                ),
            )
        except (RuntimeError, ValueError) as exc:
            info["error"] = type(exc).__name__
            return done("solver_other")
    info.update(status=int(fit.status), solve_s=clock() - t)
    if clock() >= stop:
        return done("deadline")
    if not fit.success or int(fit.status) != 0:
        return done(classify(int(fit.status)) if int(fit.status) != 0 else "solver_other")
    assert len(fit.x) == n + len(p.regions)
    anchor = np.asarray(q.schedule.starts, dtype=np.float64)
    raw = anchor + fit.x[:n]
    target = float(fit.fun + offset)
    peaks = fit.x[n:].tolist()
    info.update(target_bill=target, peaks=peaks)

    def check(s: NDArray[np.float64]) -> tuple[Candidate | None, str | None]:
        dx = np.r_[s - anchor, peaks]
        r = float(max(0.0, np.max(a @ dx - z)))
        bv = float(bound_violation(dx, bounds))
        info.update(row_residual=r, bound_violation=bv)
        if not np.isfinite(dx).all():
            return None, "non_finite"
        if r > EPS or bv > EPS:
            return None, "row_or_bound"
        info["exact_checks"] += 1
        cand = certify(p, q.genotype, s, "stage0_zero_gap")
        if not cand.evaluation.feasible:
            return None, "resource_or_precedence"
        er = abs(b(cand) - target)
        info["bill_error"] = er
        if f(cand) > cap + EPS:
            return None, "flow"
        if er >= EPS:
            return None, "bill"
        return cand, None

    v, why = check(raw)
    if why:
        info["initial_failure"] = why
        fixed, iterations = projection(p, q, ce, raw)
        shift = float(np.max(abs(fixed - raw)))
        info.update(displacement=shift, passes=iterations)
        if shift <= EPS:
            v, why = check(fixed)
            info["reconstructed"] = v is not None
    if v is None:
        info["reason"] = why
        return done("exact_reject")
    info.update(pre_projection_starts=raw.tolist())
    dual = None
    if diagnostics or dual_out is not None:
        dual = extract_duals(fit, labels, v.evaluation, b(q) - b(v), corner)
        if diagnostics:
            info["dual_map"] = dual.as_dict()
    result, receipt = done("certified", v)
    if result is not None and dual is not None and dual_out is not None:
        dual_out.append(dual)
    return result, receipt


def independent(
    p: ProblemInstance,
    anchor: dict[str, Any],
    cap: float,
    v: dict[str, Any],
    m: dict[str, Any],
) -> float:
    """Read the certificate from disk and independently recompute exact and rows."""
    q = cert(p, anchor)
    z = cert(p, v)
    assert q.evaluation.feasible and z.evaluation.feasible
    assert (f(z), b(z)) == (v["flow"], v["bill"]) and abs(z.evaluation.tou - v["tou"]) < EPS
    assert len(z.evaluation.demand) == len(v["demand"]) and all(
        abs(a_v - bb_v) < EPS for a_v, bb_v in zip(z.evaluation.demand, v["demand"], strict=True)
    )
    assert (
        q.genotype == z.genotype
        and f(z) <= cap + EPS
        and m["safe_gap"] == 0.0
        and m["solves"] == 1
        and m["passes"] <= 6
    )
    x = np.r_[np.asarray(z.schedule.starts) - np.asarray(q.schedule.starts), m["peaks"]]
    ce = kernel.initial_cell(p, q.genotype, q.schedule)
    assert ce is not None
    built = kernel.build_model(p, q.genotype, q.schedule, q.evaluation, cap, ce, 0.0)
    assert built is not None
    obj, a_mat, r_vec, bounds, _, offset = built
    assert float(np.max(a_mat @ x - r_vec)) <= EPS and bound_violation(x, bounds) <= EPS
    assert abs(b(z) - m["target_bill"]) < EPS and abs(b(z) - (float(obj @ x) + offset)) < EPS
    shift = float(
        np.max(abs(np.asarray(z.schedule.starts) - np.asarray(m["pre_projection_starts"])))
    )
    assert shift <= EPS and shift == m["displacement"]
    return shift
