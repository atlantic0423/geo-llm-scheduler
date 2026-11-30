"""Independent continuous event-order MILP and Step 1 replay receipts."""

from __future__ import annotations

import argparse
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gurobipy as gp  # type: ignore[import-not-found]
from gurobipy import GRB  # type: ignore[import-not-found]

from geo_llm_scheduler.domain.models import (
    Job,
    ProblemInstance,
    Profile,
    Region,
    Schedule,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.neural_timing.decoder import offsets_for, reserve, space_genotype


@dataclass(frozen=True)
class InstanceCase:
    """A synthetic continuous-time micro case and one known legal spatial assignment."""

    name: str
    problem: ProblemInstance
    ms: tuple[int, ...]
    slack: tuple[float, ...]
    free: bool = False


def examples() -> tuple[InstanceCase, ...]:
    """Supply eight independently generated 2–6 job cases with explicit physics."""

    def job(i: int, r: float, p: float, d: float, c: float, v: float, kv: float = 0) -> Job:
        return Job(str(i), r, Profile(p, c, v), Profile(d, c, v), kv)

    def machine(
        i: int, r: int, idle: float, kw: float, roles: tuple[int, ...] = (0, 1)
    ) -> ServingInstance:
        return ServingInstance(str(i), r, 10, idle, kw, roles)

    flat = Region("flat", (Tariff(0, 260, 1),), 0.1)
    multi = Region("TOU", (Tariff(0, 28, 2), Tariff(28, 95, 0.4), Tariff(95, 260, 1)), 0.4)
    cheap = Region("cheap", (Tariff(0, 260, 0.2),), 0.1)
    pack = (job(0, 0, 12, 7, 0.8, 2), job(1, 0, 12, 7, 0.2, 8))
    peak = Region("peak", (Tariff(0, 1160, 1),), 12)
    tail = Region("tail", (Tariff(0, 830, 1), Tariff(830, 1160, 0.5)), 0)
    cases = [
        InstanceCase(
            "orthogonal_pack",
            ProblemInstance(pack, (flat,), (machine(0, 0, 0.1, 1),)),
            (0, 0, 0, 0),
            (0, 8, 17),
        ),
        InstanceCase(
            "split_kv",
            ProblemInstance(
                (job(0, 0, 9, 5, 1, 3, 7), job(1, 12, 7, 5, 1, 3, 9)),
                (multi,),
                (machine(0, 0, 0.1, 1, (0,)), machine(1, 0, 0.05, 0.8, (1,))),
            ),
            (0, 1, 0, 1),
            (0, 8, 27),
        ),
        InstanceCase(
            "interior_peak_balance",
            ProblemInstance(
                (job(0, 770, 200, 10, 1, 2), job(1, 1120, 10, 10, 1, 2)),
                (peak, tail),
                (machine(0, 0, 0, 1), machine(1, 1, 0.1, 0.6)),
            ),
            (0, 0, 1, 1),
            (0, 12, 37),
        ),
        InstanceCase(
            "idle_coupling",
            ProblemInstance(
                (job(0, 8, 11, 9, 1, 2, 8), job(1, 49, 9, 9, 1, 2, 10)),
                (multi, cheap),
                (
                    machine(0, 0, 0.2, 1),
                    machine(1, 1, 0.05, 0.6, (0,)),
                    machine(2, 1, 0.07, 0.6, (1,)),
                ),
            ),
            (0, 0, 0, 0),
            (0, 12, 28),
            True,
        ),
    ]
    for n in (3, 4, 5, 6):
        jobs = tuple(job(i, 11 + 33 * i, 6 + i % 2, 5, 1, 3, 2) for i in range(n))
        cases.append(
            InstanceCase(
                f"staggered_{n}",
                ProblemInstance(
                    jobs, (multi, cheap), (machine(0, 0, 0.03, 1), machine(1, 1, 0.08, 0.7))
                ),
                (0, 0) * n,
                (0, 6, 16),
                n <= 4,
            )
        )
    return tuple(cases)


def _model(
    env: Any,
    case: InstanceCase,
    flow_cap: float,
    *,
    fixed_starts: tuple[float, ...] | None = None,
    free: bool = False,
) -> tuple[Any, dict[str, Any]]:
    p = case.problem
    h = min(r.tariffs[-1].end for r in p.regions)
    profiles = [p.profile(o) for o in range(p.operation_count)]
    base_flow = sum(q.duration for q in profiles)
    # Per-operation bounds are derived from the common Flow limit and all other jobs' minima.
    bounds: list[tuple[float, float]] = []
    for i, job in enumerate(p.jobs):
        minimum = base_flow
        if not free:
            minimum += sum(
                j.kv_delay for k, j in enumerate(p.jobs) if case.ms[2 * k] != case.ms[2 * k + 1]
            )
        kv = job.kv_delay if not free and case.ms[2 * i] != case.ms[2 * i + 1] else 0.0
        slack = max(0.0, flow_cap - minimum)
        for stage, ready in enumerate((job.release, job.release + job.prefill.duration + kv)):
            op = 2 * i + stage
            offset = fixed_starts[op] if fixed_starts is not None else ready
            upper = (
                offset
                if fixed_starts is not None
                else min(h - profiles[op].duration, ready + slack)
            )
            bounds.extend(
                ((offset, upper), (offset + profiles[op].duration, upper + profiles[op].duration))
            )
    cmax = len(bounds)
    bounds.append((max(lo for lo, _ in bounds[1::2]), max(hi for _, hi in bounds[1::2])))
    grid = sorted(
        {0.0, h}
        | {float(t) for t in range(900, math.ceil(h), 900)}
        | {t.end for region in p.regions for t in region.tariffs if t.end < h}
    )
    grid_ids = list(range(len(bounds), len(bounds) + len(grid)))
    bounds.extend((b, b) for b in grid)

    model = gp.Model(case.name, env=env)
    model.Params.Threads = 1
    model.Params.Seed = 20261130
    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9
    model.Params.OptimalityTol = 1e-9
    model.Params.TimeLimit = 90
    slots = range(len(bounds))
    # Assignment ranges exclude impossible orders by comparing continuous event bounds.
    allowed = {
        e: range(
            sum(hi < lo_e for _, hi in bounds), len(bounds) - sum(lo > hi_e for lo, _ in bounds)
        )
        for e, (lo_e, hi_e) in enumerate(bounds)
    }
    x = model.addVars([(e, k) for e in slots for k in allowed[e]], vtype=GRB.BINARY)
    time = model.addVars(slots, lb=0, ub=h)
    event = model.addVars(
        slots, lb={e: bounds[e][0] for e in slots}, ub={e: bounds[e][1] for e in slots}
    )
    rank = {}
    for e in slots:
        model.addConstr(gp.quicksum(x[e, k] for k in allowed[e]) == 1)
        rank[e] = gp.quicksum(k * x[e, k] for k in allowed[e])
        for k in allowed[e]:
            model.addGenConstrIndicator(x[e, k], 1, time[k] == event[e])
    for k in slots:
        model.addConstr(gp.quicksum(x[e, k] for e in slots if (e, k) in x) == 1)
        if k:
            model.addConstr(time[k - 1] <= time[k])
    for a, b in zip(grid_ids, grid_ids[1:]):
        model.addConstr(rank[a] + 1 <= rank[b])
    model.addGenConstrMax(event[cmax], [event[4 * i + 3] for i in range(len(p.jobs))])
    for i in range(len(p.jobs)):
        model.addConstr(rank[4 * i + 3] <= rank[cmax])
        model.addConstr(rank[4 * i + 1] + 1 <= rank[4 * i + 2])

    routes: list[list[tuple[int, int]]] = []
    route_vars = {}
    for i, j in enumerate(p.jobs):
        options = (
            [
                (a, b)
                for a in p.eligible(2 * i)
                for b in p.eligible(2 * i + 1, p.instances[a].region)
            ]
            if free
            else [(case.ms[2 * i], case.ms[2 * i + 1])]
        )
        routes.append(options)
        for a, b in options:
            route_vars[i, a, b] = model.addVar(vtype=GRB.BINARY, lb=int(not free))
        model.addConstr(gp.quicksum(route_vars[i, a, b] for a, b in options) == 1)
        transfer = j.kv_delay * gp.quicksum(route_vars[i, a, b] for a, b in options if a != b)
        model.addConstr(event[4 * i] >= j.release)
        model.addConstr(event[4 * i + 2] >= event[4 * i + 1] + transfer)
    for o, q in enumerate(profiles):
        model.addConstr(event[2 * o + 1] == event[2 * o] + q.duration)
        model.addConstr(rank[2 * o] + 1 <= rank[2 * o + 1])
    flow = gp.quicksum(event[4 * i + 3] - j.release for i, j in enumerate(p.jobs))
    model.addConstr(flow <= flow_cap)

    def occurred(e: int, k: int) -> Any:
        return gp.quicksum(x[e, b] for b in allowed[e] if b <= k)

    def gate_length(length: Any, enabled: Any, upper: float) -> Any:
        used = model.addVar(lb=0, ub=upper)
        model.addConstr(used <= length)
        model.addConstr(used <= upper * enabled)
        model.addConstr(used >= length - upper * (1 - enabled))
        return used

    windows_count = math.ceil(h / 900)
    windows: list[list[Any]] = [[gp.LinExpr() for _ in range(windows_count)] for _ in p.regions]
    tou = gp.LinExpr()
    for k in range(len(bounds) - 1):
        active = model.addVars(len(p.instances), vtype=GRB.BINARY)
        duration = time[k + 1] - time[k]
        for m, machine in enumerate(p.instances):
            running = []
            for o in range(p.operation_count):
                choices = [(a, b) for a, b in routes[o // 2] if (a, b)[o % 2] == m]
                if not choices or k < allowed[2 * o].start or k >= allowed[2 * o + 1].stop - 1:
                    continue
                period = occurred(2 * o, k) - occurred(2 * o + 1, k)
                if free and len(choices) != len(routes[o // 2]):
                    selected = gp.quicksum(route_vars[o // 2, a, b] for a, b in choices)
                    running_here = model.addVar(vtype=GRB.BINARY)
                    model.addConstr(running_here >= selected + period - 1)
                    model.addConstr(running_here <= selected)
                    model.addConstr(running_here <= period)
                    period = running_here
                running.append((o, period))
                model.addConstr(active[m] >= period)
            model.addConstr(active[m] <= gp.quicksum(v for _, v in running))
            model.addConstr(gp.quicksum(profiles[o].compute * v for o, v in running) <= 1)
            model.addConstr(gp.quicksum(profiles[o].vram * v for o, v in running) <= machine.vram)
        for b, (lo, hi) in enumerate(zip(grid, grid[1:])):
            begin, end = grid_ids[b : b + 2]
            if k < allowed[begin].start or k >= allowed[end].stop - 1:
                continue
            band = model.addVar(vtype=GRB.BINARY)
            model.addConstr(band == occurred(begin, k) - occurred(end, k))
            # Batch idle charges stop at Cmax, and busy intervals are already before it.
            live = model.addVar(vtype=GRB.BINARY)
            after = occurred(cmax, k)
            model.addConstr(live <= band)
            model.addConstr(live <= 1 - after)
            model.addConstr(live >= band - after)
            span = hi - lo
            band_length = gate_length(duration, live, h)
            model.addConstr(band_length <= span)
            for m, machine in enumerate(p.instances):
                busy = gate_length(band_length, active[m], span)
                energy = (
                    machine.idle_kw * band_length + (machine.active_kw - machine.idle_kw) * busy
                )
                price = next(
                    t.price for t in p.regions[machine.region].tariffs if t.start <= lo < t.end
                )
                windows[machine.region][int(lo // 900)] += energy / 900
                tou += price / 3600 * energy
    demand = []
    for r, region in enumerate(p.regions):
        variable = model.addVar(lb=0, name=f"peak_{r}")
        for average in windows[r]:
            model.addConstr(variable >= average)
        demand.append(variable * region.demand_rate)
    objective = tou + gp.quicksum(demand)
    model.setObjective(objective)
    return model, dict(
        event=event,
        routes=routes,
        route_vars=route_vars,
        flow=flow,
        tou=tou,
        demand=demand,
        objective=objective,
        windows=windows,
        cmax=cmax,
    )


def solve(
    env: Any,
    case: InstanceCase,
    cap: float,
    *,
    starts: tuple[float, ...] | None = None,
    free: bool = False,
) -> dict[str, Any]:
    """Solve one point, verify each physical ledger field, and replay its physical witness."""
    p = case.problem
    model, data = _model(env, case, cap, fixed_starts=starts, free=free)
    with model:
        model.optimize()
        result: dict[str, Any] = {
            "status": model.Status,
            "seconds": model.Runtime,
            "gap": model.MIPGap if model.SolCount else None,
            "nodes": model.NodeCount,
            "flow_cap": cap,
        }
        if model.Status != GRB.OPTIMAL:
            return result
        assert model.MIPGap == 0
        bill_bound = model.ObjBound
        if starts is None:
            model.addConstr(data["objective"] <= model.ObjVal)
            model.setObjective(data["flow"])
            model.optimize()
            result.update(
                tie_break_status=model.Status,
                tie_break_seconds=model.Runtime,
                tie_break_gap=model.MIPGap if model.SolCount else None,
            )
            assert model.Status == GRB.OPTIMAL and model.MIPGap == 0, case.name
        ms = tuple(
            m
            for i, routes in enumerate(data["routes"])
            for a, b in routes
            if data["route_vars"][i, a, b].X > 0.5
            for m in (a, b)
        )
        g = space_genotype(p, ms)
        raw = tuple(data["event"][2 * o].X for o in range(p.operation_count))
        physical = evaluate(p, g, Schedule(raw))
        assert physical.feasible
        reported_horizon = data["event"][data["cmax"]].X
        windows = [[w.getValue() for w in row] for row in data["windows"]]
        errors = {
            "flow": abs(data["flow"].getValue() - physical.flow),
            "horizon": abs(reported_horizon - Schedule(raw).horizon(p)),
            "tou": abs(data["tou"].getValue() - physical.tou),
            "demand": max(
                abs(w.getValue() - d) for w, d in zip(data["demand"], physical.demand, strict=True)
            ),
            "bill": abs(data["objective"].getValue() - physical.bill),
            "optimal_bill": abs(bill_bound - physical.bill),
            "windows": max(
                (
                    abs(a - b)
                    for r, row in enumerate(windows)
                    for a, b in zip(
                        row,
                        (*physical.windows[r], *(0.0,) * (len(row) - len(physical.windows[r]))),
                        strict=True,
                    )
                ),
                default=0.0,
            ),
        }
        assert max(errors.values()) < 1e-9, (case.name, errors)
        # Solver tolerance can leave a sub-ulp discrepancy at an active precedence face.
        replay_input = list(raw)
        for i, j in enumerate(p.jobs):
            o = 2 * i
            replay_input[o] = max(raw[o], j.release)
            replay_input[o + 1] = max(
                raw[o + 1], replay_input[o] + j.prefill.duration + (ms[o] != ms[o + 1]) * j.kv_delay
            )
        replay = reserve(p, ms, offsets_for(p, ms, replay_input))
        assert replay.reason is None
        replay_exact = evaluate(p, g, Schedule(replay.starts))
        assert replay_exact.feasible
        replay_error = max(abs(a - b) for a, b in zip(raw, replay.starts, strict=True))
        assert replay_error < 1e-12, (case.name, raw, replay, replay_error)
        result.update(
            ms=ms,
            starts=raw,
            flow=physical.flow,
            horizon=reported_horizon,
            tou=physical.tou,
            demand=physical.demand,
            windows=physical.windows,
            bill=physical.bill,
            best_bound=bill_bound,
            errors=errors,
            replay_max_abs_seconds=replay_error,
            replay_bill_error=abs(replay_exact.bill - physical.bill),
        )
        return result


def main() -> None:
    """Run a real license solve, then record the A/B/C continuous-time comparisons."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    # License banner stays internal. Persist only a coarse category, never credentials.
    with tempfile.TemporaryDirectory() as temp, gp.Env(empty=True) as env:
        log = Path(temp) / "gurobi.log"
        env.setParam("LogToConsole", 0)
        env.setParam("LogFile", str(log))
        env.start()
        with gp.Model(env=env) as probe:
            probe.addVars(2101, name="unrestricted_capacity_probe")
            binary = probe.addVar(vtype=GRB.BINARY)
            probe.setObjective(binary, GRB.MAXIMIZE)
            probe.optimize()
            assert probe.Status == GRB.OPTIMAL and binary.X == 1 and probe.MIPGap == 0
            banner = log.read_text(encoding="utf-8", errors="replace").lower()
            category = "academic" if "academic" in banner else "unrestricted-size solve verified"
            receipt: dict[str, Any] = {
                "version": gp.gurobi.version(),
                "license_type": category,
                "license_selftest_status": probe.Status,
                "license_selftest_gap": probe.MIPGap,
                "license_selftest_variables": probe.NumVars,
                "seed": 20261130,
                "cases": [],
            }
        env.setParam("OutputFlag", 0)
        for case in examples():
            if args.case and args.case != case.name:
                continue
            zero = (0.0,) * case.problem.operation_count
            decoded = reserve(case.problem, case.ms, zero)
            assert decoded.reason is None
            target = evaluate(
                case.problem, space_genotype(case.problem, case.ms), Schedule(decoded.starts)
            )
            a = solve(env, case, target.flow, starts=decoded.starts)
            b = [solve(env, case, target.flow + s) for s in case.slack]
            c = (
                [solve(env, case, target.flow + s, free=True) for s in case.slack]
                if case.free
                else []
            )
            receipt["cases"].append(
                dict(name=case.name, jobs=len(case.problem.jobs), A=a, B=b, C=c)
            )
            dump(args.out, receipt)
            print(case.name, "A/B/C", [v["status"] for v in (a, *b, *c)], flush=True)
        if not receipt["cases"]:
            raise ValueError("No matching micro-instance")
        assert all(
            v["status"] == GRB.OPTIMAL
            for case_row in receipt["cases"]
            for v in (case_row["A"], *case_row["B"], *case_row["C"])
        )


if __name__ == "__main__":
    main()
