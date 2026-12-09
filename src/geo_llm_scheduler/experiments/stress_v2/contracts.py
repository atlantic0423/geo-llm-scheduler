"""Twenty-eight frozen physical examples. Expected integral segments are specified by hand."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Callable

from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import (
    Genotype,
    Job,
    ProblemInstance,
    Profile,
    Region,
    Schedule,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.evaluation.exact import evaluate, tied_peaks
from geo_llm_scheduler.io.loaders import save_instance
from geo_llm_scheduler.io.validation import validate_genotype, validate_problem
from geo_llm_scheduler.operators.peak_coalition import PeakCoalition, peak_reduced
from geo_llm_scheduler.scheduling.resources import ResourceCalendar, fits

from .ledger import W, candidate, witness


def _job(
    i: int, a: float = 10, b: float = 10, c: float = 0.5, v: float = 4, kv: float = 0, r: float = 0
) -> Job:
    return Job(str(i), r, Profile(a, c, v), Profile(b, c, v), kv)


def _machine(
    i: int,
    r: int = 0,
    v: float = 16,
    idle: float = 0,
    active: float = 1,
    ph: tuple[int, ...] = (0, 1),
) -> ServingInstance:
    return ServingInstance(str(i), r, v, idle, active, ph)


def _region(i: int, price: float = 1, rate: float = 1, end: float = 30000) -> Region:
    return Region(str(i), (Tariff(0, end, price),), rate)


def _error(fn: Callable[[], object]) -> str | None:
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    return None


def _capacity(p: ProblemInstance, g: Genotype, s: Schedule) -> list[dict]:
    out = []
    for o, m in enumerate(g.ms):
        cal = ResourceCalendar(p)
        for k, n in enumerate(g.ms):
            if k != o and n == m:
                cal.commit(n, k, s.starts[k])
        ref = fits(p, g, s, o, s.starts[o])
        fast = cal.fits(m, o, s.starts[o])
        assert ref == fast
        out.append(dict(operation=o, eligible=m in p.eligible(o), fits=ref, indexed=fast))
    return out


def _check_numbers(book: dict, expected: dict) -> None:
    for key, value in expected.items():
        a, b = book[key], value

        def compare(x: object, y: object) -> None:
            if isinstance(y, (tuple, list)):
                assert isinstance(x, (list, tuple))
                for i, j in zip(x, y, strict=True):
                    compare(i, j)
            else:
                assert isinstance(x, (float, int)) and isinstance(y, (float, int))
                assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10), (key, x, y)

        compare(a, b)


def contracts(root: Path) -> dict:
    """Materialize strictly K1 through K7 and check reference and indexed paths."""
    out = root / "contract_28"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for family in range(1, 8):
        for i in range(4):
            name = f"K{family}_{i + 1}"
            jobs: tuple[Job, ...] = (_job(0),)
            machines: tuple[ServingInstance, ...] = (_machine(0),)
            regions: tuple[Region, ...] = (_region(0),)
            ms: tuple[int, ...] = (0, 0)
            times: tuple[float, ...] = (0.0, 10.0)
            note = "one machine busy continuously; one partial window"
            expected: dict = {}
            stage = "accepted"
            extra: dict = {}
            if family == 1:
                jobs = (_job(0, v=(16, 15.9, 16 + 1e-10, 8)[i]),)
                if i >= 2:
                    stage = "validate_problem"
                if i == 3:
                    machines = (_machine(0, ph=(0,)), _machine(1, 1, ph=(1,)))
                    regions = (_region(0), _region(1))
                    ms = (0, 1)
                expected = dict(flow=20, tou=20 / 3600, demand=[20 / 900])
            elif family == 2:
                cs = [(0.5, 0.5), (0.3, 0.3, 0.4), (0.25, 0.25), (0.5, 0.50000000025)][i]
                jobs = tuple(_job(k, c=c, v=8 if i == 2 else 1) for k, c in enumerate(cs))
                ms = (0, 0) * len(cs)
                times = (0.0, 10.0) * len(cs)
                expected = dict(flow=20 * len(cs), tou=20 / 3600, demand=[20 / 900])
            elif family == 3:
                delta = (0.0, 5e-10, 5e-8, 0.1)[i]
                jobs = (_job(0, W, W - W * delta / 100),)
                machines = (_machine(0, active=100),)
                times = (0.0, float(W))
                expected = dict(windows=[[100, 100 - delta]], demand=[100], tou=(200 - delta) / 4)
                note = "P fills window 0; D occupies (1-delta/100) of window 1"
            elif family == 4:
                end = (1799, 1800, 1801, 1830)[i]
                jobs = (_job(0, 900, end - 900),)
                times = (0.0, 900.0)
                machines = (_machine(0), _machine(1, idle=0.25), _machine(2, 1, idle=0.5))
                regions = (_region(0), _region(1))
                expected = dict(
                    flow=end,
                    horizon=end,
                    tou=1.75 * end / 3600,
                    demand=[1.25, 0.5],
                    windows=[
                        [k * min(900, end - w) / 900 for w in range(0, end, 900)]
                        for k in (1.25, 0.5)
                    ],
                )
                note = "constant regional kW 1.25 and 0.5 until global end, zero thereafter"
            elif family == 5:
                if i == 0:
                    machines = (_machine(0), _machine(1))
                    ms = (0, 1)
                if i == 1:
                    regions = (_region(0, rate=0),)
                if i == 2:
                    regions = (Region("0", (Tariff(0, 10, 0), Tariff(10, 30000, 1)), 1),)
                if i == 3:
                    regions = (_region(0), _region(1, end=19))
                    machines = (_machine(0), _machine(1, 1))
                    stage = "evaluate"
                expected = dict(
                    flow=20, tou=(10 if i == 2 else 20) / 3600, demand=[0 if i == 1 else 20 / 900]
                )
            elif family == 6:
                times = (0.0, 20.0)
                machines = (_machine(0), _machine(1))
                if i == 0:
                    machines = (_machine(0, v=8), _machine(1, v=24))
                    jobs = (_job(0, v=12),)
                    ms = (1, 1)
                if i == 1:
                    machines = (
                        _machine(0, idle=0.1, active=0.5),
                        _machine(1, idle=0.2, active=0.8),
                    )
                    ms = (0, 1)
                if i >= 2:
                    regions = (_region(0), _region(1), _region(2))
                    machines = tuple(
                        _machine(
                            r,
                            r,
                            idle=0.1 * (r + 1) if i == 2 else 0.1,
                            active=(r + 1) if i == 2 else 1,
                        )
                        for r in range(3)
                    )
                # Baseline idle throughout 30s plus 10s dynamic per stage.
                areas = [
                    30 * sum(m.idle_kw for m in machines if m.region == r)
                    for r in range(len(regions))
                ]
                for m in ms:
                    areas[machines[m].region] += 10 * (machines[m].active_kw - machines[m].idle_kw)
                expected = dict(flow=30, tou=sum(areas) / 3600, demand=[v / 900 for v in areas])
                note = "30s of regional idle plus 10s of each selected stage's dynamic increment"
            elif family == 7 and i <= 1:
                jobs = (_job(0, 1800, 1800, c=1, kv=900), _job(1, 1800, 1800, c=1, kv=2700, r=9000))
                machines = (_machine(0), _machine(1, 1, ph=(0,)), _machine(2, 1, ph=(1,)))
                regions = (_region(0, 3, 0.1), _region(1, 1, 3 if i else 0.1))
                ms = (0, 0, 0, 0)
                times = (0.0, 1800.0, 9000.0, 10800.0)
                expected = dict(flow=7200, bill=6.1)
                note = "Each indivisible 1800s stage covers a full fixed window. Staggered releases attain the unit peak in every used region; all four signatures exhausted."
            elif family == 7 and i == 2:
                machines = (_machine(0, ph=(0,)), _machine(1, ph=(1,)))
                ms = (0, 1)
                jobs = (_job(0, kv=10),)
                times = (0.0, 20.0)
                expected = dict(flow=30, tou=20 / 3600, bill=20 / 3600 + 20 / 900)
                note = "Only one path, with forced 10s transfer."
            else:
                times = (0.0, 20.0)
                expected = dict(flow=30, tou=20 / 3600, demand=[20 / 900])
                note = "Any 0..10s Prefill right shift remains in the same flat-price partial window; energy and peak remain equal."
            if stage == "accepted":
                manual_end = max(
                    times[2 * j + 1] + job.decode.duration for j, job in enumerate(jobs)
                )
                expected.setdefault("horizon", manual_end)
                expected.setdefault(
                    "flow",
                    sum(
                        times[2 * j + 1] + job.decode.duration - job.release
                        for j, job in enumerate(jobs)
                    ),
                )
                if not (family == 7 and i < 2) and "windows" not in expected:
                    # All other single-window fixtures have 20 kW-s, except
                    # K6 whose regional kW-s were derived explicitly above.
                    expected["windows"] = [[area / W] for area in (areas if family == 6 else [20])]
                if family == 7 and i < 2:
                    expected.update(
                        tou=6, demand=[0.1, 0], windows=[[1] * 4 + [0] * 6 + [1] * 4, [0] * 14]
                    )
                expected.setdefault(
                    "demand",
                    [
                        r.demand_rate * max(w)
                        for r, w in zip(regions, expected["windows"], strict=True)
                    ],
                )
                expected.setdefault("bill", expected["tou"] + sum(expected["demand"]))
            p = ProblemInstance(jobs, regions, machines)
            g = Genotype(ms, tuple(j for j in range(len(jobs)) for _ in (0, 1)))
            s = Schedule(times)
            save_instance(p, out / f"{name}.json")
            validation = _error(lambda: validate_problem(p))
            geno = _error(lambda: validate_genotype(p, g))
            record: dict = dict(
                expected_layer=stage,
                input_error=validation,
                genotype_error=geno,
                hand_expected=expected if stage == "accepted" else {"rejection": stage},
                derivation=note,
                ms=ms,
                starts=times,
            )
            if family <= 2:
                record["resource_queries"] = _capacity(p, g, s)
            if family == 1 and i == 2:
                outside = replace(p, jobs=(_job(0, v=16 + 2e-8),))
                assert (
                    _error(lambda: validate_problem(outside))
                    and not evaluate(outside, g, s).feasible
                )
                extra["outside_tolerance"] = {
                    "vram": 16 + 2e-8,
                    "queries": _capacity(outside, g, s),
                }
            if family <= 2 and stage == "accepted":
                assert all(row["indexed"] for row in record["resource_queries"])
            if stage == "validate_problem":
                assert validation and geno
                assert not evaluate(p, g, s).feasible
            elif stage == "evaluate":
                assert validation is None and geno is None
                error = _error(lambda: evaluate(p, g, s))
                assert error and "Tariff" in error
                record["exact_error"] = error
            else:
                assert validation is None and geno is None
                book = witness(p, g, s)
                _check_numbers(book, expected)
                record["ledger"] = book
            if family == 2 and i == 3:
                bad = replace(p, jobs=(jobs[0], _job(1, c=0.50001, v=1)))
                for label, case, timing, feasible in [
                    ("outside", bad, s, False),
                    ("adjacent", bad, Schedule((0, 10, 20, 30)), True),
                ]:
                    checks = _capacity(case, g, timing)
                    assert (
                        all(row["fits"] for row in checks)
                        == feasible
                        == evaluate(case, g, timing).feasible
                    )
                    extra[label] = dict(
                        changed_compute=0.50001,
                        starts=timing.starts,
                        queries=checks,
                        expected=feasible,
                    )
            if family == 3:
                e = candidate(p, g, s)
                batch = PeakCoalition(diagnose=True).propose(p, e, 1, Config(seed=17), Random(17))
                exact = tied_peaks(e.evaluation.windows[0])
                a8 = batch.diagnostics["peaks"]
                assert list(exact) == ([0, 1] if i < 3 else [0])
                assert list(a8) == ([0, 1] if i < 2 else [0])
                shift = (W * delta / 100) / 2
                moved = Schedule(tuple(t + shift for t in times))
                reduced = peak_reduced(p, g, moved, 0, 100)
                assert reduced == (i >= 2)
                extra.update(
                    exact_peaks=exact,
                    a8_original_peaks=a8,
                    strict_reduced=reduced,
                    moved_windows=evaluate(p, g, moved).windows,
                    abs_kw=1e-9,
                    relative_at_100kw=1e-7,
                )
            if family == 6:
                from .moves import reconcile

                dest = (1, 1) if i >= 2 else ms
                new = Schedule((5.0 if i < 2 else 0.0, 40.0 if i == 3 else 20.0))
                extra["updated"] = reconcile(p, g, s, replace(g, ms=dest), new)
            if family == 7 and i < 2:
                rows = []
                for mask in range(4):
                    route = tuple(
                        m for j in range(2) for m in ((1, 2) if mask & (1 << j) else (0, 0))
                    )
                    sched = Schedule(
                        tuple(
                            t
                            for j, job in enumerate(jobs)
                            for t in (
                                job.release,
                                job.release + 1800 + (job.kv_delay if mask & (1 << j) else 0),
                            )
                        )
                    )
                    b = witness(p, replace(g, ms=route), sched)
                    _check_numbers(
                        b,
                        dict(
                            flow=[8, 9, 11, 12][mask] * W,
                            bill=([6.1, 4.2, 4.2, 2.1] if not i else [6.1, 7.1, 7.1, 5.0])[mask],
                        ),
                    )
                    rows.append(b)
                bounds = []
                for mask, book in enumerate(rows):
                    count_b = mask.bit_count()
                    # Exclusive same-machine stages cannot share dynamic energy.
                    energy_lb = 3 * (2 - count_b) + count_b
                    peak_charge_lb = sum(
                        reg.demand_rate
                        for reg, used in zip(regions, (count_b < 2, count_b > 0), strict=True)
                        if used
                    )
                    flow_lb = 8 * W + sum(x.kv_delay for j, x in enumerate(jobs) if mask & (1 << j))
                    assert math.isclose(energy_lb + peak_charge_lb, book["bill"])
                    assert flow_lb == book["flow"]
                    bounds.append(
                        dict(mask=mask, flow_lb=flow_lb, tou_lb=energy_lb, demand_lb=peak_charge_lb)
                    )
                extra["attained_lower_bounds"] = bounds
                extra["all_signatures"] = rows
            if family == 7 and i == 3:
                b = witness(p, g, Schedule((10.0, 20.0)))
                _check_numbers(b, expected)
                extra["latest"] = b
            report[name] = {**record, **extra, "status": "PASS"}
    return report
