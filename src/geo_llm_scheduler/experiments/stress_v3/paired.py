"""Paired inputs with declared field edits and reproducible physical checks."""

from __future__ import annotations

import json
from dataclasses import replace
from math import isclose
from pathlib import Path
from typing import Any

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Region, Schedule, Tariff
from geo_llm_scheduler.io.loaders import load_instance, save_instance
from geo_llm_scheduler.scheduling.ssgs import decode

from ..stress_v2.anti_toy import inspect_input
from ..stress_v2.audit import features
from ..stress_v2.dev import Plan, build
from ..stress_v2.ledger import W, digest, witness
from ..stress_v2.moves import reconcile
from .blind import derive

PAIR_SEED = b"v8/paired/20261129/604523"
DOMAINS = {
    1: {("instances", "phases")},
    2: {("jobs", "release")},
    3: {("regions", "demand_rate")},
    4: {("instances", "idle_kw")},
    5: {("regions", "tariffs", "price")},
    6: {("jobs", "release")},
    7: {("instances", "vram")},
    8: {("instances", "idle_kw"), ("instances", "active_kw")},
    9: {("instances", "idle_kw"), ("instances", "active_kw")},
}


def compare(a: Any, b: Any, path: tuple[str, ...] = ()) -> list[dict]:
    """Compare two serialized inputs, including exact edit paths and old/new values."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in compare(a[k], b[k], (*path, k))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in compare(x, y, (*path, str(i)))
        ]
    return [] if a == b else [dict(path=list(path), A=a, B=b)]


def reference(p: ProblemInstance, *, split: bool = False) -> Plan:
    """Construct a deterministic nearest-release legal witness, using round-robin regions."""
    paths: list[int] = []
    order = sorted(range(len(p.jobs)), key=lambda i: (p.jobs[i].release, i))
    for i in range(len(p.jobs)):
        r = i % len(p.regions)
        a, b = p.eligible(2 * i, r), p.eligible(2 * i + 1, r)
        colocated = sorted(set(a) & set(b))
        choices = (
            [(x, x) for x in colocated]
            if colocated and not split
            else [(u, v) for u in a for v in b]
        )
        paths.extend(choices[(i // len(p.regions)) % len(choices)])
    g = Genotype(tuple(paths), tuple(i for i in order for _ in (0, 1)))
    return g, decode(p, g)


def _peak(p: ProblemInstance) -> tuple[ProblemInstance, ProblemInstance, Plan, Plan, dict]:
    # All 12 jobs in each of two predeclared waves run in complementary pairs.
    # They fill two 900-second machine slots in region 0 exactly. Reserve other
    # regions for all remaining jobs and hold their schedules fixed.
    jobs = list(p.jobs)
    for i in range(24):
        # Pair order alternates in the F5 recipe. Copy the first six
        # 300-second slots cyclically, preserving names and KV.
        j = p.jobs[i % 12]
        jobs[i] = replace(j, name=p.jobs[i].name, release=0)
    for i in range(24, 100):
        jobs[i] = replace(jobs[i], release=2 * W)
    a = replace(p, jobs=tuple(jobs))
    b = replace(
        a, jobs=tuple(replace(j, release=W) if 12 <= i < 24 else j for i, j in enumerate(jobs))
    )

    def layout(problem: ProblemInstance) -> Plan:
        machines: list[int] = []
        times: list[float] = []
        clocks = [2.0 * W] * len(p.instances)
        for i, j in enumerate(problem.jobs):
            if i < 24:
                m = i // 12 * 2 + (i % 12) // 6
                start = j.release + (i % 6 // 2) * 300
            else:
                m = 4 + ((i - 24) // 2) % (len(p.instances) - 4)
                start = clocks[m]
                if i % 2:
                    clocks[m] = start + j.prefill.duration + j.decode.duration
            machines.extend((m, m))
            times.extend((start, start + j.prefill.duration))
        return Genotype(tuple(machines), tuple(i for i in range(100) for _ in (0, 1))), Schedule(
            tuple(times)
        )

    pa, pb = layout(a), layout(b)
    wa, wb = witness(a, *pa), witness(b, *pb)
    # Same horizon/area. Window 0 loses precisely the area gained in window 1.
    assert wa["horizon"] == wb["horizon"]
    x, y = wa["windows"][0], wb["windows"][0]
    assert isclose(sum(x), sum(y)) and isclose(y[0], y[1]) and x[0] > y[0]
    assert x[0] > max(x[1:]) and y[0] > max(y[2:])
    return (
        a,
        b,
        pa,
        pb,
        dict(release_ids=[j.name for j in b.jobs[12:24]], target_area=sum(y), moving_seconds=W),
    )


def paired_problem(
    topic: int, rep: int
) -> tuple[ProblemInstance, ProblemInstance, Plan, Plan, dict, dict]:
    """Build one paired experiment and its fixed physical witnesses."""
    seed = derive(PAIR_SEED, topic, rep, "tasks")
    p, plans, params = build(6 if topic == 3 else 8 if topic in (4, 6) else 5, 100, task_seed=seed)
    a = b = p
    facts: dict = {}
    explicit: tuple[Plan, Plan] | None = None
    if topic == 1:
        roles = tuple(
            replace(m, phases=(0,) if i % 2 == 0 else (1,)) for i, m in enumerate(a.instances)
        )
        a = replace(
            a, instances=tuple(m if m.region < 2 else roles[i] for i, m in enumerate(a.instances))
        )
        b = replace(a, instances=roles)
    elif topic == 2:
        regions = [
            replace(m, region=0 if i < 4 else 1 + (i - 4) // 2) for i, m in enumerate(p.instances)
        ]
        p = replace(p, instances=tuple(regions), regions=p.regions[:3])
        a, b, pa, pb, facts = _peak(p)
        explicit = (pa, pb)
    elif topic == 3:
        cross = params["lambda_star"]

        def rate(value: float) -> ProblemInstance:
            return replace(p, regions=(replace(p.regions[0], demand_rate=value), *p.regions[1:]))

        a, b = rate(0.5 * cross), rate(2 * cross)
        explicit = (plans["concentrated"], plans["concentrated"])
        changes = [
            witness(x, *plans["split"])["bill"] - witness(x, *plans["concentrated"])["bill"]
            for x in (a, b)
        ]
        assert changes[0] > 0 > changes[1]
        facts = dict(lambda_star=cross, delta_bill_split_minus_concentrated=changes)
    elif topic == 4:
        a = replace(p, instances=tuple(replace(m, idle_kw=0.03 * m.active_kw) for m in p.instances))
        b = replace(a, instances=tuple(replace(m, idle_kw=0.60 * m.active_kw) for m in a.instances))
    elif topic == 5:

        def prices(problem: ProblemInstance, rising: bool) -> ProblemInstance:
            regions = []
            for i, r in enumerate(problem.regions):
                cut = 480 + 45 * i
                lo, hi, tail = (0.12 * (1 + i * 0.1), 1.8 * (1 + i * 0.1), 0.8 * (1 + i * 0.1))
                x, y = (lo, hi) if rising else (hi, lo)
                regions.append(
                    replace(
                        r,
                        tariffs=(
                            Tariff(0, cut, x),
                            Tariff(cut, 2 * cut, y),
                            Tariff(2 * cut, r.tariffs[-1].end, tail),
                        ),
                    )
                )
            return replace(problem, regions=tuple(regions))

        a, b = prices(p, True), prices(p, False)

        def energy(region: Region) -> float:
            return sum((t.end - t.start) * t.price for t in region.tariffs)

        assert all(
            isclose(energy(x), energy(y), rel_tol=1e-13)
            for x, y in zip(a.regions, b.regions, strict=True)
        )
        facts["weighted_price_integrals"] = [energy(r) for r in a.regions]
    elif topic == 6:
        late = plans["compact"][1].horizon(p) + 4 * W
        b = replace(a, jobs=(*a.jobs[:-1], replace(a.jobs[-1], release=late)))
        facts = dict(anchor=a.jobs[-1].name, late_release=late)
    elif topic == 7:
        b = replace(
            a,
            instances=tuple(
                replace(m, vram=8 if i % 2 == 0 else 24) for i, m in enumerate(a.instances)
            ),
        )
        assert sum(m.vram for m in a.instances) == sum(m.vram for m in b.instances)
    elif topic == 8:
        b = replace(
            a,
            instances=tuple(
                replace(
                    m,
                    idle_kw=m.idle_kw * (0.7 if i % 2 == 0 else 1.3),
                    active_kw=m.active_kw * (0.7 if i % 2 == 0 else 1.3),
                )
                for i, m in enumerate(a.instances)
            ),
        )
        facts["regional_power_conservation"] = True
        for r in range(len(a.regions)):
            for field in ("idle_kw", "active_kw"):
                assert isclose(
                    sum(getattr(m, field) for m in a.instances if m.region == r),
                    sum(getattr(m, field) for m in b.instances if m.region == r),
                )
    elif topic == 9:
        eta = (0.82, 0.94, 1.06, 1.18)
        b = replace(
            p,
            instances=tuple(
                replace(m, idle_kw=m.idle_kw * eta[m.region], active_kw=m.active_kw * eta[m.region])
                for m in p.instances
            ),
        )
        assert all(
            isclose(
                sum(getattr(m, k) for m in a.instances), sum(getattr(m, k) for m in b.instances)
            )
            for k in ("idle_kw", "active_kw")
        )
        facts["eta"] = eta
    else:
        raise ValueError("Pair topic must be 1..9")
    pa, pb = explicit if explicit else (reference(a), reference(b))
    facts["topic"] = topic
    facts["base_seed"] = seed
    if topic in (1, 2, 4, 5, 7, 8, 9):
        # F5's input geometry is retained, but pair audits only require its physical
        # G4 bounds, independent of the F5 named schedule contrast.
        params = {**params, "family": 2}
    return a, b, pa, pb, params, facts


def generate(root: Path) -> tuple[dict[str, str], list[dict], list[Path]]:
    """Write 36 paired inputs and return exact diffs and initialization targets."""
    folder = root / "paired_36"
    folder.mkdir()
    files = {}
    audits = []
    init = []
    for topic in range(1, 10):
        for rep in (1, 2):
            a, b, pa, pb, params, facts = paired_problem(topic, rep)
            stem = f"P{topic:02d}_100_{rep}"
            paths = [folder / f"{stem}_{side}.json" for side in "AB"]
            for path, p in zip(paths, (a, b), strict=True):
                save_instance(p, path)
                files[path.relative_to(root).as_posix()] = digest(path)
            a, b = map(load_instance, paths)
            wa, wb = witness(a, *pa), witness(b, *pb)
            row = inspect_input(a, params, wa, {})
            if topic == 3:
                # The F06 reference already carries its physical 50% overlap.
                assert row["checks"]["concurrency"]
            assert row["status"] == "PASS", (stem, row["checks"])
            changes = compare(*(json.loads(x.read_bytes()) for x in paths))
            fields = {tuple(x for x in c["path"] if not x.isdigit()) for c in changes}
            assert fields == DOMAINS[topic], (stem, fields)
            elig = []
            for op in range(a.operation_count):
                old, new = a.eligible(op), b.eligible(op)
                if old != new:
                    elig.append(dict(op=op, A=old, B=new))
            metrics = features(b, params, wb)
            extras = {}
            if topic >= 7:
                init.extend(paths)
                g, s = pb
                last = max(range(1, b.operation_count, 2), key=lambda o: s.end(b, o))
                shifted = list(s.starts)
                shifted[last] += 1
                extras["incremental_horizon"] = reconcile(b, g, s, g, Schedule(tuple(shifted)))[
                    "max_abs_errors"
                ]
                i = last // 2
                region = (b.instances[g.ms[last]].region + 1) % len(b.regions)
                choices = set(b.eligible(2 * i, region)) & set(b.eligible(last, region))
                dest = min(choices)
                assigned = list(g.ms)
                assigned[2 * i : last + 1] = [dest, dest]
                start = b.jobs[i].release if b.jobs[i].release > s.horizon(b) else s.horizon(b)
                shifted[2 * i : last + 1] = [start, start + b.jobs[i].prefill.duration]
                moved = Genotype(tuple(assigned), g.os)
                extras["incremental_route"] = reconcile(b, g, s, moved, Schedule(tuple(shifted)))[
                    "max_abs_errors"
                ]
            audits.append(
                dict(
                    id=stem,
                    application_scope="implementation extension" if topic >= 7 else "v8",
                    changes=changes,
                    common_seed=facts["base_seed"],
                    facts=facts,
                    eligibility_changes=elig,
                    baseline_G4=row,
                    side_B_path_limits=metrics["limits_actual"],
                    reference_A=wa,
                    reference_B=wb,
                    **extras,
                )
            )
    return files, audits, init
