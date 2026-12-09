"""Independent event sweep for constructive witnesses and physical accounting."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.lsv2.billing import PowerProfile

W = 900
ATOL = 1e-9


def dump(path: Path, data: object) -> None:
    """Write a JSON receipt atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(path)


def digest(path: Path) -> str:
    """Return SHA256 over the unmodified file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same(x: float, y: float) -> bool:
    return math.isclose(x, y, abs_tol=ATOL, rel_tol=ATOL)


def ledger(p: ProblemInstance, ms: Sequence[int], starts: Sequence[float]) -> dict:
    """Check a physical schedule independently of the project resource and billing engines."""
    ops = [profile for j in p.jobs for profile in (j.prefill, j.decode)]
    assert len(ms) == len(starts) == len(ops)
    ends = [a + pr.duration for a, pr in zip(starts, ops, strict=True)]
    end = max(ends[1::2], default=0.0)
    events: dict[float, list[tuple[int, int]]] = {0: [], end: []}
    for o, (m, a, b) in enumerate(zip(ms, starts, ends, strict=True)):
        s = p.instances[m]
        assert o % 2 in s.phases and ops[o].vram <= s.vram and ops[o].compute <= 1
        events.setdefault(a, []).append((1, o))
        events.setdefault(b, []).append((-1, o))
    for i, j in enumerate(p.jobs):
        a, b = ms[2 * i : 2 * i + 2]
        assert p.instances[a].region == p.instances[b].region
        assert (
            starts[2 * i] >= j.release and starts[2 * i + 1] >= ends[2 * i] + (a != b) * j.kv_delay
        )
    for region in p.regions:
        assert region.tariffs[-1].end >= end
        for t in region.tariffs:
            if 0 < t.start < end:
                events.setdefault(t.start, [])
    for x in range(W, math.ceil(end), W):
        events.setdefault(float(x), [])
    active: list[set[int]] = [set() for _ in p.instances]
    windows = [[0.0] * math.ceil(end / W) for _ in p.regions]
    tou = [0.0] * len(p.regions)
    segments: list[list[list[float]]] = [[] for _ in p.regions]
    times = sorted(events)
    for a, b in zip(times, times[1:]):
        for sign, o in sorted(events[a]):
            if sign < 0:
                active[ms[o]].remove(o)
            else:
                active[ms[o]].add(o)
        kw = [0.0] * len(p.regions)
        for machine, running in zip(p.instances, active, strict=True):
            c = math.fsum(ops[o].compute for o in running)
            v = math.fsum(ops[o].vram for o in running)
            assert (c <= 1 or _same(c, 1)) and (v <= machine.vram or _same(v, machine.vram))
            kw[machine.region] += machine.active_kw if running else machine.idle_kw
        for r, power in enumerate(kw):
            price = next(t.price for t in p.regions[r].tariffs if t.start <= a < t.end)
            tou[r] += power * (b - a) * price / 3600
            windows[r][int(a // W)] += power * (b - a) / W
            seq = segments[r]
            if seq and seq[-1][2] == power:
                seq[-1][1] = b
            else:
                seq.append([a, b, power])
    demand = [
        reg.demand_rate * max(row, default=0) for reg, row in zip(p.regions, windows, strict=True)
    ]
    return dict(
        horizon=end,
        flow=sum(c - j.release for c, j in zip(ends[1::2], p.jobs, strict=True)),
        tou=sum(tou),
        regional_tou=tou,
        demand=demand,
        windows=windows,
        power_segments=segments,
        bill=sum(tou) + sum(demand),
    )


def witness(p: ProblemInstance, g: Genotype, s: Schedule) -> dict:
    """Cross-check every physical scalar and window, including the incremental ledger."""
    book = ledger(p, g.ms, s.starts)
    e = evaluate(p, g, s)
    assert e.feasible, e.violations
    fast = PowerProfile(p, g.ms, s.starts)
    errors = {}

    def check(key: str, a: Sequence[float], b: Sequence[float]) -> None:
        values = [abs(x - y) for x, y in zip(a, b, strict=True)]
        assert all(_same(x, y) for x, y in zip(a, b, strict=True)), (key, values)
        errors[key] = max(values, default=0.0)

    check("flow", [book["flow"]], [e.flow])
    check("tou", [book["tou"]], [e.tou])
    check("demand", book["demand"], e.demand)
    check("horizon", [book["horizon"]], [s.horizon(p)])
    check("fast_horizon", [fast.horizon], [book["horizon"]])
    check("fast_tou", [fast.tou], [e.tou])
    for r, values in enumerate(e.windows):
        check(f"window_{r}", book["windows"][r], values)
        fw = fast.window_values({}, r)
        check(f"fast_window_{r}", fw, values)
        check(f"fast_demand_{r}", [p.regions[r].demand_rate * max(fw, default=0)], [e.demand[r]])
    return dict(genotype=asdict(g), starts=s.starts, **book, max_abs_errors=errors)


def candidate(p: ProblemInstance, g: Genotype, s: Schedule) -> Candidate:
    """Wrap an explicit feasible timing for a diagnostic operator call."""
    e = evaluate(p, g, s)
    assert e.feasible
    return Candidate(g, s, e, "physical_witness")
