"""Independent, provenance-preserving preparation of v8 training instances."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

from geo_llm_scheduler.domain.models import ProblemInstance, Tariff
from geo_llm_scheduler.experiments.stress_v2.dev import build
from geo_llm_scheduler.io.validation import validate_problem

MASTER = {
    "train": "v8-neural-timing/train/20261130",
    "validation": "v8-neural-timing/validation/20261130",
}


def derive(*parts: object) -> int:
    """Derive an explicit 128-bit seed from a named namespace and coordinates."""
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:16], "big")


def independent_instance(
    split: str,
    family: int,
    jobs: int,
    index: int,
    attempt: int,
) -> tuple[ProblemInstance, dict[str, int]]:
    """Draw and augment one split-local base without consulting any evaluation data."""
    base = derive(MASTER[split], family, jobs, index, attempt)
    seeds = {name: derive(base, name) for name in ("task", "arrival", "physics", "skeletons")}
    p, _, _ = build(family, jobs, task_seed=seeds["task"], arrival_seed=seeds["arrival"])
    rng = random.Random(seeds["physics"])
    global_shift = rng.uniform(0, 640)
    offsets = {w: rng.uniform(-120, 120) for w in sorted({int(j.release // 900) for j in p.jobs})}
    augmented_jobs = tuple(
        replace(j, release=max(0.0, j.release + global_shift + offsets[int(j.release // 900)]))
        for j in p.jobs
    )
    regions = []
    for r in p.regions:
        source = r.tariffs
        edges = [0.0]
        for a, b in zip(source, source[1:]):
            edges.append(a.end + rng.uniform(-0.08, 0.08) * min(a.end - a.start, b.end - b.start))
        edges.append(source[-1].end)
        positive = [t.price for t in source if t.price > 0]
        center = math.exp(sum(math.log(x) for x in positive) / len(positive)) if positive else 1.0
        stretch = rng.uniform(0.87, 1.13)
        level = rng.uniform(0.9, 1.1)
        tariff = tuple(
            Tariff(
                edges[i],
                edges[i + 1],
                center * ((t.price / center) ** stretch) * level if t.price else 0.0,
            )
            for i, t in enumerate(source)
        )
        regions.append(
            replace(r, tariffs=tariff, demand_rate=r.demand_rate * rng.uniform(0.84, 1.18))
        )
    machines = tuple(
        replace(m, idle_kw=min(m.active_kw, m.idle_kw * rng.uniform(0.83, 1.17)))
        for m in p.instances
    )
    problem = replace(p, jobs=augmented_jobs, regions=tuple(regions), instances=machines)
    validate_problem(problem)
    return problem, seeds


def _digest(items: object) -> str:
    return hashlib.sha256(
        json.dumps(items, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def physical_fingerprint(raw: dict[str, Any], *, coarse: bool = False) -> str:
    """Canonical unit-normalized identity invariant to job, machine and region labels/order.

    The coarse signature is an explicitly binned near-template diagnostic.
    """
    units = raw.get("units", {})
    t = {"s": 1.0, "ms": 0.001, "h": 3600.0}[units.get("time", "s")]
    kw = {"kW": 1.0, "W": 0.001}[units.get("power", "kW")]

    def number(v: float, coarse_unit: float) -> float | int:
        x = float(v)
        return round(x / coarse_unit) if coarse else (x if x else 0.0)

    def stage(p):
        return (number(p["duration"] * t, 20), number(p["compute"], 0.05), number(p["vram"], 1))

    jobs = sorted(
        (
            number(j["release"] * t, 90),
            number(j.get("kv_delay", 0) * t, 20),
            stage(j["prefill"]),
            stage(j["decode"]),
        )
        for j in raw["jobs"]
    )
    regions = []
    for i, r in enumerate(raw["regions"]):
        tariffs = tuple(
            (number(a["start"] * t, 90), number(a["end"] * t, 90), number(a["price"], 0.10))
            for a in r["tariffs"]
        )
        machines = sorted(
            (
                number(m["vram"], 1),
                number(m["idle_kw"] * kw, 0.05),
                number(m["active_kw"] * kw, 0.05),
                tuple(sorted(set(m.get("phases", [0, 1])))),
            )
            for m in raw["instances"]
            if m["region"] == i
        )
        regions.append((number(r["demand_rate"], 0.1), tariffs, machines))
    power = raw.get("power_model", {"beta": 1.0, "kappa_prefill": 1.0, "kappa_decode": 0.25})
    beta = float(power["beta"])
    effective = (
        (beta, 0.0, 0.0)
        if beta == 1
        else (beta, float(power["kappa_prefill"]), float(power["kappa_decode"]))
    )
    return _digest((jobs, sorted(regions), effective))


def indexed_entries(root: Path, split: str) -> list[dict[str, Any]]:
    """Read the portable data index for only a declared split."""
    if split not in MASTER:
        raise ValueError("Unknown prepared split")
    if not (root / "train_index.json").is_file():
        raise ValueError("Prepared index missing. Finish and audit generation first.")
    return json.loads((root / "train_index.json").read_bytes())["splits"][split]
