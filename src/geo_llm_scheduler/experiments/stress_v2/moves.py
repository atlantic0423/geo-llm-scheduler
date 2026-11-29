"""Check a genuine edit of an existing power profile against independent full ledgers."""

from __future__ import annotations

import math

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.lsv2.billing import PowerProfile

from .ledger import witness


def reconcile(
    p: ProblemInstance, old: Genotype, before: Schedule, new: Genotype, after: Schedule
) -> dict:
    """Apply removals, insertions and a global horizon edit; compare every window."""
    source = witness(p, old, before)
    target = witness(p, new, after)
    profile = PowerProfile(p, old.ms, before.starts)
    if profile.horizon != target["horizon"]:
        profile = profile.with_horizon(target["horizon"])
    edits: dict[int, dict[int, tuple[float, float] | None]] = {}
    for o, (a, b) in enumerate(zip(old.ms, new.ms, strict=True)):
        if a == b and before.starts[o] == after.starts[o]:
            continue
        if a != b:
            edits.setdefault(a, {})[o] = None
        edits.setdefault(b, {})[o] = (after.starts[o], after.end(p, o))
    predicted = profile.bill() + profile.delta_for(edits)
    profile.apply(edits)
    errors = dict(
        flow=abs(
            sum(after.end(p, 2 * j + 1) - job.release for j, job in enumerate(p.jobs))
            - target["flow"]
        ),
        horizon=abs(profile.horizon - target["horizon"]),
        tou=abs(profile.tou - target["tou"]),
        predicted_bill=abs(predicted - target["bill"]),
    )
    for r, row in enumerate(profile.windows):
        errors[f"window_{r}"] = max(
            abs(a - b) for a, b in zip(row, target["windows"][r], strict=True)
        )
        errors[f"demand_{r}"] = abs(max(row) * p.regions[r].demand_rate - target["demand"][r])
    assert math.isclose(predicted, target["bill"], rel_tol=1e-9, abs_tol=1e-9)
    assert max(errors.values()) < 1e-8, errors
    return dict(before=source, after=target, edits=edits, max_abs_errors=errors)
