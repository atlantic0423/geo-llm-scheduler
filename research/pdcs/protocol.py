"""Shared digest, fixed-frame HV, and capacity-weighted campaign placement."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from typing import Any

LEGACY_ARMS = ("base", "random_block", "coalition_nodual", "pdcs_full")
ARMS = ("base", "early_lp_only", "early_lp_coalition_nodual", "pdcs_full")
CAMPAIGN_VERSION = 5
COMMON_CAPS = (1.05, 1.10, 1.25, 1.50, 2.00)


def canonical(value: Any) -> bytes:
    """Use one deterministic encoding across manifests and archived runs."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    """Return a deterministic content digest."""
    return sha256(canonical(value)).hexdigest()


def physical_id(ms: Any, starts: Any) -> str:
    """Identify a physical schedule independently of equivalent OS encodings."""
    return digest((ms, starts))


def hv(points: Any, low: Any, span: Any, ref: Any) -> float:
    """Measure covered area in an immutable affine frame."""
    xref, ybest = ref
    area = 0.
    for x, y in sorted({((x-low[0])/span[0], (y-low[1])/span[1]) for x, y in points}):
        if x < xref and y < ybest:
            area += (xref-x)*(ybest-y)
            ybest = y
    return area


def run_key(config: dict) -> tuple[str, str, int, str]:
    """Return the on-disk run identity."""
    return config["case"], config["regime"], config["seed"], config["arm"]


def lane_for(loads: list[float]) -> int:
    """Choose the least loaded worker, breaking ties by lane order."""
    return min(range(len(loads)), key=loads.__getitem__)


def shard_plan(matrix: list[dict], capacities: list[int]) -> dict:
    """Place each four-arm group together while simulating weighted LPT lanes."""
    if len(capacities) < 2 or any(type(x) is not int or x <= 0 for x in capacities):
        raise ValueError("Provide at least two positive per-shard worker counts")
    if not matrix or len({run_key(c) for c in matrix}) != len(matrix):
        raise ValueError("Expected a nonempty matrix of unique runs")
    groups = defaultdict(list)
    for config in matrix:
        groups[run_key(config)[:3]].append(config)
    versions = {c.get("version", CAMPAIGN_VERSION) for c in matrix}
    if len(versions) != 1 or not versions <= {3, 4, CAMPAIGN_VERSION}:
        raise ValueError("Mixed or unsupported campaign protocols")
    arms = LEGACY_ARMS if versions == {3} else ARMS
    for rows in groups.values():
        if {c["arm"] for c in rows} != set(arms) or len(rows) != len(arms):
            raise ValueError("Each indivisible pair group must contain exactly four arms")
        if any({k:v for k,v in row.items() if k != "arm"}
               != {k:v for k,v in rows[0].items() if k != "arm"} for row in rows):
            raise ValueError("Four-arm group has inconsistent configuration")
    if len({c["source_sha256"] for c in matrix}) != 1:
        raise ValueError("Mixed source identities")
    ordered = sorted(groups, key=lambda k: (-groups[k][0]["budget_s"], k))
    loads = [[0.] * n for n in capacities]
    indexes = {}
    for key in ordered:
        group = groups[key]
        work = group[0]["budget_s"]
        trial = []
        for current in loads:
            simulated = current.copy()
            for _ in group:
                simulated[lane_for(simulated)] += work
            trial.append(simulated)
        pick = min(range(len(loads)), key=lambda i: (
            max(trial[i]), sum(trial[i])/capacities[i], sum(trial[i]), i))
        indexes[key] = pick
        loads[pick] = trial[pick]
    # Dispatch order must mirror the simulated queues.
    shards = [[cfg for key in ordered if indexes[key] == i for cfg in groups[key]]
              for i in range(len(capacities))]
    payload = dict(version=1, source_sha256=matrix[0]["source_sha256"],
                   capacities=capacities, matrix=[cfg for key in ordered for cfg in groups[key]],
                   shards=shards, worker_budget_s=loads, eta_s=max(map(max, loads)))
    return {"plan": payload, "sha256": digest(payload)}


def checked_plan(doc: dict) -> dict:
    """Reject a tampered, incomplete, duplicated, or inconsistently placed plan."""
    plan = doc["plan"]
    if doc != shard_plan(plan["matrix"], plan["capacities"]):
        raise ValueError("Invalid global shard plan digest or assignment")
    return plan

