"""Score P0a's fixed historical boxes and separately report common-start sensitivity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import random
import statistics
from pathlib import Path
from typing import Any

from audit_p0a_5seed_baseline import audit, front_changes
from dispatch_p0a_5seed_baseline import Job
from run_p0a_5seed_baseline import (
    BREADTH,
    CASES,
    GS4,
    HALF,
    PREFIX,
    RATIOS,
    case_dir,
    certify,
    load_instance,
    physical,
    read,
    reference_caps,
    save,
)

from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain, initial_skeletons
from geo_llm_scheduler.utils.numeric import TOL

FRACTIONS = (0.20, 0.50, 0.70, 0.80, 0.95, 1.00)
Point = tuple[float, float]


def fixed_initial_frame(data: Path, case: str) -> dict[str, Any]:
    """Create the single deterministic external calibration box for this case."""
    problem = load_instance(data / "dev_30" / f"{case}.json")
    engine = BatchEngine(problem)
    domain = SpatialDomain(problem)
    key = int.from_bytes(hashlib.sha256(f"P0a/{case}/calibrate/52000".encode()).digest(), "big")
    seeds = initial_skeletons(domain, engine, random.Random(key), lambda: None, lambda: None)
    rows = []
    for entry in itertools.islice(seeds, 16):
        group = engine.build_witnesses(entry.ms)
        if group.fastest is None:
            raise ValueError(f"{case}: deterministic starting witness is infeasible")
        point = group.fastest
        batch = {
            "starts": [point["starts"]],
            "commit_orders": [point["order"]],
            "feasible": [True],
            "fell_back": [False],
        }
        candidate = engine.certify_row(group, batch, 0, diagnostics=False)
        if not candidate.evaluation.feasible:
            raise ValueError(f"{case}: deterministic starting witness failed exact validation")
        rows.append(physical(candidate))
    if not rows:
        raise ValueError(f"{case}: empty deterministic starting frame")
    certify(problem, rows)
    ideal = [min(row[k] for row in rows) for k in ("flow", "bill")]
    span = [(max(row[k] for row in rows) - v) or 1.0 for k, v in zip(("flow", "bill"), ideal)]
    return {
        "ideal": ideal,
        "span": span,
        "reference": [1.1, 1.1],
        "caps": {str(r): ideal[0] * r for r in RATIOS},
        "initial_archive": rows,
    }


def calibrate(data: Path, out: Path) -> None:
    """Freeze and preserve common-start boxes before the campaign runs."""
    save(out / "INITIAL_REFERENCE.json", {case: fixed_initial_frame(data, case) for case in CASES})


def score(front: set[Point], frame: dict[str, Any]) -> tuple[float, int]:
    """Measure HV in the immutable box with negative coordinates preserved."""
    il, ib = frame["ideal"]
    sl, sb = frame["span"]
    ref = tuple(frame["reference"])
    normalized = [((f - il) / sl, (b - ib) / sb) for f, b in front]
    positive = [p for p in normalized if p[0] < ref[0] and p[1] < ref[1]]
    return hypervolume(positive, (ref[0], ref[1])), len(normalized) - len(positive)


def row_metrics(
    history: list[tuple[float, int, set[Point]]],
    budget: float,
    frame: dict[str, Any],
    caps: dict[float, float],
    archive: list[dict[str, Any]],
) -> dict[str, Any]:
    """Report exact checkpoint HV, anytime area, tight caps and physical bill details."""
    hv_result: dict[str, Any] = {}
    for ratio in FRACTIONS:
        wall = budget * ratio
        current = next(((n, p) for t, n, p in reversed(history) if t < wall), (0, set()))
        volume, oob = score(current[1], frame)
        hv_result[f"hv_{ratio:g}"] = volume
        hv_result[f"oob_{ratio:g}"] = oob
        hv_result[f"exact_at_front_{ratio:g}"] = current[0]
    prev, hv, area = 0.0, 0.0, 0.0
    for wall, _, points in history:
        area += hv * (wall - prev)
        hv = score(points, frame)[0]
        prev = wall
    hv_result["anytime_hv_integral"] = area + hv * (budget - prev)
    hv_result["anytime_hv_mean"] = hv_result["anytime_hv_integral"] / budget
    hv_result["fastest_flow"] = min((p["flow"] for p in archive), default=None)
    hv_result["minimum_bill"] = min((p["bill"] for p in archive), default=None)
    for ratio, cap in caps.items():
        candidate = min(
            (row for row in archive if row["flow"] <= cap + TOL.time),
            key=lambda row: (row["bill"], row["flow"]),
            default=None,
        )
        prefix = f"cap_{ratio:g}"
        hv_result[prefix + "_limit_s"] = cap
        for name in ("bill", "flow", "tou", "demand"):
            hv_result[f"{prefix}_{name}"] = candidate[name] if candidate else None
    return hv_result


def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
    """Write readable rows with the union of fields in deterministic order."""
    fields = list(dict.fromkeys(k for row in data for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def summarize(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pair in each case/seed and aggregate seed differences within cases and families."""
    keyed = {(r["frame"], r["case"], r["seed"], r["arm"]): r for r in rows}
    paired = []
    report = {}
    for frame in ("historical", "common_initial"):
        for a, b in ((HALF, GS4), (BREADTH, GS4), (BREADTH, HALF)):
            group = []
            for row in rows:
                if (row["frame"], row["arm"]) != (frame, a):
                    continue
                case, seed = row["case"], row["seed"]
                control = keyed[frame, case, seed, b]
                av, bv = row["cap_1.05_bill"], control["cap_1.05_bill"]
                record = {
                    "frame": frame,
                    "case": case,
                    "seed": seed,
                    "candidate": a,
                    "control": b,
                    "hv_delta": row["hv_1"] - control["hv_1"],
                    "mean_hv_delta": row["anytime_hv_mean"] - control["anytime_hv_mean"],
                    "tight_bill_delta": av - bv if av is not None and bv is not None else None,
                    "candidate_tight_missing": av is None,
                    "control_tight_missing": bv is None,
                }
                group.append(record)
                paired.append(record)
            cases = {
                case: statistics.mean(r["hv_delta"] for r in group if r["case"] == case)
                for case in CASES
                if any(r["case"] == case for r in group)
            }
            families = {
                family: statistics.mean(v for case, v in cases.items() if case.startswith(family))
                for family in sorted({case[:3] for case in cases})
            }
            points = [row["hv_delta"] for row in group]
            family_values = list(families.values())
            rng = random.Random(52000)
            samples = sorted(
                statistics.mean(rng.choices(family_values, k=len(family_values)))
                for _ in range(10000)
            )
            report[f"{frame}/{a}/{b}"] = {
                "cases": cases,
                "families": families,
                "equal_family_mean": statistics.mean(family_values),
                "family_bootstrap_95": [samples[250], samples[9749]],
                "leave_one_family_out": {
                    k: statistics.mean(v for other, v in families.items() if other != k)
                    for k in families
                },
                "paired_median": statistics.median(points),
                "wins": sum(v > 1e-9 for v in points),
                "losses": sum(v < -1e-9 for v in points),
                "ties": sum(abs(v) <= 1e-9 for v in points),
                "tight_missing_candidate": sum(r["candidate_tight_missing"] for r in group),
                "tight_missing_control": sum(r["control_tight_missing"] for r in group),
            }
    return paired, report


def report(data: Path, out: Path) -> None:
    """Write terminal/checkpoint metrics and the matched-pair analysis."""
    audit(data, out)
    initialization = read(out / "INITIAL_REFERENCE.json")
    history = read(data / "DEV30_RESULTS.json")["cases"]
    caps = reference_caps(data / "DEV30_FLOW_CAPS.csv")
    scored = []
    for raw in read(out / "MATRIX.json")["jobs"]:
        job = Job(**raw)
        if job.kind == PREFIX:
            continue
        path = case_dir(out, *job.key)
        record = read(path / "result.json.gz")
        events = []
        if "snapshot_sha256" in record:
            prefix = read(case_dir(out, job.case, job.seed, PREFIX) / "prefix.json.gz")
            events = front_changes(prefix["history"], job.budget * 0.95)
        events += front_changes(record["history"], job.budget, job.budget * 0.95 if events else 0)
        for label, frame, cap_set in (
            ("historical", history[job.case]["physical_reference"], caps[job.case]),
            (
                "common_initial",
                initialization[job.case],
                {float(k): v for k, v in initialization[job.case]["caps"].items()},
            ),
        ):
            scored.append(
                dict(
                    frame=label,
                    case=job.case,
                    seed=job.seed,
                    arm=job.kind,
                    budget_s=job.budget,
                    scoring_exact=record["scoring_exact"],
                    scoring_status=record["scoring_status"],
                )
                | read(path / "timing.json")
                | read(path / "resources.json")
                | row_metrics(events, job.budget, frame, cap_set, record["archive"])
            )
    paired, summary = summarize(scored)
    write_csv(out / "SCORED_ARMS.csv", scored)
    write_csv(out / "PAIRED.csv", paired)
    save(out / "REPORT.json", summary)


def main() -> None:
    """Freeze deterministic frames or report a completed and recovered campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "report"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "calibrate":
        calibrate(args.data, args.out)
    else:
        report(args.data, args.out)


if __name__ == "__main__":
    main()
