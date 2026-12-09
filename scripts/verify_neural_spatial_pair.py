"""Independently verify a Step 3 pair and score it on a fixed common reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from run_neural_spatial import dev_instance_spec, instance_spec

from geo_llm_scheduler.archive.pareto import dominates
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, local_front
from geo_llm_scheduler.utils.numeric import TOL, close, identity


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _envelope(points: list[Point], frame: Frame) -> float:
    coords = [frame.project(p) for p in points]
    bounded = [p for p in coords if all(x <= q for x, q in zip(p, frame.reference, strict=True))]
    return hypervolume(bounded, frame.reference)


def _load(folder: Path) -> dict[str, Any]:
    p = folder / "result.json"
    r = json.loads(p.read_bytes())
    stat = json.loads((folder / "status.json").read_bytes())
    assert stat["state"] == r["state"] == "complete"
    assert stat["result_sha256"] == _sha(p)
    assert r["stop"] == "budget"
    if r.get("terminal_enabled"):
        assert r["terminal"] is not None
        assert r["elapsed_s"] >= r["terminal"]["finished_s"] >= 0.95 * r["budget_s"]
    else:
        assert r["elapsed_s"] >= r["budget_s"]
    assert len(r["initialization"]) == len(r["library"]) == 16
    return r


def _problem(data: Path, cfg: dict[str, Any]) -> ProblemInstance:
    if cfg.get("dev_case"):
        path, entry = dev_instance_spec(data, cfg["index_sha256"], cfg["jobs"], cfg["dev_case"])
    else:
        path, entry = instance_spec(data, cfg["index_sha256"], cfg["jobs"], cfg["case_index"])
    assert entry["sha256"] == cfg["input_sha256"]
    return load_instance(path)


def _exact_archive(
    problem: ProblemInstance, rows: list[dict[str, Any]]
) -> tuple[list[Candidate], dict[str, float]]:
    candidates: list[Candidate] = []
    error = dict.fromkeys(("flow", "bill", "tou", "demand"), 0.0)
    os = tuple(i for i in range(len(problem.jobs)) for _ in range(2))
    for row in rows:
        g = Genotype(tuple(row["ms"]), os)
        s = Schedule(tuple(row["starts"]))
        actual = evaluate(problem, g, s)
        assert actual.feasible, actual.violations
        for field, atol in (
            ("flow", TOL.time),
            ("bill", TOL.cost),
            ("tou", TOL.cost),
        ):
            value = getattr(actual, field)
            error[field] = max(error[field], abs(value - row[field]))
            assert close(value, row[field], atol), (field, value, row[field])
        for region, (value, recorded) in enumerate(zip(actual.demand, row["demand"], strict=True)):
            error["demand"] = max(error["demand"], abs(value - recorded))
            assert close(value, recorded, TOL.cost), ("demand", region, value, recorded)
        candidates.append(Candidate(g, s, actual, row["origin"]))
    assert candidates
    assert len({identity(c) for c in candidates}) == len(candidates)
    assert not any(
        dominates(a, b)
        for i, a in enumerate(candidates)
        for j, b in enumerate(candidates)
        if i != j
    )
    return candidates, error


def _score(
    data: Path, result: dict[str, Any], frame: Frame, initial_flow_floor: float
) -> dict[str, Any]:
    problem = _problem(data, result["manifest"])
    candidates, error = _exact_archive(problem, result["archive"])
    measured = [c.evaluation.objectives for c in candidates]
    latest = [tuple(x) for x in result["history"][-1]["front"]]
    assert local_front(measured) == tuple(latest)
    elapsed = last = area = 0.0
    for h in result["history"]:
        time = h["elapsed_s"]
        assert elapsed <= time < result["budget_s"]
        hv = _envelope([tuple(p) for p in h["front"]], frame)
        assert hv >= last - 1e-9, ("Archive time series lost HV", hv, last)
        area += (time - elapsed) * last
        elapsed, last = time, hv
    area += (result["budget_s"] - elapsed) * last
    assert math.isclose(last, _envelope(measured, frame), rel_tol=1e-9, abs_tol=1e-12)
    m = result["counts"]
    n = m["evaluated_skeletons"]
    assert m["archive_attempts_est"] == n
    assert m.get("archive_attempts_rule", 0) == (
        0 if result["arm"] in ("est", "selective_k4") else 19 * n
    )
    assert m.get("archive_attempts_learned", 0) == (
        7 * n if result["arm"] == "hybrid_archive" else 0
    )
    terminal = (result.get("terminal") or {}).get("counts", {})
    assert result["archive_totals"]["attempts"] == m["committed_slots"] + terminal.get(
        "archive_attempts", 0
    )
    assert (
        sum(m.get(f"archive_attempts_{name}", 0) for name in ("est", "rule", "learned", "k4"))
        == m["committed_slots"]
    )
    return {
        "arm": result["arm"],
        "elapsed_s": result["elapsed_s"],
        "initialization_s": result["initialization_s"],
        "evaluated_skeletons": n,
        "committed_slots": m["committed_slots"],
        "exact_audits": m["python_exact_checks"]
        + m["bill4_exact_trials"]
        + terminal.get("exact_checks", 0),
        "archive_size": len(candidates),
        "learned_in_final_archive": sum(x.origin == "learned" for x in candidates),
        "final_hv": last,
        "hv_auc_per_second": area / result["budget_s"],
        "best_flow_s": min(x[0] for x in measured),
        "best_bill_cny": min(y for _, y in measured),
        "bill_at_common_flow_cap_cny": min(
            y for x, y in measured if x <= initial_flow_floor + TOL.time
        ),
        "archive_exact_max_abs_error": error,
    }


def verify_pair(data: Path, rule_dir: Path, hybrid_dir: Path) -> dict[str, Any]:
    """Exact-check both archives, shared parent traces, accounting, and pair metrics."""
    left, right = _load(rule_dir), _load(hybrid_dir)
    assert not left.get("terminal_enabled") and not right.get("terminal_enabled")
    assert left["arm"] == "rule" and right["arm"] == "hybrid_archive"
    assert left["budget_s"] == right["budget_s"] and left["seed"] == right["seed"]
    assert left["initialization"] == right["initialization"]
    assert left["initial_frame"] == right["initial_frame"]
    for k in (
        "jobs",
        "case_index",
        "instance",
        "input_sha256",
        "index_sha256",
        "source_commit",
        "native_sha256",
    ):
        assert left["manifest"][k] == right["manifest"][k]
    traces = [
        [t for t in r["proposal_trace"] if t["outcome"] != "unfinished"] for r in (left, right)
    ]
    shared = min(len(t) for t in traces)
    assert shared > 0 and traces[0][:shared] == traces[1][:shared]
    # The common scoring frame is declared independently of online selection.
    # It is fitted once to the union of the pair's final physical fronts.
    axes = [(c["flow"], c["bill"]) for r in (left, right) for c in r["archive"]]
    frame = Frame.fit(axes)
    init_flow = min(x for row in left["initialization"] for x, _ in row["rule_points"])
    cap = 1.02 * init_flow
    a = _score(data, left, frame, cap)
    b = _score(data, right, frame, cap)
    return {
        "state": "verified",
        "instance": left["manifest"]["instance"],
        "seed": left["seed"],
        "budget_s": left["budget_s"],
        "case_index": left["manifest"]["case_index"],
        "shared_complete_proposals": shared,
        "shared_initial_skeletons": 16,
        "source_commit": left["manifest"]["source_commit"],
        "common_evaluation_frame": {
            "ideal": frame.low,
            "span": frame.span,
            "reference": frame.reference,
        },
        "common_flow_cap_s": cap,
        "rule": a,
        "hybrid_archive": b,
        "hybrid_minus_rule_final_hv": b["final_hv"] - a["final_hv"],
        "hybrid_minus_rule_hv_auc_per_second": b["hv_auc_per_second"] - a["hv_auc_per_second"],
    }


def main() -> None:
    """Verify a recovered pair before its summaries enter the experiment receipt."""
    p = argparse.ArgumentParser()
    for name in ("data", "rule", "hybrid", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    args = p.parse_args()
    r = verify_pair(args.data, args.rule, args.hybrid)
    dump(args.out, r)
    print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
