"""Real wall-clock short smoke script for Stage 0A arms, strict latency and 0B resume."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.stage0_inputs import load_frozen_case
from geo_llm_scheduler.experiments.stage0a_outer_config import (
    STAGE0A_ARMS,
    ScriptedSwitchPolicy,
    Stage0AInstanceSelector,
    resume_stage0a_from_checkpoint,
    run_stage0a_arm,
    verify_stage0a_disjointness,
)
from geo_llm_scheduler.lsv2.moead_search import MoeadMixin


def main(argv: list[str] | None = None) -> int:
    """Execute a real wall-clock Stage 0A smoke pass over all 5 arms + strict checks."""
    parser = argparse.ArgumentParser(description="Stage 0A real wall-clock smoke test")
    parser.add_argument("--cases-root", required=True, type=Path)
    parser.add_argument("--instance-id", default="mx_n050_f09_r02")
    parser.add_argument("--seconds", type=float, default=8.0, help="Wall-clock seconds per arm")
    parser.add_argument("--seed", type=int, default=32001, help="Common seed")
    parser.add_argument(
        "--tau-min", type=float, default=1.5, help="Bandit dwell threshold for smoke"
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    verify_stage0a_disjointness()
    inst_id = args.instance_id
    inst_path = args.cases_root / inst_id / "instance.json"
    problem, calibration, report_metric, scale = load_frozen_case(args.cases_root, inst_id)
    if len(problem.jobs) != 50:
        raise ValueError("Wall-clock smoke requires a frozen 50-job instance")

    # Synthetic stand-in selector ONLY for smoke API exercising (never for formal 54-record fit)
    alt1 = replace(
        problem,
        regions=tuple(replace(r, demand_rate=r.demand_rate * 2.0) for r in problem.regions),
    )
    alt2 = replace(problem, jobs=problem.jobs[: max(2, len(problem.jobs) // 2)])
    selector = Stage0AInstanceSelector().fit(
        [problem, alt1, alt2],
        [
            {"P0": 0.90, "P1": 0.92, "P2": 0.89},
            {"P0": 0.85, "P1": 0.86, "P2": 0.91},
            {"P0": 0.88, "P1": 0.84, "P2": 0.83},
        ],
    )

    arm_reports: dict[str, dict] = {}
    ckpt_30: Path | None = None
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for arm in STAGE0A_ARMS:
            evidence: dict = {}
            arm_searches: list = []
            t0 = perf_counter()
            result = run_stage0a_arm(
                problem,
                arm,
                args.seed,
                args.seconds,
                calibration,
                evidence,
                instance_id=inst_id,
                selector=selector if arm == "S0-AS-LS1" else None,
                external_scale=scale,
                report_metric=report_metric,
                tau_min=args.tau_min,
                checkpoint_dir=tmp if arm == "S0-P0-LS1" else None,
                checkpoint_fractions=(0.30, 0.65) if arm == "S0-P0-LS1" else (),
                search_sink=arm_searches.append,
            )
            wall = perf_counter() - t0
            for cand in (*result.archive.members, *result.population):
                ex = evaluate(problem, cand.genotype, cand.schedule)
                assert ex.feasible and ex == cand.evaluation

            s_obj = arm_searches[0]
            assert isinstance(s_obj, MoeadMixin)
            term_start = getattr(s_obj, "terminal_started", None)
            assert term_start is not None, f"{arm} did not enter terminal sweep in smoke"
            ext_rep = evidence.get("external_report")
            assert ext_rep is not None and ext_rep["external_hv"] >= 0.0

            entry: dict = {
                "wall_seconds": round(wall, 4),
                "solver_seconds": round(evidence["timing"]["solver_seconds"], 4),
                "io_wall_seconds": round(evidence["timing"]["checkpoint_io_wall_seconds"], 4),
                "termination_reason": result.termination_reason,
                "offspring_count": result.offspring_count,
                "exact_count": result.gateway.counts["exact"],
                "exact_per_second": round(
                    result.gateway.counts["exact"] / max(result.elapsed, 1e-9), 2
                ),
                "archive_size": len(result.archive.members),
                "exact_checked": len(result.population) + len(result.archive.members),
                "external_hv": round(ext_rep["external_hv"], 6),
                "terminal_started": term_start,
                "terminal_lag_s": round(term_start - 0.95 * args.seconds, 5),
            }
            if "outer_controller" in evidence:
                oc = evidence["outer_controller"]
                entry["decision_latency_ms"] = oc["decision_latency_ms"]
                entry["poll_latency_ms"] = oc["poll_latency_ms"]
                entry["handoff_latency_ms"] = oc["handoff_latency_ms"]
                entry["total_telemetry_ms"] = oc["total_telemetry_ms"]
                entry["windows"] = len(oc["windows"])
                entry["commits"] = len(oc["commits"])
                entry["ls_s1_audit"] = evidence["ls_s1_audit"]
                entry["checkpoints"] = oc["checkpoints"]
                if arm == "S0-P0-LS1":
                    assert "0.3" in oc["checkpoints"] and "0.65" in oc["checkpoints"], (
                        "S0-P0-LS1 must save both 30% and 65% checkpoints"
                    )
                    ckpt_30 = Path(oc["checkpoints"]["0.3"])
                    assert ckpt_30.exists() and Path(oc["checkpoints"]["0.65"]).exists()
                if arm == "S0-Bandit-LS1":
                    dec = oc["decision_latency_ms"]
                    assert dec["status"] == "measured" and dec["count"] >= 3, (
                        f"Bandit must make real switching decisions in smoke: {dec!r}"
                    )
                    assert dec["p95"] < 1.0, f"Real Bandit decision p95 exceeded 1.0ms: {dec!r}"
            arm_reports[arm] = entry

        assert ckpt_30 is not None and ckpt_30.exists()
        suffix_reports = []
        for pct in (30, 65):
            path = Path(arm_reports["S0-P0-LS1"]["checkpoints"][str(pct / 100)])
            for mode, replicate in (("same_stream", None), ("independent_suffix", 33001 + pct)):
                res_ev: dict = {}
                out = resume_stage0a_from_checkpoint(
                    problem,
                    path,
                    calibration,
                    res_ev,
                    instance_id=inst_id,
                    expected_seed=args.seed,
                    expected_fraction=pct / 100,
                    report_metric=report_metric,
                    external_scale=scale,
                    policy_override=ScriptedSwitchPolicy(("P1", "P0"), tau_min=args.seconds * 0.08),
                    suffix_replicate_seed=replicate,
                )
                for cand in (*out.population, *out.archive.members):
                    assert (
                        evaluate(problem, cand.genotype, cand.schedule) == cand.evaluation
                        and cand.evaluation.feasible
                    )
                oc = res_ev["outer_controller"]
                swaps = [w for w in oc["windows"] if w["reason"] == "dwell_switch"]
                assert (
                    len(swaps) == 1
                    and swaps[0]["slots"] >= 1
                    and swaps[0]["duration"] >= args.seconds * 0.08
                )
                assert oc["active_snapshot"]["template_id"] == "P0"
                assert any(w["reason"] == "terminal_handoff" for w in oc["windows"])
                suffix_reports.append(
                    {
                        "mode": mode,
                        "pct": pct,
                        "dwell_seconds": swaps[0]["duration"],
                        "exact_checked": len(out.population) + len(out.archive.members),
                        "sha_checked": True,
                        "external_hv": res_ev["external_report"]["external_hv"],
                    }
                )

    payload = {
        "instance_id": inst_id,
        "instance": str(inst_path),
        "jobs": len(problem.jobs),
        "seconds": args.seconds,
        "seed": args.seed,
        "arms": arm_reports,
        "suffix_smoke": suffix_reports,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
