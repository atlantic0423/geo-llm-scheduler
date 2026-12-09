"""Evaluate a supplied frozen checkpoint on the 960 public fixed Dev skeletons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch

from geo_llm_scheduler.domain.models import Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.actions import catalogue
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.rule_curve import packing_seconds, rule_curve
from geo_llm_scheduler.neural_timing.run2 import infer as run2_infer
from geo_llm_scheduler.neural_timing.trainer import inference


def kendall_b(a: list[float], b: list[float]) -> float | None:
    """Return tie-aware Kendall coefficient with explicit degenerate cases."""
    agree = disagree = left = right = 0
    for i in range(len(a)):
        for j in range(i):
            x = 0 if abs(a[i] - a[j]) < 1e-9 else (1 if a[i] > a[j] else -1)
            y = 0 if abs(b[i] - b[j]) < 1e-9 else (1 if b[i] > b[j] else -1)
            if x * y > 0:
                agree += 1
            elif x * y < 0:
                disagree += 1
            elif x != 0:
                right += 1
            elif y != 0:
                left += 1
    total = agree + disagree
    denominator = np.sqrt((total + left) * (total + right))
    return float((agree - disagree) / denominator) if denominator else None


def _ref(
    engine: BatchEngine, g: NativeWitnesses, draws: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    # This is a declared stronger finite reference, not a certificate of global optimality.
    cat = catalogue(g)
    allowed = np.argwhere(cat.valid[:, 1:])
    rng = np.random.default_rng(seed)
    routes = [(int(i), int(j + 1)) for i, j in allowed]
    rng.shuffle(routes)
    outflows = []
    outbills = []
    for offset in range(0, draws, 64):
        count = min(64, draws - offset)
        anchors = np.full((count, g.problem.operation_count), -1.0)
        deltas = np.zeros_like(anchors)
        for k in range(count):
            seq = offset + k
            if seq < len(routes):
                i, j = routes[seq]
                anchors[k, i] = cat.starts[i, j]
            elif routes:
                ix = rng.choice(len(routes), min(len(routes), 2 + seq % 4), replace=False)
                for hi in ix:
                    i, j = routes[hi]
                    anchors[k, i] = cat.starts[i, j]
                    deltas[k, i] = rng.uniform(0, cat.residual_cap[i, j])
        result = engine.expand(g, deltas, anchors=anchors)
        outflows.extend(result["flows"])
        outbills.extend(result["bills"])
    return np.asarray(outflows), np.asarray(outbills)


def _point(result: dict[str, Any], limit: float) -> tuple[float, int] | None:
    possible = np.flatnonzero(result["flows"] <= limit + 1e-9)
    if not len(possible):
        return None
    idx = int(possible[result["bills"][possible].argmin()])
    return float(result["bills"][idx]), idx


def paired_checks(
    network: TimingPolicy,
    device: torch.device,
    paired: Path,
    audit: Path,
) -> list[dict[str, Any]]:
    """Score the predeclared P02/P03 interventions on frozen model outputs."""
    if paired.name != "paired_36" or any("blind" in part.lower() for part in paired.parts):
        raise ValueError("Expected the public paired_36 directory")
    definitions = json.loads(audit.read_bytes())
    rows = []
    for pair_id in ("P02_100_1", "P02_100_2", "P03_100_1", "P03_100_2"):
        entry = next(x for x in definitions if x["id"] == pair_id)
        ms = tuple(entry["reference_A"]["genotype"]["ms"])
        assert tuple(entry["reference_B"]["genotype"]["ms"]) == ms
        cases = []
        for side in ("A", "B"):
            p = load_instance(paired / f"{pair_id}_{side}.json")
            env = BatchEngine(p)
            group = env.extract_est_features(ms)
            best = group.fastest
            assert best is not None
            model = inference(network, env, group, device)
            cases.append((p, env, group, best, model))
        cap = 1.02 * max(x[3]["flow"] for x in cases)
        chosen = []
        for p, env, group, best, model in cases:
            result = _point(model, cap)
            assert result is not None
            candidate = env.certify_row(group, model, result[1])
            chosen.append(candidate)
        probe: dict[str, Any] = {"id": pair_id, "common_flow_cap": cap}
        if pair_id.startswith("P03"):
            bills = [
                [evaluate(p, group.genotype, Schedule(c.schedule.starts)).bill for c in chosen]
                for p, _, group, _, _ in cases
            ]
            delta = [row[1] - row[0] for row in bills]
            probe.update(
                reference_bill_deltas=entry["facts"]["delta_bill_split_minus_concentrated"],
                policy_bill_deltas=delta,
                policy_strict_flip=delta[0] > 1e-9 and delta[1] < -1e-9,
            )
        else:
            probe.update(
                reference_A_windows=entry["reference_A"]["windows"][0],
                reference_B_windows=entry["reference_B"]["windows"][0],
                policy_A_windows=chosen[0].evaluation.windows[0],
                policy_B_windows=chosen[1].evaluation.windows[0],
                est_A_windows=cases[0][3]["windows"][0],
                est_B_windows=cases[1][3]["windows"][0],
            )
        rows.append(probe)
    return rows


def main() -> None:
    """Compare a supplied model to the exact rule baseline and a stronger finite reference."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dev", type=Path, required=True, help="Directory containing only public F*.json"
    )
    parser.add_argument("--skeletons", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference-draws", type=int, default=512)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--paired-audit", type=Path)
    args = parser.parse_args()
    if args.reference_draws < 64:
        parser.error("Reference needs at least 64 draws")
    if bool(args.paired) != bool(args.paired_audit):
        parser.error("Provide both public paired inputs and their audit")
    if any("blind" in x.lower() for x in args.dev.parts):
        parser.error("Only public Dev input may enter this evaluator")
    device = torch.device(args.device)
    network = TimingPolicy().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    network.load_state_dict(ckpt["model"])
    network.eval()
    caps = ckpt.get("settings", {}).get("run2_caps")
    if caps and args.paired:
        parser.error("Run 2 launch MVP is restricted to the frozen public Dev panel")
    panel = json.loads(args.skeletons.read_bytes())
    assert len(panel) == 30
    rows = []
    ranking = []
    for case in panel:
        name = case["case"]
        if re.fullmatch(r"F(?:0[1-9]|10)_(?:50|100|200)", name) is None:
            raise ValueError("Unexpected case key")
        path = args.dev / f"{name}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != case["input_sha256"]:
            raise ValueError("Dev input mismatch")
        p = load_instance(path)
        env = BatchEngine(p)
        groups = [env.extract_est_features(tuple(x["ms"])) for x in case["skeletons"]]
        cap = float(np.quantile([g.fastest["flow"] for g in groups if g.fastest is not None], 0.75))
        estimates = []
        refs = []
        rules = []
        for j, group in enumerate(groups):
            est = group.fastest
            assert est is not None
            tick = perf_counter()
            out = (
                run2_infer(network, env, group, device, int(caps[str(len(p.jobs))]))
                if caps
                else inference(network, env, group, device)
            )
            elapsed = (perf_counter() - tick) * 1000
            logic = rule_curve(env, group)
            slow_f, slow_b = _ref(env, group, args.reference_draws, derive(name, j, "reference"))
            constraints = {
                "flows": np.concatenate((logic["flows"], slow_f)),
                "bills": np.concatenate((logic["bills"], slow_b)),
            }
            relative = _point(out, 1.02 * est["flow"])
            baseline = _point(logic, 1.02 * est["flow"])
            assert relative and baseline
            actual = env.certify_row(group, out, relative[1])
            assert actual.evaluation.feasible and abs(actual.evaluation.bill - relative[0]) < 1e-11
            n, r, m = _point(out, cap), _point(logic, cap), _point(constraints, cap)
            if n and r and m:
                estimates.append(n[0])
                refs.append(m[0])
                rules.append(r[0])
            rows.append(
                {
                    "case": name,
                    "jobs": len(p.jobs),
                    "slot": j,
                    "curve_ms": elapsed,
                    "bill_est": est["bill"],
                    "model_bill_flow102": relative[0],
                    "rule_bill_flow102": baseline[0],
                    "model_reduction_percent": 100 * (1 - relative[0] / max(est["bill"], 1e-12)),
                    "fallback_rate": float(out["fell_back"].mean()),
                    "unique_starts": len(set(map(tuple, out["starts"]))),
                    "packing_seconds": packing_seconds(group, out["starts"][relative[1]]),
                }
            )
        ranking.append(
            {
                "case": name,
                "eligible_common_cap_groups": len(refs),
                "common_flow_cap": cap,
                "model_tau": kendall_b(estimates, refs),
                "rule_tau": kendall_b(rules, refs),
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "mvp_dev_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    elapsed_samples = sorted(row["curve_ms"] for row in rows)
    family_size = {
        name: {
            "median_reduction_percent": median(
                r["model_reduction_percent"] for r in rows if r["case"] == name
            ),
            "median_paired_bill_advantage_cny": median(
                r["rule_bill_flow102"] - r["model_bill_flow102"] for r in rows if r["case"] == name
            ),
        }
        for name in {r["case"] for r in rows}
    }
    dump(
        args.out / "mvp_metrics.json",
        {
            "case_ranks": ranking,
            "skeleton_count": len(rows),
            "reference_draws_per_ms": args.reference_draws,
            "timing_p50_ms": median(elapsed_samples),
            "timing_p95_ms": elapsed_samples[int(np.ceil(0.95 * len(elapsed_samples))) - 1],
            "median_reduction_percent": median(r["model_reduction_percent"] for r in rows),
            "by_family_size": family_size,
            "paired_checks": paired_checks(network, device, args.paired, args.paired_audit)
            if args.paired
            else [],
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
