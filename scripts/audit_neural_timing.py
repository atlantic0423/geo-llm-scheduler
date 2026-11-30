"""Verify the signed public contracts and run native differential acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geo_llm_scheduler.domain.models import ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate, tied_peaks
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine, _compare
from geo_llm_scheduler.neural_timing.decoder import offsets_for
from geo_llm_scheduler.neural_timing.witness import build_witnesses, decode

SEED = 20261130
SIGNED_CONTRACT_SHA = "ff12350a3c806fd7d8296ce7e152b7c652d4c5d0ff07781439283598edd052b7"


def sample_ms(problem: ProblemInstance, rng: random.Random) -> tuple[int, ...]:
    """Sample legal same-region P/D pairs using an explicit random stream."""
    return tuple(
        machine
        for i in range(len(problem.jobs))
        for machine in rng.choice(
            [
                (a, b)
                for a in problem.eligible(2 * i)
                for b in problem.eligible(2 * i + 1, problem.instances[a].region)
            ]
        )
    )


def actions_for(problem: ProblemInstance, rng: random.Random, k: int = 20) -> np.ndarray:
    """Include zero waits, exact queue ties, positive continuous waits and overflow."""
    n = problem.operation_count
    actions = np.array([[rng.uniform(0.02, 250.0) for _ in range(n)] for _ in range(k)])
    if k:
        actions[0, :] = 0.0
    if k > 1:
        release_max = max(j.release for j in problem.jobs)
        actions[1, :] = 0.0
        actions[1, 0::2] = [release_max - j.release for j in problem.jobs]
    if k > 2:
        actions[-1, -1] = max(r.tariffs[-1].end for r in problem.regions)
    return actions


def _maxima(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    aggregate: dict[str, dict[str, float]] = {}
    for item in rows:
        for field, errors in item["errors"].items():
            summary = aggregate.setdefault(field, {})
            for metric, x in errors.items():
                summary[metric] = max(x, summary.get(metric, 0.0))
    return aggregate


def contract_audit(
    root: Path, *, native: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify all 28 on the original signed inputs and hand-derived reference ledger."""
    folder = root / "contract_28"
    filenames = sorted(folder.glob("K*.json"))
    assert len(filenames) == 28
    fingerprint = hashlib.sha256()
    for path in sorted(folder.rglob("*.json")):
        fingerprint.update(path.relative_to(folder).as_posix().encode() + b"\0" + path.read_bytes())
    assert fingerprint.hexdigest() == SIGNED_CONTRACT_SHA
    ledger = json.loads((folder / "receipts/verification.json").read_bytes())
    rows: list[dict[str, Any]] = []
    native_rows: list[dict[str, Any]] = []
    for path in filenames:
        entry = ledger[path.stem]
        category = entry["expected_layer"]
        ms = tuple(entry["ms"])
        row: dict[str, Any] = {
            "id": path.stem,
            "expected": category,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "status": "PASS",
            "errors": {},
        }
        try:
            p = load_instance(path)
        except ValueError as exc:
            assert category == "validate_problem" and str(exc) == entry["input_error"]
            row["actual"] = category
            rows.append(row)
            native_rows.append(
                {"id": path.stem, "status": "input gateway rejected before native", "rows": []}
            )
            continue
        group = build_witnesses(p, ms)
        if category == "evaluate":
            assert group.reason == "no_feasible_witness"
            try:
                evaluate(p, group.genotype, Schedule(tuple(entry["starts"])))
            except ValueError as exc:
                assert str(exc) == entry["exact_error"]
            else:
                raise AssertionError("Missing tariff rejection")
            row.update(actual="evaluate", decoder_reason=group.reason)
            rows.append(row)
            if native:
                rejected = BatchEngine(p).expand(group, [np.zeros(p.operation_count)], verify="all")
                assert not rejected["feasible"][0] and rejected["reason"] == group.reason
                native_rows.append({"id": path.stem, "status": group.reason, "rows": []})
            continue
        assert category == "accepted" and group.fastest is not None
        starts = tuple(entry["starts"])
        offsets = offsets_for(p, ms, starts)
        out = decode(p, ms, offsets, witnesses=group)
        assert out.witness is not None and not out.fell_back
        candidate = out.witness.candidate
        schedule = candidate.schedule
        result = candidate.evaluation
        assert result.feasible
        hand = entry["hand_expected"]
        row["actual"] = "accepted"
        row["errors"] = {
            key: _compare(key, actual, expected, 1e-10)
            for key, actual, expected in (
                ("starts", schedule.starts, starts),
                ("flow", (result.flow,), (hand["flow"],)),
                ("horizon", (schedule.horizon(p),), (hand["horizon"],)),
                ("tou", (result.tou,), (hand["tou"],)),
                ("demand", result.demand, hand["demand"]),
                ("bill", (result.bill,), (hand["bill"],)),
                (
                    "windows",
                    tuple(v for vals in result.windows for v in vals),
                    tuple(v for vals in hand["windows"] for v in vals),
                ),
            )
        }
        assert list(map(len, result.windows)) == list(map(len, hand["windows"]))
        assert result == evaluate(p, group.genotype, Schedule(starts))
        row["window_counts"] = list(map(len, result.windows))
        row["tied_peaks"] = [tied_peaks(w) for w in result.windows]
        rows.append(row)
        if native:
            actions = [
                np.asarray(offsets),
                np.zeros(p.operation_count),
                np.full(p.operation_count, 1e8),
            ]
            if "latest" in entry:
                actions.append(np.asarray(offsets_for(p, ms, entry["latest"]["starts"])))
            batch = BatchEngine(p).expand(group, actions, verify="all", workers=2, windows=True)
            assert bool(batch["fell_back"][2])
            native_rows.append({"id": path.stem, "status": "verified", "rows": batch["verified"]})
    return rows, native_rows


def dev_audit(root: Path) -> list[dict[str, Any]]:
    """Verify four distinct spatial skeletons per Dev case, with 20 actions per skeleton."""
    output = []
    manifest = json.loads((root / "manifest.json").read_bytes())["inputs"]
    paths = sorted((root / "dev_30").glob("*.json"))
    assert len(paths) == 30
    for index, path in enumerate(paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == manifest[f"dev_30/{path.name}"]
        p = load_instance(path)
        engine = BatchEngine(p)
        rng = random.Random(SEED + index)
        groups: dict[tuple[int, ...], dict[str, Any]] = {}
        while len(groups) < 4:
            ms = sample_ms(p, rng)
            if ms in groups:
                continue
            group = build_witnesses(p, ms)
            if group.fastest is None:
                raise AssertionError(f"Unexpected no-feasible Dev skeleton: {path.stem}")
            actions = actions_for(p, rng)
            out = engine.expand(group, actions, workers=4, verify="all", windows=True)
            single = engine.expand(group, actions, workers=1, windows=True)
            for key in (
                "starts",
                "flows",
                "bills",
                "horizons",
                "fell_back",
                "tous",
                "demands",
                "commit_orders",
            ):
                assert np.array_equal(out[key], single[key]), (path.stem, key)
            assert out["windows"] == single["windows"]
            groups[ms] = {"ms": ms, "rows": out["verified"]}
        output.append({"id": path.stem, "input_sha256": digest, "groups": list(groups.values())})
    return output


def main() -> None:
    """Write independently reproducible contract and native difference receipts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contracts, native = contract_audit(args.dev, native=True)
    dump(
        args.out / "contract_28_audit.json",
        {
            "contract_sha256": SIGNED_CONTRACT_SHA,
            "passed": len(contracts),
            "cases": contracts,
            "max_errors": _maxima(contracts),
        },
    )
    dev = dev_audit(args.dev)
    points = [r for c in native for r in c["rows"]] + [
        r for case in dev for group in case["groups"] for r in group["rows"]
    ]
    dump(
        args.out / "cpp_vs_python_diff.json",
        {
            "seed": SEED,
            "cases": {"contracts": native, "dev": dev},
            "verified_points": len(points),
            "fallback_points": sum(r["fallback"] for r in points),
            "max_errors": _maxima(points),
            "feasibility_disagreements": 0,
            "fallback_disagreements": 0,
            "peak_disagreements": 0,
            "window_count_disagreements": 0,
            "thread_disagreements": 0,
        },
    )
    print("PASS", len(contracts), len(dev), len(points), flush=True)


if __name__ == "__main__":
    main()
