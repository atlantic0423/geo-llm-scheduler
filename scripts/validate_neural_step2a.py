"""Full EST feature parity on the signed public inputs and native startup benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from audit_neural_timing import SIGNED_CONTRACT_SHA, sample_ms

from geo_llm_scheduler.evaluation.exact import evaluate, tied_peaks
from geo_llm_scheduler.experiments.initial_bill_mixture import merged
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.rule_curve import rule_curve
from geo_llm_scheduler.neural_timing.witness import build_witnesses
from geo_llm_scheduler.scheduling.resources import est_for

SEED = 2026113000


def compare(problem: Any, ms: tuple[int, ...], *, run_anchors: bool = False) -> dict[str, Any]:
    """Compare all EST fields including diagnostics and physical windows against Python."""
    engine = BatchEngine(problem)
    native = engine.extract_est_features(ms)
    python = build_witnesses(problem, ms)
    assert (native.fastest is None) == (python.fastest is None)
    if native.fastest is None:
        return {"feasible": False}
    assert len(native.payload["frontier"]) == len(python.frontier)
    errors: dict[str, float] = {}

    def check(key, a, b):
        x, y = np.asarray(a), np.asarray(b)
        assert x.shape == y.shape, key
        delta = float(np.max(np.abs(x - y), initial=0.0))
        errors[key] = max(delta, errors.get(key, 0.0))
        assert delta < 1e-11, (key, delta, a, b)

    for w, c in zip(native.payload["frontier"], python.frontier, strict=True):
        expected = c.candidate
        assert w["origin"] == expected.origin and tuple(w["order"]) == c.commit_order
        assert expected.evaluation == evaluate(problem, expected.genotype, expected.schedule)
        for name in ("flow", "tou", "bill", "demand"):
            check(name, w[name], getattr(expected.evaluation, name))
        check("starts", w["starts"], expected.schedule.starts)
        check("horizon", w["horizon"], expected.schedule.horizon(problem))
        check("windows", w["windows"], expected.evaluation.windows)
        assert [tied_peaks(tuple(x)) for x in w["windows"]] == [
            tied_peaks(x) for x in expected.evaluation.windows
        ]
    assert python.fastest is not None
    schedule = python.fastest.candidate.schedule
    ready = [est_for(problem, python.genotype, schedule, o) for o in range(problem.operation_count)]
    check("ready", native.payload["ready"], ready)
    check("resource_wait", native.payload["resource_wait"], schedule.resource_wait)
    loads = []
    for m in range(len(problem.instances)):
        compute = memory = 0.0
        intervals = []
        for o, assigned in enumerate(ms):
            if assigned != m:
                continue
            q = problem.profile(o)
            compute += q.duration * q.compute
            memory += q.duration * q.vram
            intervals.append((schedule.starts[o], schedule.end(problem, o)))
        busy = sum(b - a for a, b in merged(intervals))
        loads.append([compute, memory, busy])
    check("machine_load", native.payload["machine_load"], loads)
    peaks = [sorted(x, reverse=True) for x in python.fastest.candidate.evaluation.windows]
    check(
        "peak_gap",
        native.payload["peak_gap"],
        [x[0] - (x[1] if len(x) > 1 else 0.0) if x else 0.0 for x in peaks],
    )
    if run_anchors:
        result = rule_curve(engine, native, verify="all")
        assert len(result["verified"]) == 20
    return {"feasible": True, "frontier": len(python.frontier), "errors": errors}


def main() -> None:
    """Verify 28 contract gates and 120 Dev skeletons on the frozen exact boundary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contract = args.dev / "contract_28"
    signature = hashlib.sha256()
    for path in sorted(contract.rglob("*.json")):
        signature.update(path.relative_to(contract).as_posix().encode() + b"\0" + path.read_bytes())
    assert signature.hexdigest() == SIGNED_CONTRACT_SHA
    ledger = json.loads((contract / "receipts/verification.json").read_bytes())
    rows = []
    for path in sorted(contract.glob("K*.json")):
        entry = ledger[path.stem]
        try:
            problem = load_instance(path)
        except ValueError:
            assert entry["expected_layer"] == "validate_problem"
            rows.append({"case": path.stem, "input_rejected": True})
            continue
        row = compare(problem, tuple(entry["ms"]))
        assert row["feasible"] == (entry["expected_layer"] == "accepted")
        rows.append({"case": path.stem, **row})
    rng = random.Random(SEED)
    cases = []
    for path in sorted((args.dev / "dev_30").glob("F*.json")):
        problem = load_instance(path)
        tested: dict[tuple[int, ...], dict[str, Any]] = {}
        while len(tested) < 4:
            ms = sample_ms(problem, rng)
            if ms not in tested:
                tested[ms] = compare(problem, ms, run_anchors=not tested)
        cases.append({"case": path.stem, "rows": list(tested.values())})
    assert len(cases) == 30 and len(rows) == 28
    maxima: dict[str, float] = {}
    for row in rows + [row for case in cases for row in case["rows"]]:
        for k, v in row.get("errors", {}).items():
            maxima[k] = max(maxima.get(k, 0.0), v)
    dump(
        args.out / "est_native_diff.json",
        {
            "seed": SEED,
            "contracts": rows,
            "dev": cases,
            "max_abs": maxima,
            "anchors_verified": 600,
            "status": "PASS",
        },
    )
    print("EST parity 28 contract gates, 120 Dev MS and 600 anchored points", flush=True)


if __name__ == "__main__":
    main()
