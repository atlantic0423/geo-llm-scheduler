"""Freeze and evaluate the pure rule baseline on exactly the public Dev panel."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.pools import PoolEntry, skeleton_pool
from geo_llm_scheduler.neural_timing.rule_curve import packing_seconds, rule_curve

SEED = 2026113002


def _evaluate_case(
    task: tuple[int, Path, dict[str, Any] | None],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    index, path, frozen = task
    problem = load_instance(path)
    seed = SEED + index
    if frozen is None:
        pool = skeleton_pool(problem, seed, dev=True)
    else:
        seed = frozen["seed"]
        assert frozen["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        pool = [
            PoolEntry(tuple(row["ms"]), row["source"], row["step"]) for row in frozen["skeletons"]
        ]
        assert len({row.ms for row in pool}) == len(pool) == 32
    engine = BatchEngine(problem)
    result = []
    for ix, entry in enumerate(pool):
        start = time.perf_counter()
        group = engine.extract_est_features(entry.ms)
        after = time.perf_counter()
        out = rule_curve(engine, group)
        finished = time.perf_counter()
        best = group.fastest
        assert best is not None
        admissible = out["bills"][out["flows"] <= best["flow"] * 1.02]
        slot = int(np.argmin(np.where(out["flows"] <= 1.02 * best["flow"], out["bills"], np.inf)))
        ref = engine.certify_row(group, out, slot).evaluation
        assert ref.feasible and abs(ref.bill - out["bills"][slot]) < 1e-11
        # Slot and every selected output use the exact-equivalent native sweep.
        result.append(
            {
                "case": path.stem,
                "jobs": len(problem.jobs),
                "family": path.stem[:3],
                "slot": ix,
                "source": entry.source,
                "seed": seed,
                "flow_est": best["flow"],
                "bill_est": best["bill"],
                "bill_min_flow102": float(admissible.min()),
                "reduction_percent": 100
                * (best["bill"] - float(admissible.min()))
                / max(best["bill"], 1e-12),
                "est_ms": 1000 * (after - start),
                "curve_ms": 1000 * (finished - after),
                "total_ms": 1000 * (finished - start),
                "eligible_slots": len(admissible),
                "unique_schedules": len(set(map(tuple, out["starts"]))),
                "fallback_rate": float(out["fell_back"].mean()),
                "packing_est_seconds": packing_seconds(group, np.asarray(best["starts"])),
                "packing_best_seconds": packing_seconds(group, out["starts"][slot]),
            }
        )
    return (
        {
            "case": path.stem,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seed": seed,
            "skeletons": [{"ms": s.ms, "source": s.source, "step": s.step} for s in pool],
        },
        result,
    )


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(values):
        ordered = sorted(values)
        return {"p50": median(ordered), "p95": ordered[int(np.ceil(0.95 * len(ordered))) - 1]}

    return {
        "n": len(rows),
        **{
            key: stats([r[key] for r in rows])
            for key in (
                "curve_ms",
                "total_ms",
                "reduction_percent",
                "unique_schedules",
                "fallback_rate",
                "packing_est_seconds",
                "packing_best_seconds",
                "packing_delta_seconds",
            )
        },
    }


def main() -> None:
    """Run restricted public Dev cases, then write frozen skeletons and raw metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frozen-skeletons", type=Path)
    args = parser.parse_args()
    paths = sorted((args.dev / "dev_30").glob("F*.json"))
    assert len(paths) == 30
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((args.dev / "manifest.json").read_bytes())["inputs"]
    assert all(
        hashlib.sha256(p.read_bytes()).hexdigest() == inputs[f"dev_30/{p.name}"] for p in paths
    )
    all_cases = []
    rows = []
    frozen = (
        {x["case"]: x for x in json.loads(args.frozen_skeletons.read_bytes())}
        if args.frozen_skeletons
        else {}
    )
    if args.frozen_skeletons:
        assert set(frozen) == {path.stem for path in paths}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for entry, results in pool.map(
            _evaluate_case, ((i, path, frozen.get(path.stem)) for i, path in enumerate(paths))
        ):
            all_cases.append(entry)
            for row in results:
                row["packing_delta_seconds"] = (
                    row["packing_best_seconds"] - row["packing_est_seconds"]
                )
            rows.extend(results)
            print(entry["case"], len(results), flush=True)
    assert len(rows) == 960
    if not args.frozen_skeletons:
        dump(args.out / "dev30_eval_skeletons.json", all_cases)
    with (args.out / "dev30_rule_k_baseline.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(
        args.out / "dev30_rule_k_summary.json",
        {
            "processes": args.workers,
            "all": _summary(rows),
            "by_size": {n: _summary([r for r in rows if r["jobs"] == n]) for n in (50, 100, 200)},
            "by_family_size": {
                f"{f}_{n}": _summary([r for r in rows if r["family"] == f and r["jobs"] == n])
                for f in sorted({r["family"] for r in rows})
                for n in (50, 100, 200)
            },
        },
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
