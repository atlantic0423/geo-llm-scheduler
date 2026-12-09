"""Reproducible single-slot and multithreaded native Step 1 timings."""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

from audit_neural_timing import SEED, actions_for, sample_ms

from geo_llm_scheduler.domain.models import Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.decoder import reserve, space_genotype
from geo_llm_scheduler.neural_timing.witness import build_witnesses
from geo_llm_scheduler.scheduling.ssgs import decode as ssgs


def _stats(values: list[float]) -> tuple[float, float]:
    return statistics.median(values), sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _store(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    field: str,
    scope: str,
    samples: list[float],
) -> None:
    p50, p95 = _stats(samples)
    rows.append(
        {
            **metadata,
            "stage": field,
            "scope": scope,
            "samples": len(samples),
            "p50_ms": 1000 * p50,
            "p95_ms": 1000 * p95,
        }
    )


def _run_case(path: Path, reps: int, warmups: int, threads: int) -> list[dict[str, Any]]:
    problem = load_instance(path)
    rng = random.Random(SEED + len(problem.jobs) * 100 + int(path.stem[1:3]))
    engine = BatchEngine(problem)
    ms = sample_ms(problem, rng)
    group = build_witnesses(problem, ms)
    assert group.fastest is not None
    actions = actions_for(problem, rng)
    # Keep 20 completed schedules in performance tests. Error/whole-fallback
    # trajectories have their own differential audit and would flatter timing.
    actions[-1, :] = actions[-2, :]
    for i in range(len(actions)):
        if reserve(problem, ms, actions[i]).reason is not None:
            actions[i, :] = 0.0
    assert not engine.expand(group, actions, verify="all")["fell_back"].any()
    g = space_genotype(problem, ms)
    genotypes = []
    for offsets in actions:
        order = reserve(problem, ms, offsets).commit_order
        genotypes.append(Genotype(ms, tuple(o // 2 for o in order)))
    rows: list[dict[str, Any]] = []
    for method, workers in (("ssgs_exact", 1), ("target_exact", 1), ("cpp", 1), ("cpp", threads)):
        metadata = {
            "case": path.stem,
            "jobs": len(problem.jobs),
            "mode": "fixed",
            "method": method,
            "workers": workers,
        }
        point: dict[str, list[float]] = {key: [] for key in ("decode", "billing", "combined")}
        batch: dict[str, list[float]] = {key: [] for key in point}
        standalone: list[float] = []
        for rep in range(reps + warmups):
            if method == "cpp":
                started = time.perf_counter()
                engine.expand(group, actions, workers=workers)
                elapsed = time.perf_counter() - started
                measured = engine.expand(group, actions, workers=workers, profile=True)
                dd, bb = measured["decode_seconds"], measured["bill_seconds"]
                # Multithread component times below are longest lane work. Combined
                # is separately measured wall time including thread and NumPy overhead.
                d_total = max(sum(dd[i::workers]) for i in range(workers))
                b_total = max(sum(bb[i::workers]) for i in range(workers))
                start = time.perf_counter()
                engine.expand(group, actions[:1], workers=workers)
                one = time.perf_counter() - start
            else:
                dd, bb = [], []
                started = time.perf_counter()
                for i, offset in enumerate(actions):
                    a = time.perf_counter()
                    schedule = (
                        ssgs(problem, genotypes[i])
                        if method == "ssgs_exact"
                        else Schedule(reserve(problem, ms, offset).starts)
                    )
                    b = time.perf_counter()
                    result = evaluate(problem, g, schedule)
                    c = time.perf_counter()
                    assert result.feasible
                    dd.append(b - a)
                    bb.append(c - b)
                elapsed = time.perf_counter() - started
                d_total, b_total = sum(dd), sum(bb)
                one = dd[0] + bb[0]
            if rep < warmups:
                continue
            for stage, values in (("decode", dd), ("billing", bb)):
                point[stage].extend(float(x) for x in values)
            point["combined"].extend(float(a + b) for a, b in zip(dd, bb, strict=True))
            for stage, val in (("decode", d_total), ("billing", b_total), ("combined", elapsed)):
                batch[stage].append(val)
            standalone.append(one)
        for stage in point:
            _store(rows, metadata, stage, "point_inside_batch", point[stage])
            scope = (
                "k20_lane_work"
                if method == "cpp" and workers > 1 and stage != "combined"
                else "k20"
            )
            _store(rows, metadata, stage, scope, batch[stage])
        _store(rows, metadata, "combined", "k1_standalone", standalone)

    # Identical MS sequence. All benchmark arms pay for fresh Python witnesses,
    # as required for a same-MS fallback. Native construction is not repeated.
    new_ms: dict[tuple[int, ...], None] = {}
    while len(new_ms) < reps + warmups:
        new_ms[sample_ms(problem, rng)] = None
    for method, workers in (("ssgs_exact", 1), ("target_exact", 1), ("cpp", 1), ("cpp", threads)):
        combined = []
        witness = []
        expansion = []
        for i, key in enumerate(new_ms):
            start = time.perf_counter()
            proposed = build_witnesses(problem, key)
            assert proposed.fastest is not None
            built = time.perf_counter()
            if method == "cpp":
                out = engine.expand(proposed, actions, workers=workers)
                assert out["feasible"].all()
            else:
                for idx, row in enumerate(actions):
                    if method == "ssgs_exact":
                        old = Genotype(key, genotypes[idx].os)
                        schedule = ssgs(problem, old)
                    else:
                        old = proposed.genotype
                        reservation = reserve(problem, key, row)
                        schedule = (
                            Schedule(reservation.starts)
                            if reservation.reason is None
                            else proposed.fastest.candidate.schedule
                        )
                    assert evaluate(problem, old, schedule).feasible
            end = time.perf_counter()
            if i >= warmups:
                combined.append(end - start)
                witness.append(built - start)
                expansion.append(end - built)
        metadata = {
            "case": path.stem,
            "jobs": len(problem.jobs),
            "mode": "new_ms",
            "method": method,
            "workers": workers,
        }
        for stage, values in (
            ("combined", combined),
            ("witness", witness),
            ("expansion", expansion),
        ):
            _store(rows, metadata, stage, "k20", values)
    return rows


def main() -> None:
    """Write measured timings and same-case speedup ratios in JSON and CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--native-est-only", action="store_true")
    args = parser.parse_args()
    if args.native_est_only:
        _native_est_benchmark(args.dev, args.out, args.reps, args.warmups, args.threads)
        return
    rows = []
    for family in ("F02", "F06", "F10"):
        for n in (50, 100, 200):
            stem = f"{family}_{n}"
            rows.extend(
                _run_case(
                    args.dev / "dev_30" / f"{stem}.json", args.reps, args.warmups, args.threads
                )
            )
            print(stem, "timed", flush=True)
    reference = {
        (r["case"], r["mode"], r["stage"], r["scope"]): r["p50_ms"]
        for r in rows
        if r["method"] == "ssgs_exact"
    }
    for row in rows:
        old = reference.get((row["case"], row["mode"], row["stage"], row["scope"]))
        row["speedup_p50_vs_ssgs_exact"] = old / row["p50_ms"] if old else None
    dump(
        args.out / "throughput_benchmark.json",
        {
            "seed": SEED,
            "reps": args.reps,
            "warmups": args.warmups,
            "k": 20,
            "workers": [1, args.threads],
            "series": rows,
            "component_note": "Inside-batch point timing excludes language boundary. "
            "Multithread k20_lane_work is the max sum of point durations per lane. "
            "Combined k20 uses separate uninstrumented wall clock.",
        },
    )
    with (args.out / "throughput_benchmark.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _native_est_benchmark(dev: Path, out: Path, reps: int, warmups: int, threads: int) -> None:
    rows: list[dict[str, Any]] = []
    for n, budget in ((50, 600), (100, 1200), (200, 2400)):
        for f in (2, 6, 10):
            name = f"F{f:02d}_{n}"
            p = load_instance(dev / "dev_30" / f"{name}.json")
            rng = random.Random(SEED + 100 * n + f)
            engine = BatchEngine(p)
            actions = actions_for(p, rng)
            actions[-1] = actions[-2]
            keys = list(dict.fromkeys(sample_ms(p, rng) for _ in range(reps + warmups)))
            assert len(keys) == reps + warmups
            for workers in (1, threads):
                times: dict[str, list[float]] = {
                    key: [] for key in ("prepare", "expand", "combined")
                }
                for index, ms in enumerate(keys):
                    t = time.perf_counter()
                    group = engine.extract_est_features(ms)
                    a = time.perf_counter()
                    result = engine.expand(group, actions, workers=workers, endpoint=True)
                    b = time.perf_counter()
                    assert result["feasible"].all()
                    if index >= warmups:
                        times["prepare"].append(a - t)
                        times["expand"].append(b - a)
                        times["combined"].append(b - t)
                for stage, values in times.items():
                    _store(
                        rows,
                        {"case": name, "jobs": n, "budget_seconds": budget, "workers": workers},
                        stage,
                        "new_ms_k20",
                        values,
                    )
    budgets = {}
    for n, b in ((50, 600), (100, 1200), (200, 2400)):
        q = [r for r in rows if r["jobs"] == n and r["workers"] == 1 and r["stage"] == "combined"]
        med = statistics.median(r["p50_ms"] for r in q)
        tail = max(r["p95_ms"] for r in q)
        raw = int(1000 * b / med)
        conserv = int(850 * b / tail)
        budgets[n] = {
            "p50_ms": med,
            "worst_p95_ms": tail,
            "skeletons": raw,
            "generations": raw // 16,
            "p95_85_skeletons": conserv,
            "p95_85_generations": conserv // 16,
        }
    dump(
        out / "est_native_benchmark.json",
        {"reps": reps, "warmups": warmups, "rows": rows, "budgets": budgets},
    )
    with (out / "est_native_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Native timings", budgets, flush=True)


if __name__ == "__main__":
    main()
