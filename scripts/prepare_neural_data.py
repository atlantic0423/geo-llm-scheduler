"""Build the 3,300 independent instances, complete skeleton pools and leakage receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance, save_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.data import (
    MASTER,
    derive,
    independent_instance,
    physical_fingerprint,
)
from geo_llm_scheduler.neural_timing.pools import PoolEntry, rule_snapshots, skeleton_pool

PREVIOUS_RECIPE = "ntv1-phase-bill4x4-rule-2-5"
RECIPE = "ntv1-phase-bill4x4-est-anchored-rule-2-5"


def digest(data: bytes) -> str:
    """Digest immutable bytes for reproducible collision checks."""
    return hashlib.sha256(data).hexdigest()


def _validate_pool(engine: BatchEngine, pool: list[PoolEntry]) -> list[dict[str, Any]]:
    assert len(pool) == len({e.ms for e in pool}) == 6
    validated = []
    for item in pool:
        group = engine.build_witnesses(item.ms)
        fastest = group.fastest
        assert fastest is not None
        ev = evaluate(engine.problem, group.genotype, Schedule(tuple(fastest["starts"])))
        assert ev.feasible and abs(ev.bill - fastest["bill"]) < 1e-11 and ev.flow == fastest["flow"]
        validated.append({"ms": item.ms, "source": item.source, "step": item.step})
    return validated


def _make(task: tuple[Path, str, int, int, int]) -> dict[str, Any]:
    root, split, family, jobs, index = task
    opaque = f"{derive(MASTER[split], family, jobs, index, 'opaque'):032x}"
    input_file = root / "inputs" / split / f"{opaque}.json"
    pool_file = root / "skeletons" / split / f"{opaque}.json"
    proof = root / "provenance" / split / f"{opaque}.json"
    if proof.is_file():
        old = json.loads(proof.read_bytes())
        if (
            old["recipe"] in (RECIPE, PREVIOUS_RECIPE)
            and input_file.is_file()
            and pool_file.is_file()
            and old["sha256"] == digest(input_file.read_bytes())
            and old["skeleton_sha256"] == digest(pool_file.read_bytes())
        ):
            if old["recipe"] == RECIPE:
                return old
            p = load_instance(input_file)
            prefix = [
                PoolEntry(tuple(row["ms"]), row["source"], row["step"])
                for row in json.loads(pool_file.read_bytes())[:4]
            ]
            assert len(prefix) == 4 and all(x.source != "rule_mid" for x in prefix)
            earlier = old["skeleton_sha256"]
            changed = rule_snapshots(p, old["seeds"]["skeletons"], prefix)
            dump(pool_file, _validate_pool(BatchEngine(p), changed))
            old.update(
                recipe=RECIPE,
                skeleton_sha256=digest(pool_file.read_bytes()),
                earlier_pool_sha256=earlier,
            )
            dump(proof, old)
            return old
    attempts = []
    for attempt in range(5):
        try:
            problem, seeds = independent_instance(split, family, jobs, index, attempt)
        except ValueError as exc:
            attempts.append({"attempt": attempt, "reason": str(exc)})
            continue
        # Physical acceptance before any candidate or BILL4 comparison.
        engine = BatchEngine(problem)
        serial_ms = tuple(
            next(
                (m, d)
                for m in problem.eligible(2 * i)
                for d in problem.eligible(2 * i + 1, problem.instances[m].region)
            )[s]
            for i in range(jobs)
            for s in (0, 1)
        )
        serial = engine.build_witnesses(serial_ms)
        best = serial.fastest
        if best is None:
            attempts.append({"attempt": attempt, "reason": "physical witness unavailable"})
            continue
        exact = evaluate(problem, serial.genotype, Schedule(tuple(best["starts"])))
        if not exact.feasible:
            attempts.append({"attempt": attempt, "reason": "physical witness rejected by exact"})
            continue
        break
    else:
        raise RuntimeError(f"Input validation retries exhausted: {split} {family} {jobs} {index}")
    # A bad tournament/pool is an engineering error. It does not trigger
    # instance substitution or select an easier instance.
    pool = skeleton_pool(problem, seeds["skeletons"])
    validated = _validate_pool(engine, pool)
    input_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = input_file.with_suffix(".tmp")
    save_instance(problem, tmp)
    tmp.replace(input_file)
    dump(pool_file, validated)
    raw = input_file.read_bytes()
    parsed = json.loads(raw)
    receipt = {
        "recipe": RECIPE,
        "opaque": opaque,
        "split": split,
        "jobs": jobs,
        "family": family,
        "index": index,
        "seeds": seeds,
        "rejected": attempts,
        "input": input_file.relative_to(root).as_posix(),
        "skeletons": pool_file.relative_to(root).as_posix(),
        "sha256": digest(raw),
        "skeleton_sha256": digest(pool_file.read_bytes()),
        "physical_sha256": physical_fingerprint(parsed),
        "coarse_sha256": physical_fingerprint(parsed, coarse=True),
        "skeleton_source_counts": dict(Counter(e.source for e in pool)),
    }
    dump(proof, receipt)
    return receipt


def _public_sets(dev: Path, frozen: Path) -> tuple[dict[str, tuple[set[str], set[str]]], set[str]]:
    manifest = json.loads((frozen / "manifest.json").read_bytes())
    groups: dict[str, tuple[set[str], set[str]]] = {
        name: (set(), set()) for name in ("contract_28", "dev_30", "paired_36", "trace_12")
    }
    blind = set()
    for item in manifest["inventory"]:
        relative = Path(item["path"])
        label = relative.parts[0]
        if label == "blind_90":
            blind.add(item["sha256"])
            continue
        if label not in groups or len(relative.parts) != 2 or relative.suffix != ".json":
            raise AssertionError("Unexpected public inventory route")
        home = dev if label in ("contract_28", "dev_30") else frozen
        data = (home / relative).read_bytes()
        sha = digest(data)
        assert sha == item["sha256"]
        groups[label][0].add(sha)
        groups[label][1].add(physical_fingerprint(json.loads(data)))
    assert len(blind) == 90
    assert {k: len(v[0]) for k, v in groups.items()} == {
        "contract_28": 28,
        "dev_30": 30,
        "paired_36": 36,
        "trace_12": 12,
    }
    return groups, blind


def _index_and_audit(
    root: Path,
    out: Path,
    records: list[dict[str, Any]],
    dev: Path,
    frozen: Path,
) -> None:
    sets, blind = _public_sets(dev, frozen)
    fields = ("sha256", "physical_sha256")
    by_split = {s: [r for r in records if r["split"] == s] for s in MASTER}
    unique = {k: {f: {r[f] for r in rows} for f in fields} for k, rows in by_split.items()}
    intersections = {
        s: {
            name: {
                "byte": len(unique[s]["sha256"] & v[0]),
                "physical": len(unique[s]["physical_sha256"] & v[1]),
            }
            for name, v in sets.items()
        }
        for s in MASTER
    }
    for s in MASTER:
        intersections[s]["blind_sha_only"] = {"byte": len(unique[s]["sha256"] & blind)}
    between = {k: len(unique["train"][k] & unique["validation"][k]) for k in fields}
    within = {s: {k: len(by_split[s]) - len(unique[s][k]) for k in fields} for s in MASTER}
    near = {}
    for split, rows in by_split.items():
        counts = Counter(r["coarse_sha256"] for r in rows)
        by_cell = Counter(f"F{r['family']:02}_{r['jobs']}" for r in rows)
        expected = Counter(
            {
                f"F{f:02}_{n}": 100 if split == "train" else 10
                for f in range(1, 11)
                for n in (50, 100, 200)
            }
        )
        assert by_cell == expected
        near[split] = {
            "count": sum(n for n in counts.values() if n > 1),
            "denominator": len(rows),
            "per_cell": {
                k: sum(
                    counts[r["coarse_sha256"]] > 1
                    for r in rows
                    if f"F{r['family']:02}_{r['jobs']}" == k
                )
                for k in by_cell
            },
        }
    assert set(r["seeds"]["task"] for r in records).__len__() == len(records)
    assert not any(between.values()) and not any(v for d in within.values() for v in d.values())
    assert not any(v for d in intersections.values() for c in d.values() for v in c.values())
    report = {
        "recipe": RECIPE,
        "counts": {s: len(rs) for s, rs in by_split.items()},
        "public_collision_counts": intersections,
        "cross_split_collisions": between,
        "within_split_collisions": within,
        "input_rejections": sum(len(r["rejected"]) for r in records),
        "coarse_near_duplicate": near,
        "coarse_definition": "same canonical bins: release/tariff edges 90s, duration/KV 20s, "
        "compute 0.05, VRAM 1GB, TOU 0.10, demand rate 0.10, power 0.05kW",
        "anonymous_blind_hash_count": len(blind),
        "blind_file_reads": 0,
        "sources": dict(
            Counter(
                source
                for r in records
                for source, count in r["skeleton_source_counts"].items()
                for _ in range(count)
            )
        ),
    }
    dump(out / "leakage_audit.json", report)
    keys = ("opaque", "jobs", "input", "skeletons", "sha256", "skeleton_sha256")
    dump(
        root / "train_index.json",
        {
            "recipe": RECIPE,
            "splits": {s: [{k: r[k] for k in keys} for r in rs] for s, rs in by_split.items()},
            "master_namespaces": MASTER,
        },
    )


def main() -> None:
    """Resume per-record preparation, then freeze the full audited index."""
    parser = argparse.ArgumentParser()
    for arg in ("data", "out", "dev", "frozen"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    tasks = [
        (args.data, s, f, n, i)
        for s in MASTER
        for i in range(100 if s == "train" else 10)
        for f in range(1, 11)
        for n in (50, 100, 200)
    ]
    records = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(_make, tasks, chunksize=1):
            records.append(record)
            if len(records) % 50 == 0:
                print(
                    "prepared",
                    len(records),
                    "of",
                    len(tasks),
                    "wall seconds",
                    round(perf_counter() - start),
                    flush=True,
                )
    _index_and_audit(args.data, args.out, records, args.dev, args.frozen)
    print("DATA & LEAKAGE ACCEPTED", len(records), flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
