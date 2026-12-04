"""Run the frozen, single-core Order B Gate 2 on training instances only."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
from run_order_b_stage_b0 import HERE, ROOT, publish, rng, sha
from run_order_b_stage_b02 import OUT as B02
from run_order_b_stage_b02 import THREADS, assign_core, git, key_ms, read

from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import NativeWitnesses
from geo_llm_scheduler.neural_timing.order_b_conflict import ConflictRepair
from geo_llm_scheduler.neural_timing.order_b_os import (
    OrderAudit,
    OrderEngine,
    OrderImprovement,
    Witness,
    best_at,
    explore,
    feasible,
    rule_witnesses,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.utils.numeric import TOL

OUT = ROOT / "outputs/order_b_os_learnability_gate_20261204"
TRAIN = ROOT / "outputs/neural_timing_train_v1"
WEIGHT = ROOT / "outputs/neural_timing_dev30_completion_20261202/deploy/assets/best_200.pt"
WEIGHT_HASH = "db604d6e2b6038c177200378abe582d2b9ccbd6ee7554538ef32131c9db5685c"
BASE = "301310514a09a7ad99723d0bb694248006017437"
FAMILIES = (8, 6, 7, 4)
SEEDS = (41001, 41002)
PREFIXES = (128, 256, 512, 1024)
ELITE_DEPTH = 2
MATERIAL = 0.02
ALPHA = 0.05

PROTOCOL = {
    "families": FAMILIES,
    "sample": "opaque ascending within family and size, skip first four at n=200, take six",
    "elite": "rule_mid step 5 and every bill4/bill4_retained; EST Pareto layer, Flow, bill, MS",
    "elite_depth": ELITE_DEPTH,
    "cap": "1.05 times minimum fastest EST of all original frozen candidates",
    "fixed_prefixes": PREFIXES,
    "seeds": SEEDS,
    "noise": {"window": 8, "alpha": 0.10, "sigma": 0.01, "groups_per_seed": 2, "K": 16},
    "wall": "each seed uses median of its two measured encoder+K16 construction/scoring totals",
    "practical_cny": MATERIAL,
    "sign_test_alpha": ALPHA,
    "gate": (
        "per instance use most conservative signed paired delta across seeds, with all its "
        "online MS roles contributing: require the same online MS to win in both seeds, "
        "use best positive role or worst nonpositive role; no-solution pairs are reported "
        "separately and do not count as CNY wins; family one-sided exact sign test with "
        "zero/practically tied pairs omitted and at least three stable-edit wins; "
        "compare rule + best of the two independent K16 groups for that seed + L2; "
        "passing families must pass against both fixed 128 and matched-clock, drop the largest "
        "sum of positive instance deltas before counting at least two remaining families"
    ),
}


def inputs() -> list[dict[str, Any]]:
    """Select by sealed identity and check only the chosen research inputs and skeletons."""
    path = TRAIN / "train_index.json"
    rows: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in read(path)["splits"]["train"]:
        mark = TRAIN / "provenance/train" / (row["opaque"] + ".json")
        prov = read(mark)
        assert all(prov[k] == v for k, v in row.items())
        assert prov["split"] == "train"
        if prov["family"] in FAMILIES and row["jobs"] in (100, 200):
            rows.setdefault((prov["family"], row["jobs"]), []).append(
                {
                    **row,
                    "family": prov["family"],
                    "index": prov["index"],
                    "provenance_sha": sha(mark),
                }
            )
    selected: list[dict[str, Any]] = []
    for family in FAMILIES:
        large = sorted(rows.get((family, 200), ()), key=lambda row: row["opaque"])
        small = sorted(rows.get((family, 100), ()), key=lambda row: row["opaque"])
        excluded = [row["opaque"] for row in large[:4]]
        eligible = (large[4:] + small)[:6]
        assert len(eligible) == 6
        for row in eligible:
            assert row["opaque"] not in excluded
            assert row["input"].startswith("inputs/train/")
            assert row["skeletons"].startswith("skeletons/train/")
            assert sha(TRAIN / row["input"]) == row["sha256"]
            assert sha(TRAIN / row["skeletons"]) == row["skeleton_sha256"]
            selected.append({**row, "excluded_200": excluded, "available_200": len(large)})
    assert len({row["sha256"] for row in selected}) == 24
    return selected


def _original(group: NativeWitnesses) -> Witness:
    row = group.fastest
    if row is None:
        raise AssertionError("Frozen candidate pool MS lost its EST witness")
    return Witness(
        tuple(row["order"]),
        row["flow"],
        row["bill"],
        row["horizon"],
        row["tou"],
        tuple(row["demand"]),
        "original_" + row["origin"],
        tuple(row["starts"]),
    )


def _queue(groups: dict[MS, NativeWitnesses]) -> list[tuple[MS, int]]:
    # Rank each MS by its best EST Pareto layer, then its fastest representative.
    points = {
        (point["flow"], point["bill"])
        for group in groups.values()
        for point in group.payload["frontier"]
    }
    layers = {}
    layer = 0
    while points:
        layer += 1
        nondominated = {
            (f, b)
            for f, b in points
            if not any(g <= f and c <= b and (g, c) != (f, b) for g, c in points)
        }
        layers.update(dict.fromkeys(nondominated, layer))
        points.difference_update(nondominated)
    ordered = []
    for ms, group in groups.items():
        front = group.payload["frontier"]
        rank = min(layers[p["flow"], p["bill"]] for p in front)
        ordered.append((rank, front[0]["flow"], front[0]["bill"], ms))
    return [(ms, rank) for rank, _, _, ms in sorted(ordered)]


def _summary(row: Witness | None) -> dict[str, Any] | None:
    return (
        None
        if row is None
        else {
            "flow": row.flow,
            "bill": row.bill,
            "horizon": row.horizon,
            "rule": row.rule,
        }
    )


def _serialized(row: Witness | None) -> dict[str, Any] | None:
    return None if row is None else asdict(row)


def _noise(
    engine: OrderEngine,
    ms: MS,
    cap: float,
    seed: int,
    group: int,
    opaque: str,
    rule: Witness | None,
    audit: OrderAudit,
) -> dict[str, Any]:
    r = rng("gate2-k16", opaque, seed, group)
    nr = np.random.default_rng(r.getrandbits(64))
    start = perf_counter()
    noise = nr.normal(0.0, 0.01, (15, len(ms)))
    orders = [engine.priority(ms, 0.10, 8, bias) for bias in ((), *noise)]
    valid = [o for o in orders if o is not None]
    scored = iter(engine.score(ms, valid))
    rows = [next(scored) if o is not None else None for o in orders]
    milliseconds = (perf_counter() - start) * 1000
    assert orders[0] == (None if rule is None else rule.order) or (rule is None and rows[0] is None)
    prior_cap = [row for row in rows if row is not None]
    winner = best_at(prior_cap, cap)
    for row in prior_cap:
        if row is winner or abs(row.flow - cap) <= 10 * TOL.time:
            checked = audit.certify(engine, ms, row)
            if row is winner:
                winner_exact = checked
    return {
        "group": group,
        "ms": milliseconds,
        "feasible": sum(feasible(row, cap) for row in rows),
        "row_scores": [_summary(row) for row in rows],
        "winner": None if winner is None else _serialized(winner_exact),
    }


def _search(
    engine: OrderEngine,
    ms: MS,
    starts: Sequence[Witness],
    cap: float,
    opaque: str,
    seed: int,
    audit: OrderAudit,
    budget_ms: float | None = None,
) -> dict[str, Any]:
    begin = perf_counter()
    deadline = None if budget_ms is None else begin + budget_ms / 1000
    improvements: list[tuple[float, OrderImprovement]] = []
    batches: list[tuple[float, int]] = []
    prefixes: dict[int, dict[str, Any]] = {}
    winners: dict[int, Witness | None] = {}

    def on_prefix(requested: int, actual: int, winner: Witness | None, digest: str) -> None:
        prefixes[requested] = {
            "completed": actual,
            "ms": (perf_counter() - begin) * 1000,
            "digest": digest,
        }
        winners[requested] = winner

    def on_improvement(event: OrderImprovement) -> None:
        improvements.append(((perf_counter() - begin) * 1000, event))

    def on_scored(count: int) -> None:
        batches.append(((perf_counter() - begin) * 1000, count))

    def stopped() -> bool:
        return deadline is not None and perf_counter() >= deadline

    result = explore(
        engine,
        ms,
        starts,
        cap,
        rng("gate2-l2", opaque, seed),
        audit,
        early=128,
        full=1024,
        extra_prefixes=PREFIXES[1:],
        on_prefix=on_prefix,
        on_improvement=on_improvement,
        on_scored=on_scored if deadline is not None else None,
        stop=stopped if deadline is not None else None,
    )
    elapsed = (perf_counter() - begin) * 1000
    certified: dict[tuple[int, ...], Witness] = {}

    def checked(row: Witness | None) -> Witness | None:
        if row is None:
            return None
        if row.order not in certified:
            certified[row.order] = audit.certify(engine, ms, row)
        return certified[row.order]

    trace = []
    for ms_elapsed, event in improvements:
        win = checked(event.winner)
        assert win is not None
        trace.append(
            {
                "step": event.step,
                "wall_ms": ms_elapsed,
                "lane": event.lane,
                "edit": event.edit,
                "parent": _serialized(checked(event.parent)),
                "previous": _summary(event.previous),
                "winner": _serialized(win),
            }
        )
    result_out = {
        "completed": result.completed,
        "status": result.status,
        "attempts": result.attempted_proposals,
        "boundary_checks": result.boundary_checks,
        "wall_ms": elapsed,
        "trace": trace,
    }
    if budget_ms is not None:
        on_time = [event.winner for wall_ms, event in improvements if wall_ms <= budget_ms]
        last = on_time[-1] if on_time else best_at(starts, cap)
        return {
            **result_out,
            "deadline_ms": budget_ms,
            "winner": _serialized(checked(last)),
            "completed_on_time": max((n for ms, n in batches if ms <= budget_ms), default=0),
            "batches": batches,
        }
    assert result.completed == 1024, result
    for prefix, witness in winners.items():
        prefixes[prefix]["winner"] = _serialized(checked(witness))
    return {**result_out, "prefixes": prefixes}


def _model() -> tuple[Any, int]:
    from geo_llm_scheduler.neural_timing.model import TimingPolicy

    assert sha(WEIGHT) == WEIGHT_HASH
    torch = import_module("torch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    ckpt = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    model = TimingPolicy()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, int(ckpt["settings"]["run2_caps"]["200"])


def _encode_samples(model: Any, features: dict[str, Any]) -> list[float]:
    torch = import_module("torch")
    values = []
    with torch.inference_mode():
        for _ in range(9):
            start = perf_counter()
            tokens = model.encode(features)
            # Deterministic scalar projection represents a warm OS bias head.
            _ = tokens.sum(dim=-1)
            values.append((perf_counter() - start) * 1000)
    return values[1:]


def _evaluate_ms(
    engine: OrderEngine,
    group: NativeWitnesses,
    cap: float,
    sample: dict[str, Any],
    model: Any,
) -> dict[str, Any]:
    from geo_llm_scheduler.neural_timing.features import collate_features

    ms = group.genotype.ms
    audit = OrderAudit()
    start = perf_counter()
    rules, rule_times = rule_witnesses(engine, ms, audit)
    original = audit.certify(engine, ms, _original(group))
    rule_wall = (perf_counter() - start) * 1000
    starts = [original, *(r for r in rules.values() if r is not None)]
    start = perf_counter()
    features, _ = collate_features([group])
    feature_ms = (perf_counter() - start) * 1000
    encoder = _encode_samples(model, features)
    result: dict[str, Any] = {}
    for i, seed in enumerate(SEEDS):
        noise = [
            _noise(engine, ms, cap, seed, g, sample["opaque"], rules["window_8"], audit)
            for g in range(2)
        ]
        for j, item in enumerate(noise):
            item["encoder_ms"] = median(encoder[i * 4 + j * 2 : i * 4 + j * 2 + 2])
            item["neural_k16_proxy_ms"] = item["encoder_ms"] + item["ms"]
        fixed = _search(engine, ms, starts, cap, sample["opaque"], seed, audit)
        matched = _search(
            engine,
            ms,
            starts,
            cap,
            sample["opaque"],
            seed,
            audit,
            median(item["neural_k16_proxy_ms"] for item in noise),
        )
        result[str(seed)] = {"noise": noise, "l2": fixed, "matched": matched}
    assert audit.maximum == 0.0, asdict(audit)
    return {
        "ms": ms,
        "rules": {name: _serialized(row) for name, row in rules.items()},
        "original": _serialized(original),
        "rules_winner": _serialized(best_at(starts, cap)),
        "rule_total_research_ms": rule_wall,
        "rule_native_construction_scoring_ms": (
            sum(rule_times.values()) - rule_times["zero_target"]
        ),
        "feature_collation_ms": feature_ms,
        "encoder_samples_ms": encoder,
        "seeds": result,
        "audit": asdict(audit),
    }


def _case(sample: dict[str, Any], model: Any) -> dict[str, Any]:
    p = load_instance(TRAIN / sample["input"])
    engine = OrderEngine(p)
    pool = read(TRAIN / sample["skeletons"])
    groups = {tuple(x["ms"]): engine.build_witnesses(tuple(x["ms"])) for x in pool}
    assert len(groups) == len(pool)
    base_audit = OrderAudit()
    pool_witnesses = {
        ms: base_audit.certify(engine, ms, _original(group)) for ms, group in groups.items()
    }
    assert base_audit.maximum == 0.0, asdict(base_audit)
    cap = 1.05 * min(w.flow for w in pool_witnesses.values())
    eligible = {
        tuple(x["ms"]): groups[tuple(x["ms"])]
        for x in pool
        if x["source"] in {"bill4", "bill4_retained"}
        or (x["source"] == "rule_mid" and x["step"] == 5)
    }
    assert len(eligible) >= 2
    original_ms = _queue(eligible)[0][0]
    repairer = ConflictRepair(p, compiled=True)
    repairer.repair(original_ms, allow_a=False, allow_b=True)
    begin = perf_counter()
    repaired = repairer.repair(original_ms, allow_a=False, allow_b=True)
    repair_ms = (perf_counter() - begin) * 1000
    assert repaired == ConflictRepair(p).repair(original_ms, allow_a=False, allow_b=True)
    repaired_ms = repaired.ms
    repaired_group = groups.get(repaired_ms)
    if repaired_group is None:
        repaired_group = engine.build_witnesses(repaired_ms)
    queue = _queue({**eligible, repaired_ms: repaired_group})
    full_queue = _queue({**groups, repaired_ms: repaired_group})
    rank = {ms: i for i, (ms, _) in enumerate(queue, 1)}
    full_rank = {ms: i for i, (ms, _) in enumerate(full_queue, 1)}
    evaluated: dict[MS, dict[str, Any]] = {}
    roles = []
    for name, ms in (("elite_original", original_ms), ("v2_intra_b", repaired_ms)):
        if ms not in evaluated:
            group = engine.extract_est_features(ms)
            assert group.fastest == (groups.get(ms) or repaired_group).fastest
            evaluated[ms] = _evaluate_ms(engine, group, cap, sample, model)
        roles.append(
            {
                "role": name,
                "online_rank": rank[ms],
                "all_pool_rank": full_rank[ms],
                "online": rank[ms] <= ELITE_DEPTH,
                "ms_sha256": key_ms(ms),
            }
        )
    return {
        "sample": sample,
        "online_cap": cap,
        "repair": asdict(repaired) | {"hot_call_ms": repair_ms},
        "queue": [
            {
                "ms_sha256": key_ms(ms),
                "layer": layer,
                "fastest": _summary(_original((eligible.get(ms) or repaired_group))),
            }
            for ms, layer in queue
        ],
        "pool": [{**x, "fastest": _serialized(pool_witnesses[tuple(x["ms"])])} for x in pool],
        "roles": roles,
        "same_ms": original_ms == repaired_ms,
        "cells": {key_ms(ms): row for ms, row in evaluated.items()},
        "pool_audit": asdict(base_audit),
    }


def main() -> None:
    """Run or resume the core-bound protocol, with one atomic file per training instance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("os", "t1"), required=True)
    args = parser.parse_args()
    assign_core()
    assert os.environ.get("NUMBA_NUM_THREADS") == "1"
    module = import_module("_neural_timing")
    native = HERE / "build/order_b_native/_neural_timing.cp312-win_amd64.pyd"
    assert module.__file__ is not None and Path(module.__file__).resolve() == native.resolve()
    expected = read(B02 / "RUN_IDENTITY.json")
    assert sha(native) == expected["native_sha256"] and expected["commit"] == BASE
    assert git("merge-base", "HEAD", BASE) == BASE
    model, cap = _model()
    if args.part == "t1":
        from order_b_gate2_handoff import run

        run(model, cap)
        return
    selected = inputs()
    identity = {
        "protocol": PROTOCOL,
        "samples": selected,
        "base": BASE,
        "source_commit": git("rev-parse", "HEAD"),
        "native_sha256": sha(native),
        "source": {
            path: sha(HERE / path)
            for path in (
                "scripts/run_order_b_gate2.py",
                "src/geo_llm_scheduler/neural_timing/order_b_os.py",
            )
        },
        "index_sha256": sha(TRAIN / "train_index.json"),
        "encoder_checkpoint_sha256": WEIGHT_HASH,
        "cpu": 4,
        "threads": {key: os.environ[key] for key in (*THREADS, "NUMBA_NUM_THREADS")},
        "versions": {
            "python": sys.version.split()[0],
            **{package: version(package) for package in ("numpy", "numba", "torch")},
        },
    }
    path = OUT / "PROTOCOL.json"
    if path.exists():
        assert read(path) == json.loads(json.dumps(identity))
    else:
        publish(path, identity)
    for sample in selected:
        opaque = sample["opaque"]
        path = OUT / "cases" / (opaque + ".json")
        if not path.exists():
            item = _case(sample, model)
            publish(path, item)
        else:
            item = read(path)
            assert item["sample"] == sample
        print(sample["family"], opaque, item["roles"], flush=True)


if __name__ == "__main__":
    main()
