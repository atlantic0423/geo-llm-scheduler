"""Calibrate Run 2 and generate exact-replay rule labels from the frozen train split."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from train_neural_timing import InputCache

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.neural_timing.actions import FLOW_WEIGHTS, catalogue
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.data import indexed_entries
from geo_llm_scheduler.neural_timing.rule_curve import rule_actions
from geo_llm_scheduler.neural_timing.run2 import WEIGHTS, budget, decode, relative_reward
from geo_llm_scheduler.neural_timing.trainer import rewards


def samples(
    cache: InputCache, jobs: int, limit: int
) -> Iterator[tuple[BatchEngine, NativeWitnesses]]:
    """Read the first frozen training instances and visit all six skeletons."""
    cache.prepare(jobs)
    for i in range(min(limit, len(cache.entries[jobs]))):
        for j in range(6):
            yield cache.get((jobs, i, j))


def calibrate(cache: InputCache) -> dict[str, object]:
    """Certify fixed sparse perturbations and freeze robust scale and fallback loss."""
    rng = np.random.default_rng(2026113004)
    perturbations = []
    verified = 0
    strict = {"starts": 0.0, "flow": 0.0, "bill": 0.0}
    counts = {"single": 0, "multiple": 0, "fallback": 0}
    for jobs in (50, 100, 200):
        for engine, group in samples(cache, jobs, 16):
            est = group.fastest
            assert est is not None
            n = group.problem.operation_count
            options = catalogue(group)
            ids = np.zeros((10, n), dtype=np.int64)
            fraction = np.zeros_like(ids, dtype=float)
            valid = np.flatnonzero(options.valid[:, 1:].any(-1))
            for j in range(1, 9):
                count = min(1 if j <= 4 else (2 if j <= 6 else 4), len(valid))
                for op in rng.choice(valid, count, replace=False):
                    ids[j, op] = rng.choice(np.flatnonzero(options.valid[op, 1:]) + 1)
                    fraction[j, op] = rng.uniform(0, 0.15) if j % 2 else 0.0
            active = np.flatnonzero(ids[1])
            if len(active):
                ids[-1] = ids[1]
                fraction[-1, active] = 1e9
            one = decode(engine, group, options, ids, fraction, workers=1)
            eight = decode(engine, group, options, ids, fraction, workers=8, verify="all")
            for field in ("starts", "flows", "bills", "fell_back"):
                assert np.array_equal(one[field], eight[field]), field
            exact = engine.certify_row(group, eight, 0)
            strict["starts"] = max(
                strict["starts"], float(np.abs(eight["starts"][0] - est["starts"]).max())
            )
            strict["flow"] = max(strict["flow"], abs(exact.evaluation.flow - est["flow"]))
            strict["bill"] = max(strict["bill"], abs(exact.evaluation.bill - est["bill"]))
            exact_zero = relative_reward(group, eight, np.zeros(10), 1, 1)[0]
            assert exact_zero == 0 and not eight["fell_back"][0]
            verified += 1
            counts["fallback"] += int(eight["fell_back"][-1])
            for idx in range(1, 9):
                if not eight["fell_back"][idx]:
                    size = int(np.count_nonzero(ids[idx]))
                    if size:
                        counts["single" if size == 1 else "multiple"] += 1
                        perturbations.append(
                            (group, float(eight["flows"][idx]), float(eight["bills"][idx]))
                        )
    assert verified == 288 and max(strict.values()) == 0.0 and min(counts.values()) > 0
    values = []
    for g, f, b in perturbations:
        est = g.fastest
        assert est is not None
        values.append((f / est["flow"] - 1, b / est["bill"] - 1))
    deltas = np.asarray(values)
    scale = [
        float(np.quantile(col[np.abs(col) > 1e-9], 0.75, method="linear"))
        for col in np.abs(deltas).T
    ]
    gamma = min(8.0, max(0.5, scale[0] / scale[1]))
    penalty = max(0.02, 2 * max(scale[0], gamma * scale[1]))
    qualifying = positive = 0
    new_gain, old_gain = [], []
    for group, f, b in perturbations:
        est = group.fastest
        assert est is not None
        if b >= est["bill"] - 1e-10 or f > 1.02 * est["flow"] + 1e-9:
            continue
        result = {
            "flows": np.full(len(WEIGHTS), f),
            "bills": np.full(len(WEIGHTS), b),
            "fell_back": np.zeros(len(WEIGHTS), dtype=bool),
        }
        control = {**result, "flows": np.full(len(WEIGHTS), est["flow"])}
        same_f_est = {**control, "bills": np.full(len(WEIGHTS), est["bill"])}
        relative = relative_reward(group, result, WEIGHTS, gamma, penalty)
        delta_new = relative_reward(group, control, WEIGHTS, gamma, penalty) - relative_reward(
            group, same_f_est, WEIGHTS, gamma, penalty
        )
        delta_old = rewards(group, control, WEIGHTS) - rewards(group, same_f_est, WEIGHTS)
        assert np.all(delta_new > 0)
        qualifying += 1
        positive += int((relative > 1e-9).sum())
        new_gain.extend(float(v) for v in delta_new)
        old_gain.extend(float(v) for v in delta_old)
    assert qualifying > 0 and positive > 0
    return {
        "verified_origin_count": verified,
        "origin_max_abs_errors": strict,
        "checks": counts,
        "perturbations": len(perturbations),
        "abs_nonzero_q75": scale,
        "gamma": gamma,
        "fallback_penalty": penalty,
        "diagnostic": {
            "eligible_bill_saving_candidates": qualifying,
            "positive_preferences": positive,
            "fixed_flow_median_bill_signal_old": median(old_gain),
            "fixed_flow_median_bill_signal_new": median(new_gain),
            "flow_weight_1_old_flat": True,
        },
    }


def teacher(cache: InputCache, output: Path, gamma: float, penalty: float) -> dict[str, object]:
    """Generate a capped rule teacher and verify labels using the deployed student decoder."""
    summary: dict[str, object] = {}
    for jobs in (50, 100, 200):
        cap = budget(jobs, 2)
        count = len(cache.entries[jobs])
        labels = np.zeros((count, 6, len(WEIGHTS), jobs * 2), dtype=np.uint8)
        winners = []
        exact_count = positive_skeletons = positive_slots = exact_winners = 0
        total_unbounded = total_learnable = 0.0
        started = perf_counter()
        for i, (engine, group) in enumerate(samples(cache, jobs, count)):
            est = group.fastest
            assert est is not None
            n = group.problem.operation_count
            cat = catalogue(group)
            ref_ids = rule_actions(group, FLOW_WEIGHTS)
            ref = decode(engine, group, cat, ref_ids, np.zeros_like(ref_ids, dtype=float))
            caps = sorted({1, cap, min(4, cap), min(2, cap)})
            moves = np.concatenate(
                [np.zeros((1, n), dtype=np.int64)]
                + [rule_actions(group, WEIGHTS, cap=m) for m in caps]
            )
            out = decode(engine, group, cat, moves, np.zeros_like(moves, dtype=float))
            frontier = (out["flows"] <= 1.02 * est["flow"] + 1e-9) & ~out["fell_back"]
            original = (ref["flows"] <= 1.02 * est["flow"] + 1e-9) & ~ref["fell_back"]
            original_best = int(np.where(original, ref["bills"], np.inf).argmin())
            best = int(np.where(frontier, out["bills"], np.inf).argmin())
            original_gain = 1 - ref["bills"][original_best] / est["bill"]
            capped_gain = 1 - out["bills"][best] / est["bill"]
            if original_gain > 1e-10:
                winners.append(int(np.count_nonzero(ref_ids[original_best])))
                exact_winners += int(
                    any(np.array_equal(row, ref_ids[original_best]) for row in moves)
                )
                total_unbounded += original_gain
                total_learnable += capped_gain
            positive_skeletons += int(capped_gain > 1e-10)
            for slot, weight in enumerate(WEIGHTS):
                result = relative_reward(group, out, np.full(len(moves), weight), gamma, penalty)
                chosen = int(np.where(frontier, result, -np.inf).argmax())
                labels[i // 6, i % 6, slot] = moves[chosen]
                positive_slots += int(chosen != 0 and result[chosen] > 0)
            # Replay every distinct selected label through the same physical path.
            unique = np.unique(labels[i // 6, i % 6], axis=0)
            replay = decode(engine, group, cat, unique, np.zeros_like(unique, dtype=float))
            for ri, row in enumerate(unique):
                ix = int(np.flatnonzero((moves == row).all(-1))[0])
                assert replay["flows"][ri] == out["flows"][ix]
                assert replay["bills"][ri] == out["bills"][ix]
                assert np.array_equal(replay["starts"][ri], out["starts"][ix])
            # Independently certify the financially best label for every training MS.
            checked = engine.certify_row(group, out, best)
            assert abs(checked.evaluation.bill - out["bills"][best]) < 1e-9
            assert abs(checked.evaluation.flow - out["flows"][best]) < 1e-9
            exact_count += 1
            if (i + 1) % 1000 == 0:
                print("teacher", jobs, i + 1, flush=True)
        label_file = output / f"teacher_{jobs}.npz"
        np.savez_compressed(label_file, labels=labels)
        summary[str(jobs)] = {
            "skeletons": count * 6,
            "labels": count * 6 * len(WEIGHTS),
            "cap": cap,
            "positive_slots": positive_slots,
            "positive_skeletons": positive_skeletons,
            "exact_witnesses": exact_count,
            "positive_original": len(winners),
            "winner_q50_p90": np.quantile(winners, (0.5, 0.9)).tolist(),
            "identical_original_template_present": exact_winners,
            "relative_savings_retained": total_learnable / total_unbounded,
            "sha256": sha256(label_file.read_bytes()).hexdigest(),
            "seconds": perf_counter() - started,
        }
    return summary


def main() -> None:
    """Run calibration, or produce the complete frozen-train teacher labels."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--teacher-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    index_hash = sha256((args.data / "train_index.json").read_bytes()).hexdigest()
    entries = indexed_entries(args.data, "train")
    if not args.teacher_only:
        sample = [e for n in (50, 100, 200) for e in [r for r in entries if r["jobs"] == n][:16]]
        frozen = calibrate(InputCache(args.data, sample))
        frozen["train_index_sha256"] = index_hash
        dump(args.out / "run2_calibration.json", frozen)
        print("frozen calibration", frozen, flush=True)
    if not args.calibrate_only:
        import json

        frozen = json.loads((args.out / "run2_calibration.json").read_bytes())
        assert frozen["train_index_sha256"] == index_hash
        report = teacher(
            InputCache(args.data, entries), args.out, frozen["gamma"], frozen["fallback_penalty"]
        )
        dump(args.out / "run2_teacher.json", {"train_index_sha256": index_hash, "sizes": report})
        print("teacher complete", report, flush=True)


if __name__ == "__main__":
    main()
