"""Read-only frozen-training calibration, BC support, and pinned CPU throughput probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch
from train_ms_ppo import configure_torch, init_model, load_episode

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.data import derive, indexed_entries
from geo_llm_scheduler.neural_timing.ms_policy import KINDS, NAMES, WORK_NAMES, MSProposer
from geo_llm_scheduler.neural_timing.ms_ppo import Batch, WorkScale, bc_step, guarded_search
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal, StateTrigger
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial

SIZES = (50, 100, 200)
SEED = 409937


def samples(root: Path, split: str, count: int) -> dict[int, list[dict[str, Any]]]:
    """Pick an explicit seed-stratified sample of the frozen split."""
    rng = random.Random(derive(SEED, split))
    entries = indexed_entries(root, split)
    return {n: rng.sample([row for row in entries if row["jobs"] == n], count) for n in SIZES}


def rank(values: np.ndarray) -> np.ndarray:
    """Rank values with averaged exact ties."""
    return np.asarray([np.sum(values < x) + (np.sum(values == x) + 1) / 2 for x in values])


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    scales = np.maximum(1.0, abs(x).mean(0))
    features = x / scales
    coef = np.zeros(x.shape[1])
    coef[0] = 0.005
    prediction = features @ coef
    for _ in range(150):
        for i in range(len(coef)):
            col = features[:, i]
            denominator = col @ col
            if denominator > 0.0:
                value = max(
                    1e-9 if i == 0 else 0.0, coef[i] + (col @ (y - prediction)) / denominator
                )
                prediction += col * (value - coef[i])
                coef[i] = value
    return coef / scales


def calibrate(args: argparse.Namespace) -> None:
    """Fit coefficients on train, evaluate paired CPU rank correlation on validation."""
    model = init_model(SEED, torch.device("cpu"))
    scorer = model.scorer()
    train = samples(args.data, "train", args.calibration_cases)
    validation = samples(args.data, "validation", args.validation_cases)
    default = WorkScale((1.0,) * len(WORK_NAMES), 32.0)
    payload = {}
    for n in SIZES:
        data = {}
        for split, rows in (("train", train[n]), ("validation", validation[n])):
            work: list[tuple[int, ...]] = []
            times: list[float] = []
            repeats: list[tuple[float, float]] = []
            for i, row in enumerate(rows):
                seed = derive(SEED, split, n, i)
                fixed = load_episode(
                    (args.data, split, row, seed, scorer, "teacher", args.draws, default)
                )
                replay = load_episode(
                    (args.data, split, row, seed, scorer, "teacher", args.draws, default)
                )
                if (
                    fixed.work != replay.work
                    or fixed.outcomes != replay.outcomes
                    or fixed.rewards != replay.rewards
                ):
                    raise AssertionError("Exact trajectories changed during paired timing")
                work.extend(fixed.work[1:])
                times.extend(
                    (a + b) / 2 for a, b in zip(fixed.seconds[1:], replay.seconds[1:], strict=True)
                )
                repeats.extend(zip(fixed.seconds[1:], replay.seconds[1:], strict=True))
            data[split] = (np.asarray(work, dtype=np.float64), np.asarray(times), repeats)
        x, y, _ = data["train"]
        coef = _fit(x, y)
        test, actual, repeats = data["validation"]
        predicted = test @ coef
        correlation = float(np.corrcoef(rank(predicted), rank(actual))[0, 1])
        if not np.isfinite(correlation):
            raise ValueError("No calibration rank variation")
        payload[str(n)] = dict(
            coefficients=coef.tolist(),
            reference=float(np.median(x @ coef)),
            validation_spearman=correlation,
            validation_work=test.tolist(),
            validation_s=actual.tolist(),
            validation_paired_s=repeats,
            train_blocks=len(x),
            time_units="isolated seconds",
        )
        print(n, "heldout rho", correlation, "coefficients", coef, flush=True)
    dump(
        args.out / "work_calibration.json",
        dict(
            index_sha256=hashlib.sha256((args.data / "train_index.json").read_bytes()).hexdigest(),
            seed=SEED,
            columns=WORK_NAMES,
            sizes=payload,
        ),
    )


def cover(args: argparse.Namespace) -> None:
    """Measure teacher opportunities/labels and validation actor probabilities."""
    model = init_model(SEED, torch.device("cpu"))
    device = torch.device("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    train = samples(args.data, "train", args.calibration_cases)
    valid = samples(args.data, "validation", args.validation_cases)
    scales = json.loads((args.out / "work_calibration.json").read_bytes())["sizes"]
    coverage = {}
    validation = {}
    for n in SIZES:
        row = scales[str(n)]
        scale = WorkScale(tuple(row["coefficients"]), row["reference"])
        examples = [
            load_episode(
                (
                    args.data,
                    "train",
                    r,
                    derive(SEED, "BC", i, n),
                    model.scorer(),
                    "teacher",
                    args.draws,
                    scale,
                )
            )
            for i, r in enumerate(train[n])
        ]
        count: Counter[str] = Counter()
        for example in examples:
            count.update(example.coverage)
        coverage[n] = dict(count)
        batch = Batch(examples, device, labels=True)
        for _ in range(4):
            bc_step(model, optimizer, batch)
    for n in SIZES:
        row = scales[str(n)]
        scale = WorkScale(tuple(row["coefficients"]), row["reference"])
        means: dict[str, list[float]] = {}
        for i, r in enumerate(valid[n]):
            scorer = model.scorer()
            ex = load_episode(
                (
                    args.data,
                    "validation",
                    r,
                    derive(SEED, "BC-validation", i, n),
                    scorer,
                    "actor",
                    args.draws,
                    scale,
                )
            )
            for action in ex.actions:
                logits = scorer(ex.features[action.block])
                for offset, head, names in (
                    (0, action.heads[0], NAMES),
                    (len(NAMES), action.heads[1], KINDS),
                ):
                    scores = logits[[offset + index for index in head.legal]]
                    weights = np.exp(scores - max(scores))
                    for index, p in zip(head.legal, weights / sum(weights), strict=True):
                        means.setdefault(names[index], []).append(float(p))
        validation[n] = {
            k: dict(conditional_mean=float(np.mean(v)), observations=len(v), minimum=min(v))
            for k, v in means.items()
        }
        print(n, {k: coverage[n].get(f"operator_label/{k}", 0) for k in KINDS[5:]}, flush=True)
    dump(args.out / "bc_coverage.json", dict(training=coverage, validation=validation))
    torch.save({"model": model.state_dict()}, args.out / "bench_policy.pt")


def benchmark(args: argparse.Namespace) -> None:
    """Compare repeatable streams, paired on the same fixed physical core."""
    model = init_model(SEED, torch.device("cpu"))
    model.load_state_dict(
        torch.load(args.out / "bench_policy.pt", map_location="cpu", weights_only=True)["model"]
    )
    train = samples(args.data, "train", 3)
    payload = {}
    for n in SIZES:
        rows = []
        for i, r in enumerate(train[n]):
            input_path = args.data / r["input"]
            if (
                input_path.resolve().relative_to(args.data.resolve()).parts[:2]
                != ("inputs", "train")
                or hashlib.sha256(input_path.read_bytes()).hexdigest() != r["sha256"]
            ):
                raise ValueError("Invalid benchmark input")
            problem = load_instance(input_path)
            seed = derive(SEED, n, i)
            timings: dict[str, list[tuple[float, int]]] = {}
            actor_work = []
            for order in (("base", "policy"), ("policy", "base")):
                for lane in order:
                    count = 0
                    start = 0.0

                    def observe(trace: dict[str, Any], front: list[tuple[float, float]]) -> None:
                        nonlocal count, start
                        if lane == "policy":
                            proposer.observe(trace, front)
                        count += 1
                        if count == 1:
                            start = perf_counter()

                    if lane == "base":
                        result = search_spatial(
                            problem,
                            seed,
                            180.0,
                            est_only=True,
                            optimize_est=True,
                            macro_selector=StateTrigger(),
                            protect_macro_parent_slots=True,
                            max_proposals=args.draws,
                            on_proposal=observe,
                            retain_proposal_trace=False,
                        )
                    else:

                        class TimedProposer(MSProposer):
                            def __call__(self, *call_args: Any, **call_kw: Any) -> SpatialProposal:
                                t = perf_counter()
                                answer = super().__call__(*call_args, **call_kw)
                                actor_work.append(perf_counter() - t)
                                return answer

                        proposer = TimedProposer(
                            model.scorer(), "actor", horizon=args.draws, collect=False
                        )
                        result = guarded_search(
                            problem,
                            seed,
                            proposer,
                            180.0,
                            max_proposals=args.draws,
                            on_proposal=observe,
                        )
                    elapsed = perf_counter() - start
                    assert count == args.draws and result["stop"] == "proposal_limit"
                    exact = result["counts"]["evaluated_skeletons"] - len(result["initialization"])
                    timings.setdefault(lane, []).append((elapsed, exact))
            a, b = (sum(t for t, _ in timings[lane]) / 2 for lane in ("base", "policy"))
            ar, br = (
                sum(exact for _, exact in timings[lane]) / sum(t for t, _ in timings[lane])
                for lane in ("base", "policy")
            )
            rows.append(
                dict(
                    sample=i,
                    increment_ms=(b - a) * 1000 / (args.draws - 1),
                    retained_draw=a / b,
                    retained_exact=br / ar,
                    policy_ms=float(np.mean(actor_work)) * 1000,
                    timings=timings,
                )
            )
        payload[n] = dict(
            rows=rows,
            increment_ms=median(r["increment_ms"] for r in rows),
            retained_draw=median(r["retained_draw"] for r in rows),
            retained_exact=median(r["retained_exact"] for r in rows),
            policy_ms=median(r["policy_ms"] for r in rows),
        )
        print(n, {k: v for k, v in payload[n].items() if k != "rows"}, flush=True)
    dump(args.out / "cpu_throughput.json", payload)


def main() -> None:
    """Run the selected evidence generator with one CPU worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "cover", "benchmark"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=160)
    parser.add_argument("--calibration-cases", type=int, default=6)
    parser.add_argument("--validation-cases", type=int, default=4)
    args = parser.parse_args()
    if args.draws < 64:
        parser.error("At least two blocks required")
    configure_torch()
    args.out.mkdir(parents=True, exist_ok=True)
    {"calibrate": calibrate, "cover": cover, "benchmark": benchmark}[args.mode](args)


if __name__ == "__main__":
    main()
