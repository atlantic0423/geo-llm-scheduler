"""Formal single-device training entry, deliberately separate from bounded smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.data import derive, indexed_entries
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.trainer import device_microbatch, inference, training_loss

MASTER = 2026113003
CURRICULUM = (50, 50, 100, 100, 100, 200, 200, 200, 200, 200)


def _input(root: Path, row: dict[str, Any], rng: random.Random):
    problem = load_instance(root / row["input"])
    pool = json.loads((root / row["skeletons"]).read_bytes())
    engine = BatchEngine(problem)
    return engine, engine.extract_est_features(tuple(rng.choice(pool)["ms"]))


def _validate(
    model: TimingPolicy, root: Path, rows: list[dict[str, Any]], device: torch.device, size: int
) -> float:
    model.eval()
    improvements = []
    rng = random.Random(MASTER)
    for row in rows:
        if row["jobs"] != size:
            continue
        engine, group = _input(root, row, rng)
        best = group.fastest
        assert best is not None
        out = inference(model, engine, group, device)
        affordable = out["bills"][out["flows"] <= 1.02 * best["flow"]]
        improvements.append(1.0 - float(affordable.min()) / max(1e-12, best["bill"]))
    model.train()
    return float(np.median(improvements))


def main() -> None:
    """Run the approved future curriculum with atomic resumable checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--trajectories", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-formal-training", action="store_true")
    args = parser.parse_args()
    if not args.confirm_formal_training:
        parser.error("Formal training is a separate phase. Explicit authorization flag required.")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Formal entry requires an available CUDA GPU")
    if args.trajectories < 2 or (args.microbatch is not None and args.microbatch < 1):
        parser.error("Invalid trajectory count or microbatch")
    byte_count = torch.cuda.get_device_properties(device).total_memory
    batch_size = args.microbatch or device_microbatch(byte_count / 2**30)
    train = indexed_entries(args.data, "train")
    validation = indexed_entries(args.data, "validation")
    if len(train) != 3000 or len(validation) != 300:
        raise ValueError("Formal data must contain exactly 3000/300 prepared instances")
    for row in (*train, *validation):
        for path_key, sha_key in (("input", "sha256"), ("skeletons", "skeleton_sha256")):
            value = hashlib.sha256((args.data / row[path_key]).read_bytes()).hexdigest()
            if value != row[sha_key]:
                raise ValueError(f"Data SHA mismatch for {row['opaque']}")
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in train:
        buckets[r["jobs"]].append(r)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(MASTER)
        model = TimingPolicy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "latest.pt"
    index_hash = hashlib.sha256((args.data / "train_index.json").read_bytes()).hexdigest()
    settings = {
        "index_sha256": index_hash,
        "trajectories": args.trajectories,
        "curriculum": list(CURRICULUM),
    }
    if target.exists() and not args.resume:
        raise ValueError("Use --resume or an empty training output directory")
    next_epoch = 0
    scale = 0.1
    history = []
    best_validation: dict[int, float] = {}
    if args.resume:
        state = torch.load(target, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Checkpoint and training settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        next_epoch, state_scale = state["next_epoch"], state["scale"]
        scale = float(state_scale)
        history = state["history"]
        best_validation = state["best_validation"]
        batch_size = min(batch_size, state["microbatch"])
    model.train()
    rng = random.Random()
    for epoch in range(next_epoch, len(CURRICULUM)):
        now = time.perf_counter()
        size = CURRICULUM[epoch]
        rng.seed(derive(MASTER, "epoch", epoch))
        main_rows = list(buckets[size])
        rng.shuffle(main_rows)
        smaller = sorted(k for k in buckets if k < size)
        batches = [main_rows[i : i + 4] for i in range(0, len(main_rows), 4)]
        if smaller:
            # One replay update after each three current-size updates.
            replay = []
            for i, batch in enumerate(batches, 1):
                replay.append(batch)
                if i % 3 == 0:
                    replay.append(rng.sample(buckets[rng.choice(smaller)], 4))
            batches = replay
        rolling = []
        torch.cuda.reset_peak_memory_stats(device)
        for step, rows in enumerate(batches):
            items = [_input(args.data, r, rng) for r in rows]
            while True:
                optimizer.zero_grad(set_to_none=True)
                try:
                    metrics = []
                    for offset in range(0, len(items), batch_size):
                        group = items[offset : offset + batch_size]
                        loss, m = training_loss(
                            model,
                            group,
                            device=device,
                            seed=derive(MASTER, epoch, step, offset) % (2**63),
                            entropy=0.01 * (0.1 ** (epoch / (len(CURRICULUM) - 1))),
                            scale=scale,
                            trajectories=args.trajectories,
                            audit=step % 100 == 0,
                        )
                        (loss * (len(group) / len(items))).backward()
                        metrics.append(m)
                except torch.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    if batch_size <= 1:
                        raise
                    batch_size //= 2
                    torch.cuda.empty_cache()
                    continue
                # Retry only the backward accumulation. A failed optimizer
                # update can have partially advanced momentum state.
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scale = 0.95 * scale + 0.05 * float(np.mean([m["spread"] for m in metrics]))
                rolling.extend(metrics)
                break
        val = _validate(model, args.data, validation, device, size)
        record = {
            "epoch": epoch,
            "jobs": size,
            "microbatch": batch_size,
            "elapsed_seconds": time.perf_counter() - now,
            "peak_device_bytes": torch.cuda.max_memory_allocated(device),
            "validation_reduction": val,
            **{k: float(np.mean([m[k] for m in rolling])) for k in rolling[0]},
        }
        history.append(record)
        improved = val > best_validation.get(size, float("-inf"))
        if improved:
            best_validation[size] = val
        state = {
            "settings": settings,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "next_epoch": epoch + 1,
            "scale": scale,
            "history": history,
            "best_validation": best_validation,
            "microbatch": batch_size,
        }
        for destination in ([args.out / f"best_{size}.pt"] if improved else []) + [target]:
            tmp = destination.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(destination)
        dump(args.out / "training_history.json", history)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
