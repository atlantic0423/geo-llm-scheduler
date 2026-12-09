"""Single-GPU training, resumable mid-epoch with verified immutable inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.data import derive, indexed_entries
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.trainer import device_microbatch, inference, training_loss

DEFAULT_SEED = 2026113003
DEFAULT_CURRICULUM = "50x4,100x6,200x10"
Input = tuple[BatchEngine, NativeWitnesses]


def curriculum(value: str) -> tuple[int, ...]:
    """Parse a monotonic three-scale schedule with at least one sweep per size."""
    ret = []
    for v in value.split(","):
        match = re.fullmatch(r"(50|100|200)x([1-9]\d{0,2})", v)
        if not match:
            raise argparse.ArgumentTypeError("Use '50x4,100x6,200x10'")
        ret.extend([int(match[1])] * int(match[2]))
    if sorted(set(ret)) != [50, 100, 200] or ret != sorted(ret):
        raise argparse.ArgumentTypeError("Include 50, 100 and 200 in ascending order")
    return tuple(ret)


def size_batches(
    counts: dict[int, int],
    size: int,
    batch: int,
    seed: int,
    epoch: int,
) -> list[list[tuple[int, int, int]]]:
    """Each epoch traverses six skeleton slots per current-size instance, plus 25% replay."""
    rng = random.Random(derive(seed, "epoch", epoch))
    main = [(size, i, j) for i in range(counts[size]) for j in range(6)]
    rng.shuffle(main)
    buckets = [main[i : i + batch] for i in range(0, len(main), batch)]
    smaller = [n for n in sorted(counts) if n < size]
    if not smaller:
        return buckets
    result = []
    for i, row in enumerate(buckets, 1):
        result.append(row)
        if i % 3 == 0:
            pick = rng.choice(smaller)
            result.append(
                [(pick, rng.randrange(counts[pick]), rng.randrange(6)) for _ in range(batch)]
            )
    return result


class InputCache:
    """Bind all six prepared native views once per input, lazily by curriculum size."""

    def __init__(self, root: Path, entries: list[dict[str, Any]]) -> None:
        self.root = root
        self.entries: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for entry in entries:
            self.entries[entry["jobs"]].append(entry)
        self.sizes: dict[int, list[tuple[Input, ...]]] = {}

    def prepare(self, size: int) -> None:
        """Read and hash each split/size once before any training step for that size."""
        if size in self.sizes:
            return
        rows = []
        for row in self.entries[size]:
            input_path = self.root / row["input"]
            skeleton_path = self.root / row["skeletons"]
            if hashlib.sha256(input_path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Input changed: {row['opaque']}")
            raw = skeleton_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["skeleton_sha256"]:
                raise ValueError(f"Skeletons changed: {row['opaque']}")
            pool = json.loads(raw)
            if len(pool) != 6 or len({tuple(g["ms"]) for g in pool}) != 6:
                raise ValueError("Expected six distinct MS")
            env = BatchEngine(load_instance(input_path))
            groups = tuple((env, env.extract_est_features(tuple(r["ms"]))) for r in pool)
            if any(g.fastest is None for _, g in groups):
                raise ValueError("Frozen skeleton has no feasibility witness")
            rows.append(groups)
        self.sizes[size] = rows

    def get(self, key: tuple[int, int, int]) -> Input:
        """Return a cached engine and feature view without any per-step I/O."""
        size, index, slot = key
        return self.sizes[size][index][slot]


def components(
    device: torch.device, seed: int, lr: float
) -> tuple[TimingPolicy, torch.optim.Optimizer]:
    """Initialize reproducible policy weights and AdamW."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = TimingPolicy().to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=lr)


def checkpoint(
    path: Path, model: TimingPolicy, optim: torch.optim.Optimizer, state: dict[str, Any]
) -> None:
    """Atomically publish a weights-only-loadable full training state."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fd:
        torch.save({**state, "model": model.state_dict(), "optimizer": optim.state_dict()}, fd)
        fd.flush()
        import os

        os.fsync(fd.fileno())
    tmp.replace(path)


def restore(
    path: Path,
    model: TimingPolicy,
    optim: torch.optim.Optimizer,
    device: torch.device,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Restore model, optimizer and the exact next-step state after checking its config."""
    state = torch.load(path, map_location=device, weights_only=True)
    if state["settings"] != settings:
        raise ValueError("Checkpoint and training settings differ")
    model.load_state_dict(state.pop("model"))
    optim.load_state_dict(state.pop("optimizer"))
    return state


def update(
    model: TimingPolicy,
    optim: torch.optim.Optimizer,
    items: list[Input],
    *,
    device: torch.device,
    seed: int,
    scale: float,
    microbatch: int,
    entropy: float,
    trajectories: int,
    preferences: int,
    cpp_workers: int,
    audit: bool = False,
) -> tuple[dict[str, float], float, int]:
    """One optimizer update, retrying only backward accumulation on CUDA OOM."""
    begin = time.perf_counter()
    while True:
        optim.zero_grad(set_to_none=True)
        stats = []
        try:
            for start in range(0, len(items), microbatch):
                group = items[start : start + microbatch]
                loss, metric = training_loss(
                    model,
                    group,
                    device=device,
                    seed=derive(seed, start) % (2**63),
                    entropy=entropy,
                    scale=scale,
                    trajectories=trajectories,
                    preferences=preferences,
                    cpp_workers=cpp_workers,
                    audit=audit,
                )
                value = float(loss.detach().cpu())
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite loss")
                (loss * (len(group) / len(items))).backward()
                stats.append((len(group), {"loss": value, **metric}))
                del loss
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if (
                device.type != "cuda"
                or "out of memory" not in str(error).lower()
                or microbatch <= 1
            ):
                raise
            optim.zero_grad(set_to_none=True)
            microbatch = max(1, microbatch // 2)
        torch.cuda.empty_cache()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optim.step()
    combined = {k: sum(n * m[k] for n, m in stats) / len(items) for k in stats[0][1]}
    elapsed = time.perf_counter() - begin
    combined["update_seconds"] = elapsed
    combined["trajectory_count"] = len(items) * preferences * trajectories
    combined["traj_per_sec"] = combined["trajectory_count"] / max(elapsed, 1e-9)
    return combined, 0.95 * scale + 0.05 * combined["spread"], microbatch


def _validate(model: TimingPolicy, cache: InputCache, device: torch.device, size: int) -> float:
    model.eval()
    improvements = []
    for i in range(len(cache.entries[size])):
        engine, group = cache.get((size, i, i % 6))
        best = group.fastest
        assert best is not None
        out = inference(model, engine, group, device)
        affordable = out["bills"][out["flows"] <= 1.02 * best["flow"]]
        improvements.append(1.0 - float(affordable.min()) / max(1e-12, best["bill"]))
    model.train()
    return float(np.median(improvements))


def _reconcile(path: Path, current_step: int) -> None:
    if not path.exists():
        return
    valid = []
    for s in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        if row["global_step"] <= current_step:
            valid.append(s)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(s + "\n" for s in valid), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    """Run the authorized single-device curriculum with resumable progress and heartbeats."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--curriculum", type=curriculum, default=DEFAULT_CURRICULUM)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--trajectories", type=int, default=8)
    parser.add_argument("--preferences", type=int, default=4)
    parser.add_argument("--cpp-workers", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=1, help="Validation period in epochs")
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-formal-training", action="store_true")
    args = parser.parse_args()
    if not args.confirm_formal_training:
        parser.error("Explicit formal training flag required")
    if (
        min(
            args.batch_size,
            args.preferences,
            args.cpp_workers,
            args.eval_every,
            args.save_every_steps,
            args.microbatch or args.batch_size,
        )
        < 1
        or args.trajectories < 2
        or args.microbatch == 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error("Invalid rollout, batch, cadence or learning rate")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Formal entry requires an available CUDA GPU")
    torch.set_num_threads(1)
    train = indexed_entries(args.data, "train")
    val = indexed_entries(args.data, "validation")
    if len(train) != 3000 or len(val) != 300:
        raise ValueError("Formal data must contain exactly 3000/300 prepared instances")
    train_data, val_data = InputCache(args.data, train), InputCache(args.data, val)
    settings = {
        "index_sha256": hashlib.sha256((args.data / "train_index.json").read_bytes()).hexdigest(),
        **{
            k: getattr(args, k)
            for k in (
                "batch_size",
                "lr",
                "seed",
                "trajectories",
                "preferences",
                "cpp_workers",
                "eval_every",
            )
        },
        "curriculum": list(args.curriculum),
    }
    model, optimizer = components(device, args.seed, args.lr)
    bytes_gpu = torch.cuda.get_device_properties(device).total_memory
    mb = min(args.batch_size, args.microbatch or device_microbatch(bytes_gpu / 2**30))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "latest.pt"
    progress = args.out / "train_progress.jsonl"
    status = args.out / "status.json"
    state: dict[str, Any] = {
        "settings": settings,
        "epoch": 0,
        "step": 0,
        "global_step": 0,
        "scale": 0.1,
        "history": [],
        "best_validation": {},
        "microbatch": mb,
        "elapsed_s": 0.0,
    }
    if args.resume:
        state = restore(target, model, optimizer, device, settings)
        _reconcile(progress, state["global_step"])
    elif target.exists() or progress.exists():
        raise ValueError("Use --resume or a fresh output directory")
    elapsed_before = state["elapsed_s"]
    began = time.perf_counter()
    try:
        for epoch in range(state["epoch"], len(args.curriculum)):
            size = args.curriculum[epoch]
            dump(
                status,
                {
                    "state": "caching",
                    "epoch": epoch,
                    "jobs": size,
                    "global_step": state["global_step"],
                },
            )
            train_data.prepare(size)
            counts = {n: len(rows) for n, rows in train_data.entries.items()}
            if epoch == 0:
                torch.cuda.reset_peak_memory_stats(device)
            stages = size_batches(counts, size, args.batch_size, args.seed, epoch)
            for step in range(state["step"], len(stages)):
                items = [train_data.get(i) for i in stages[step]]
                stats, scale, actual_mb = update(
                    model,
                    optimizer,
                    items,
                    device=device,
                    seed=derive(args.seed, epoch, step),
                    scale=state["scale"],
                    microbatch=state["microbatch"],
                    entropy=0.01 * (0.1 ** (epoch / max(1, len(args.curriculum) - 1))),
                    trajectories=args.trajectories,
                    preferences=args.preferences,
                    cpp_workers=args.cpp_workers,
                    audit=step % 100 == 0,
                )
                state.update(
                    epoch=epoch,
                    step=step + 1,
                    global_step=state["global_step"] + 1,
                    elapsed_s=elapsed_before + time.perf_counter() - began,
                    scale=scale,
                    microbatch=actual_mb,
                )
                row = {
                    "epoch": epoch,
                    "step": step + 1,
                    "jobs": size,
                    "global_step": state["global_step"],
                    "elapsed_s": state["elapsed_s"],
                    "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                    **stats,
                }
                with progress.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                dump(status, {"state": "running", **row})
                if state["global_step"] % args.save_every_steps == 0:
                    checkpoint(target, model, optimizer, state)
            phase_end = epoch + 1 == len(args.curriculum) or args.curriculum[epoch + 1] != size
            if (epoch + 1) % args.eval_every == 0 or phase_end:
                dump(
                    status,
                    {
                        "state": "validating",
                        "epoch": epoch,
                        "jobs": size,
                        "global_step": state["global_step"],
                    },
                )
                val_data.prepare(size)
                score = _validate(model, val_data, device, size)
                state["history"].append(
                    {
                        "epoch": epoch,
                        "jobs": size,
                        "validation_reduction": score,
                        "global_step": state["global_step"],
                    }
                )
                if score > state["best_validation"].get(size, float("-inf")):
                    state["best_validation"][size] = score
                    checkpoint(args.out / f"best_{size}.pt", model, optimizer, state)
                dump(args.out / "training_history.json", state["history"])
            state.update(
                epoch=epoch + 1, step=0, elapsed_s=elapsed_before + time.perf_counter() - began
            )
            checkpoint(target, model, optimizer, state)
        dump(
            status,
            {
                "state": "training_complete",
                "global_step": state["global_step"],
                "elapsed_s": state["elapsed_s"],
            },
        )
    except BaseException as error:
        dump(
            status,
            {
                "state": "failed",
                "global_step": state["global_step"],
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
