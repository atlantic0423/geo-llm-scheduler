"""Run 3 opt-in 50/100 timing continuation from a frozen Run 2 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from train_neural_run2 import emit, step_rl, validate
from train_neural_timing import (
    InputCache,
    _reconcile,
    checkpoint,
    components,
    restore,
    size_batches,
)

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.data import derive, indexed_entries

OLD = {50: 1, 100: 2}


def stage_cap(jobs: int, expanded: bool, epoch: int, warmup_epochs: int = 1) -> int:
    """Use the configured four-move warmup before widening to eight."""
    return (4 if epoch < warmup_epochs else 8) if expanded else OLD[jobs]


class BoundedInputs(InputCache):
    """Check train/validation hashes and keep only recently used native feature groups."""

    def __init__(self, root: Path, split: str, jobs: int, smoke: bool) -> None:
        entries = [row for row in indexed_entries(root, split) if row["jobs"] == jobs]
        super().__init__(root, entries[:3] if smoke else entries)
        self.split = split
        self.recent: OrderedDict[tuple[int, int], Any] = OrderedDict()

    def prepare(self, size: int) -> None:
        """Verify availability while deferring native initialization to each access."""
        if not self.entries[size]:
            raise ValueError("Empty frozen split")

    def get(self, key: tuple[int, int, int]) -> Any:
        """Read one verified instance and materialize only its six frozen skeletons."""
        jobs, i, j = key
        pair = (jobs, i)
        if pair not in self.recent:
            row = self.entries[jobs][i]
            path = self.root / row["input"]
            skeletons = self.root / row["skeletons"]
            if (
                path.resolve().relative_to(self.root.resolve()).parts[:2] != ("inputs", self.split)
                or skeletons.resolve().relative_to(self.root.resolve()).parts[:2]
                != ("skeletons", self.split)
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
                or hashlib.sha256(skeletons.read_bytes()).hexdigest() != row["skeleton_sha256"]
            ):
                raise ValueError("Input identity or split changed")
            engine = BatchEngine(load_instance(path))
            pool = json.loads(skeletons.read_bytes())
            if len(pool) != 6 or len({tuple(x["ms"]) for x in pool}) != 6:
                raise ValueError("Invalid frozen pool")
            groups = tuple(engine.extract_est_features(tuple(x["ms"])) for x in pool)
            if any(group.fastest is None for group in groups):
                raise ValueError("Frozen witness lost feasibility")
            self.recent[pair] = (engine, groups)
            if len(self.recent) > 32:
                self.recent.popitem(last=False)
        self.recent.move_to_end(pair)
        engine, groups = self.recent[pair]
        return engine, groups[j]


def main() -> None:
    """Train or resume one explicitly configured Run 3 arm."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "calibration", "warm-start", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(50, 100), required=True)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--cpp-workers", type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.cpp_workers) < 1:
        parser.error("Training limits must be positive")
    if args.warmup_epochs < 0 or (
        args.expanded and not args.smoke and args.warmup_epochs >= args.epochs
    ):
        parser.error("The expanded curriculum must include at least one eight-move epoch")
    if args.stop_after is not None and (not args.smoke or args.stop_after < 1):
        parser.error("--stop-after is only for positive-step local smoke interruption")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    calibration = json.loads(args.calibration.read_bytes())
    index_hash = hashlib.sha256((args.data / "train_index.json").read_bytes()).hexdigest()
    origin = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    jobs = args.jobs
    old = origin["settings"]
    expected = OLD[jobs]
    if (
        old.get("run2_caps", {}).get(str(jobs)) != expected
        or old.get("index_sha256") != index_hash
        or calibration["train_index_sha256"] != index_hash
        or old.get("gamma") != calibration["gamma"]
        or old.get("fallback_penalty") != calibration["fallback_penalty"]
        or origin.get("phase") != (0 if jobs == 50 else 1)
    ):
        raise ValueError("Warm start must be the frozen Run 2 winner for this size and reward")
    seed = derive(20261202, "run3", jobs) % 2**63
    model, optim = components(device, seed, 0.00015)
    model.load_state_dict(origin["model"])
    settings = dict(
        run=3,
        jobs=jobs,
        expanded=args.expanded,
        seed=seed,
        epochs=2 if args.smoke else args.epochs,
        steps=2 if args.smoke else args.steps,
        warmup_epochs=1 if args.smoke else args.warmup_epochs,
        smoke=args.smoke,
        gamma=calibration["gamma"],
        fallback_penalty=calibration["fallback_penalty"],
        index_sha256=index_hash,
        cpp_workers=args.cpp_workers,
        device=args.device,
        warm_sha256=hashlib.sha256(args.warm_start.read_bytes()).hexdigest(),
        run2_caps={str(jobs): 8 if args.expanded else expected},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    log = args.out / "train_progress.jsonl"
    state: dict[str, Any] = dict(
        settings=settings,
        phase=jobs,
        phase_epoch=0,
        step=0,
        global_step=0,
        scale=0.1,
        microbatch=2 if args.smoke else 4,
        best=None,
        stale=0,
    )
    if args.resume:
        state = restore(latest, model, optim, device, settings)
        if log.exists():
            _reconcile(log, state["global_step"])
    elif latest.exists() or log.exists():
        parser.error("Existing lane requires --resume")
    dump(args.out / "training_settings.json", settings)
    train = BoundedInputs(args.data, "train", jobs, args.smoke)
    valid = BoundedInputs(args.data, "validation", jobs, args.smoke)
    status = args.out / "status.json"
    try:
        while state["phase_epoch"] < settings["epochs"] and state["stale"] < 3:
            epoch_started = perf_counter()
            epoch = state["phase_epoch"]
            cap = stage_cap(jobs, args.expanded, epoch, settings["warmup_epochs"])
            batches = size_batches(
                {jobs: len(train.entries[jobs])}, jobs, 2 if args.smoke else 8, seed, epoch
            )
            batches = batches[: settings["steps"]]
            for step in range(state["step"], len(batches)):
                values = step_rl(
                    model,
                    optim,
                    [train.get(k) for k in batches[step]],
                    device,
                    settings,
                    state,
                    cap,
                )
                state.update(step=step + 1, global_step=state["global_step"] + 1)
                checkpoint(latest, model, optim, state)
                emit(
                    log,
                    status,
                    dict(epoch=epoch + 1, cap=cap, global_step=state["global_step"], **values),
                )
                if state["global_step"] == args.stop_after:
                    dump(status, dict(state="smoke_interrupted", global_step=state["global_step"]))
                    return
            validation_started = perf_counter()
            stats = validate(model, valid, device, jobs, cap)
            validation_seconds = perf_counter() - validation_started
            comparable = not args.expanded or cap == 8
            if comparable:
                if state["best"] is None or stats["mean"] > state["best"] + 0.00005:
                    state.update(best=stats["mean"], stale=0)
                    checkpoint(args.out / f"best_{jobs}.pt", model, optim, state)
                else:
                    state["stale"] += 1
            state.update(phase_epoch=epoch + 1, step=0)
            checkpoint(latest, model, optim, state)
            dump(
                args.out / f"validation_{epoch + 1}.json",
                dict(
                    cap=cap,
                    steps=len(batches),
                    epoch_seconds=perf_counter() - epoch_started,
                    validation_seconds=validation_seconds,
                    **stats,
                ),
            )
        dump(status, dict(state="training_complete", global_step=state["global_step"]))
    except BaseException as error:
        dump(status, dict(state="failed", error=repr(error), global_step=state["global_step"]))
        raise


if __name__ == "__main__":
    main()
