"""Train the opt-in upper-layer MS policy with deterministic CPU rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from train_neural_run2 import emit
from train_neural_timing import _reconcile

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.data import derive, indexed_entries
from geo_llm_scheduler.neural_timing.ms_policy import WORK_NAMES, CPUScorer, Mode, MSPolicy
from geo_llm_scheduler.neural_timing.ms_ppo import (
    Batch,
    Episode,
    WorkScale,
    bc_step,
    ppo_update,
    save_checkpoint,
)


def load_episode(
    job: tuple[Path, str, dict[str, Any], int, CPUScorer, Mode, int, WorkScale],
) -> Episode:
    """Use explicit worker tasks and confirm the selected frozen input identity."""
    from geo_llm_scheduler.neural_timing.ms_ppo import rollout

    root, split, row, seed, scorer, mode, draws, scale = job
    path = root / row["input"]
    if path.resolve().relative_to(root.resolve()).parts[:2] != ("inputs", split):
        raise ValueError("Input split escaped the frozen data directory")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Input SHA256 mismatch")
    return rollout(load_instance(path), seed, scorer, mode, draws, scale)


def configure_torch() -> None:
    """Limit CPU threads and require deterministic PyTorch operators."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def init_model(seed: int, device: torch.device) -> MSPolicy:
    """Use the same policy initialization for paired BC and cold PPO seeds."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return MSPolicy().to(device=device, dtype=torch.float64)


def _sample_rows(
    entries: list[dict[str, Any]], seed: int, round_id: int, per_size: int
) -> list[dict[str, Any]]:
    rng = random.Random(derive(seed, "instances", round_id))
    return [
        r
        for n in (50, 100, 200)
        for r in rng.sample([x for x in entries if x["jobs"] == n], per_size)
    ]


def main() -> None:
    """Run one frozen BC/PPO or cold PPO configuration and resume atomically."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work-calibration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", choices=("bc", "cold"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--pvol", type=int, default=384, help="Maximum proposals in one episode")
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--bc-updates", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if min(args.workers, args.pvol, args.updates, args.bc_updates) < 1 or (
        args.smoke and args.workers != 1
    ):
        parser.error("Positive limits required, smoke runs serially with --workers 1")
    if args.stop_after is not None and (not args.smoke or args.stop_after < 1):
        parser.error("--stop-after is only for positive-step local smoke interruption")
    configure_torch()
    data_index = hashlib.sha256((args.data / "train_index.json").read_bytes()).hexdigest()
    calibration = json.loads(args.work_calibration.read_bytes())
    if calibration["index_sha256"] != data_index or calibration["columns"] != list(WORK_NAMES):
        raise ValueError("Work calibration uses a different frozen data index")
    if set(calibration["sizes"]) != {"50", "100", "200"}:
        raise ValueError("Work calibration must cover all three training scales")
    scales = {
        int(n): WorkScale(tuple(row["coefficients"]), row["reference"])
        for n, row in calibration["sizes"].items()
    }
    device = torch.device(args.device)
    settings = dict(
        arm=args.arm,
        seed=args.seed,
        device=args.device,
        index_sha256=data_index,
        work_sha256=hashlib.sha256(args.work_calibration.read_bytes()).hexdigest(),
        bc_updates=(2 if args.smoke else args.bc_updates) if args.arm == "bc" else 0,
        ppo_updates=2 if args.smoke else args.updates,
        draws=96 if args.smoke else args.pvol,
        workers=args.workers,
        smoke=args.smoke,
        per_size=1 if args.smoke else 2,
        ppo_epochs=3,
    )
    model = init_model(args.seed, device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0003)
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    log = args.out / "train_progress.jsonl"
    status = args.out / "status.json"
    state: dict[str, Any] = dict(
        settings=settings,
        global_step=0,
        bad=0,
        dominant=0,
        best=None,
        phase="bc" if settings["bc_updates"] else "ppo",
    )

    def restore(path: Path) -> dict[str, Any]:
        value = torch.load(path, map_location=device, weights_only=True)
        if value["settings"] != settings:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(value.pop("model"))
        optim.load_state_dict(value.pop("optimizer"))
        return value

    if args.resume:
        state = restore(latest)
        if log.exists():
            _reconcile(log, state["global_step"])
    elif latest.exists() or log.exists():
        parser.error("Existing lane requires --resume")
    dump(args.out / "training_settings.json", settings)
    train = indexed_entries(args.data, "train")
    validation = indexed_entries(args.data, "validation")
    total = settings["bc_updates"] + settings["ppo_updates"]
    pool = (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
        if args.workers > 1
        else None
    )

    def collect(rows: list[dict[str, Any]], seed: int, split: str, mode: Mode) -> list[Episode]:
        scorer = model.scorer()
        tasks = [
            (
                args.data,
                split,
                row,
                derive(seed, i, row["opaque"]),
                scorer,
                mode,
                settings["draws"],
                scales[row["jobs"]],
            )
            for i, row in enumerate(rows)
        ]
        return list(pool.map(load_episode, tasks)) if pool else list(map(load_episode, tasks))

    try:
        for index in range(state["global_step"], total):
            tick = perf_counter()
            pretrain = index < settings["bc_updates"]
            round_id = index if pretrain else index - settings["bc_updates"]
            if not pretrain and state["phase"] == "bc":
                save_checkpoint(args.out / "bc_end.pt", model, optim, state)
                optim = torch.optim.AdamW(model.parameters(), lr=0.0003)
                state["phase"] = "ppo"
            episodes = collect(
                _sample_rows(train, args.seed, round_id, settings["per_size"]),
                derive(args.seed, "trajectory", round_id),
                "train",
                "teacher" if pretrain else "actor",
            )
            rollout_s = perf_counter() - tick
            batch = Batch(episodes, device, labels=pretrain)
            metrics = (
                {"loss_bc": bc_step(model, optim, batch)}
                if pretrain
                else ppo_update(model, optim, batch, settings["ppo_epochs"])
            )
            optimization_s = perf_counter() - tick - rollout_s
            outcomes: Counter[str] = Counter()
            coverage: Counter[str] = Counter()
            for episode in episodes:
                outcomes.update(episode.outcomes)
                coverage.update(episode.coverage)
            draws = sum(sum(w[0] for w in ep.work) for ep in episodes)
            evaluated = sum(outcomes[k] for k in ("retained", "rejected"))
            refresh = False
            if not pretrain:
                degenerate = metrics["advantage_rms"] < 1e-8 and metrics["gradient_norm"] < 1e-8
                action_counts = Counter(a.heads[1].value for ep in episodes for a in ep.actions)
                dominant = max(action_counts.values(), default=0) / max(
                    1, sum(action_counts.values())
                )
                metrics["dominant_operator_fraction"] = dominant
                state["dominant"] = state["dominant"] + 1 if dominant > 0.9 else 0
                state["bad"] = state["bad"] + 1 if degenerate else 0
                healthy = args.out / "healthy.pt"
                if not degenerate:
                    refresh = True
                elif state["bad"] >= 2:
                    if not healthy.exists():
                        raise RuntimeError("No healthy PPO checkpoint available")
                    fallback = restore(healthy)
                    state["best"] = fallback["best"]
                    state["bad"] = 0
                    metrics["reverted_to_healthy"] = 1.0
            state["global_step"] = index + 1
            detail = dict(
                phase=state["phase"],
                global_step=index + 1,
                draws=draws,
                ms_change_fraction=(evaluated + outcomes["duplicate"] + outcomes["no_witness"])
                / max(1, draws),
                unique_evaluated_fraction=evaluated / max(1, draws),
                outcomes=dict(outcomes),
                teacher=dict(coverage) if pretrain else {},
                exact_archive_audits=sum(ep.audited for ep in episodes),
                rollout_seconds=rollout_s,
                ppo_opt_seconds=optimization_s,
                **metrics,
            )
            if not pretrain and ((round_id + 1) % 5 == 0 or index + 1 == total):
                before_validation = perf_counter()
                val = collect(
                    _sample_rows(validation, args.seed, 0, 1 if args.smoke else 4),
                    derive(args.seed, "fixed-validation"),
                    "validation",
                    "actor",
                )
                value = sum(sum(ep.rewards) for ep in val) / len(val)
                detail["validation_return"] = value
                detail["validation_seconds"] = perf_counter() - before_validation
                if state["best"] is None or value > state["best"]:
                    state["best"] = value
                    save_checkpoint(args.out / "best.pt", model, optim, state)
            if refresh:
                save_checkpoint(args.out / "healthy.pt", model, optim, state)
            save_checkpoint(latest, model, optim, state)
            detail["iteration_seconds"] = perf_counter() - tick
            emit(log, status, detail)
            if state["global_step"] == args.stop_after:
                dump(status, dict(state="smoke_interrupted", global_step=state["global_step"]))
                return
        dump(
            status,
            dict(state="training_complete", global_step=state["global_step"], best=state["best"]),
        )
    except BaseException as error:
        dump(status, dict(state="failed", global_step=state["global_step"], error=repr(error)))
        raise
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
