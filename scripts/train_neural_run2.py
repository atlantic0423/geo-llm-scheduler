"""Run 2 curriculum, paired BC and cold RL, and resumable sparse checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from train_neural_timing import (
    InputCache,
    _reconcile,
    checkpoint,
    components,
    restore,
    size_batches,
)

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.neural_timing.data import derive, indexed_entries
from geo_llm_scheduler.neural_timing.features import collate_features
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.run2 import (
    WEIGHTS,
    budget,
    imitation_loss,
    infer,
    rollout_loss,
)

SIZES = (50, 100, 200)
LIMITS = (15, 15, 20)
CAPS = {str(n): budget(n, 2) for n in SIZES}
SEED = 2026113003
MIN_IMPROVEMENT = 0.00005
BATCH = 8
MICROBATCH = 4


def validate(
    model: TimingPolicy, cache: InputCache, device: torch.device, jobs: int, cap: int
) -> dict[str, float]:
    """Evaluate one fixed skeleton per validation instance under the common flow cap."""
    model.eval()
    cache.prepare(jobs)
    gains = []
    moves = []
    for i in range(len(cache.entries[jobs])):
        engine, group = cache.get((jobs, i, i % 6))
        est = group.fastest
        assert est is not None
        result = infer(model, engine, group, device, cap)
        ok = result["flows"] <= est["flow"] * 1.02 + 1e-9
        gain = (est["bill"] - float(result["bills"][ok].min())) / max(est["bill"], 1e-12)
        gains.append(gain)
        moves.extend(result["nonzero_moves"][1:].tolist())
    model.train()
    return {
        "mean": float(np.mean(gains)),
        "median": float(np.median(gains)),
        "rate_lower": float(np.mean(np.asarray(gains) > 1e-10)),
        "mean_policy_moves": float(np.mean(moves)),
    }


def step_rl(
    model: TimingPolicy,
    optim: torch.optim.Optimizer,
    items: list[Any],
    device: torch.device,
    settings: dict[str, Any],
    state: dict[str, Any],
    cap: int,
) -> dict[str, float]:
    """Take one RL update, preserving deterministic microbatch retries."""
    started = perf_counter()
    mb = state["microbatch"]
    while True:
        optim.zero_grad(set_to_none=True)
        total: dict[str, float] = {}
        try:
            for i in range(0, len(items), mb):
                batch = items[i : i + mb]
                loss, metrics = rollout_loss(
                    model,
                    batch,
                    device=device,
                    seed=derive(
                        SEED, "run2-rl", state["phase"], state["phase_epoch"], state["step"], i
                    )
                    % 2**63,
                    cap=cap,
                    gamma=settings["gamma"],
                    penalty=settings["fallback_penalty"],
                    workers=settings["cpp_workers"],
                    scale=state["scale"],
                    mixed=device.type == "cuda" and torch.cuda.is_bf16_supported(),
                )
                share = len(batch) / len(items)
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite sparse loss")
                (loss * share).backward()
                for k, v in {"loss": value, **metrics}.items():
                    total[k] = total.get(k, 0.0) + v * share
                del loss
            break
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or mb <= 1 or device.type != "cuda":
                raise
            mb //= 2
        torch.cuda.empty_cache()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optim.step()
    state["scale"] = 0.95 * state["scale"] + 0.05 * total["advantage_rms"]
    state["microbatch"] = mb
    total["grad_norm"] = float(grad)
    total["update_seconds"] = perf_counter() - started
    total["traj_per_sec"] = len(items) * 32 / total["update_seconds"]
    return total


def emit(path: Path, status: Path, row: dict[str, Any]) -> None:
    """Publish complete JSONL progress and an atomic current heartbeat."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    dump(status, {"state": "running", **row})


def clone_teacher(
    model: TimingPolicy,
    optim: torch.optim.Optimizer,
    cache: InputCache,
    state: dict[str, Any],
    settings: dict[str, Any],
    device: torch.device,
    teacher_dir: Path,
    output: Path,
    pilot: bool,
) -> None:
    """Train two complete teacher rounds, with atomic recovery at batch checkpoints."""
    manifest = json.loads((teacher_dir / "run2_teacher.json").read_bytes())
    assert manifest["train_index_sha256"] == settings["index_sha256"]
    latest = output / "latest.pt"
    planned = [(epoch, size) for epoch in range(2) for size in SIZES]
    labels_by_size = {}
    for stage in range(state["bc_stage"], len(planned)):
        epoch, jobs = planned[stage]
        cache.prepare(jobs)
        if jobs not in labels_by_size:
            filename = teacher_dir / f"teacher_{jobs}.npz"
            assert (
                manifest["sizes"][str(jobs)]["sha256"]
                == hashlib.sha256(filename.read_bytes()).hexdigest()
            )
            with np.load(filename, allow_pickle=False) as f:
                labels_by_size[jobs] = f["labels"]
        labels = labels_by_size[jobs]
        counts = {jobs: len(cache.entries[jobs])}
        batches = size_batches(counts, jobs, BATCH, SEED, epoch)
        if pilot:
            batches = batches[:2]
        for step in range(state["step"], len(batches)):
            keys = batches[step]
            rng = np.random.default_rng(derive(SEED, "teacher", stage, step))
            slots = np.array([0, int(rng.integers(1, 18)), 18])
            prefs = torch.tensor(WEIGHTS[slots], device=device, dtype=torch.float32)
            optim.zero_grad(set_to_none=True)
            scalar = 0.0
            started = perf_counter()
            for i in range(0, len(keys), MICROBATCH):
                batch = keys[i : i + MICROBATCH]
                x, _ = collate_features([cache.get(k)[1] for k in batch])
                chosen = np.stack([labels[j, k, slots] for _, j, k in batch])
                target = torch.as_tensor(chosen, device=device, dtype=torch.long)
                logits, alpha, beta = model(
                    {k: v.to(device) for k, v in x.items()}, prefs.expand(len(batch), -1)
                )
                loss = imitation_loss(logits, alpha, beta, target) * (len(batch) / len(keys))
                loss.backward()
                scalar += float(loss.detach())
            grad = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            )
            optim.step()
            state.update(bc_stage=stage, step=step + 1, bc_step=state["bc_step"] + 1)
            emit(
                output / "bc_progress.jsonl",
                output / "status.json",
                {
                    "mode": "BC",
                    "jobs": jobs,
                    "epoch": epoch,
                    "step": step + 1,
                    "global_step": state["bc_step"],
                    "loss": scalar,
                    "grad_norm": grad,
                    "update_seconds": perf_counter() - started,
                },
            )
            if state["bc_step"] % 100 == 0:
                checkpoint(latest, model, optim, state)
        state.update(bc_stage=stage + 1, step=0)
        checkpoint(latest, model, optim, state)


def main() -> None:
    """Train one paired arm or exercise its real CUDA path with a bounded pilot."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("BC_WARMSTART_RL", "PURE_RL"), required=True)
    p.add_argument("--cpp-workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--pilot-exit-step", type=int, default=0)
    args = p.parse_args()
    if args.pilot_exit_step and not args.pilot:
        p.error("Pilot interruption requires --pilot")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    train_rows = indexed_entries(args.data, "train")
    val_rows = indexed_entries(args.data, "validation")
    if args.pilot:
        train_rows = [e for n in SIZES for e in [r for r in train_rows if r["jobs"] == n][:4]]
        val_rows = [e for n in SIZES for e in [r for r in val_rows if r["jobs"] == n][:3]]
    train, val = InputCache(args.data, train_rows), InputCache(args.data, val_rows)
    args.out.mkdir(exist_ok=True, parents=True)
    latest = args.out / "latest.pt"
    status = args.out / "status.json"
    progress = args.out / "train_progress.jsonl"
    calib_path = args.teacher / "run2_calibration.json"
    calib = json.loads(calib_path.read_bytes())
    assert (
        calib["train_index_sha256"]
        == hashlib.sha256((args.data / "train_index.json").read_bytes()).hexdigest()
    )
    settings = dict(
        arm=args.arm,
        pilot=args.pilot,
        seed=SEED,
        phase_limits=list(LIMITS),
        batch_size=BATCH,
        start_microbatch=MICROBATCH,
        lr=0.0003,
        cpp_workers=args.cpp_workers,
        gamma=calib["gamma"],
        fallback_penalty=calib["fallback_penalty"],
        index_sha256=calib["train_index_sha256"],
        calibration_sha256=hashlib.sha256(calib_path.read_bytes()).hexdigest(),
        teacher_manifest_sha256=hashlib.sha256(
            (args.teacher / "run2_teacher.json").read_bytes()
        ).hexdigest(),
        improvement_threshold=MIN_IMPROVEMENT,
        run2_caps=CAPS,
    )
    model, optim = components(device, SEED, settings["lr"])
    initial = hashlib.sha256()
    for v in model.state_dict().values():
        initial.update(v.detach().cpu().numpy().tobytes())
    state: dict[str, Any] = dict(
        settings=settings,
        mode="BC" if args.arm == "BC_WARMSTART_RL" else "RL",
        phase=0,
        phase_epoch=0,
        bc_stage=0,
        bc_step=0,
        step=0,
        global_step=0,
        scale=0.1,
        history=[],
        phase_cap=None,
        phase_best=None,
        patience_best=None,
        stale=0,
        microbatch=MICROBATCH,
        elapsed_s=0.0,
    )
    if args.resume:
        state = restore(latest, model, optim, device, settings)
        if (args.out / "bc_progress.jsonl").exists():
            _reconcile(args.out / "bc_progress.jsonl", state["bc_step"])
        _reconcile(progress, state["global_step"])
    elif latest.exists() or progress.exists():
        p.error("Fresh output or --resume required")
    dump(
        args.out / "training_settings.json",
        {**settings, "initial_weight_sha256": initial.hexdigest()},
    )
    t = perf_counter()
    elapsed_before = state["elapsed_s"]
    try:
        if state["mode"] == "BC":
            bc_start = perf_counter()
            clone_teacher(
                model, optim, train, state, settings, device, args.teacher, args.out, args.pilot
            )
            stats = {str(j): validate(model, val, device, j, CAPS[str(j)]) for j in SIZES}
            dump(
                args.out / "bc_validation.json",
                {"sizes": stats, "wall_seconds": perf_counter() - bc_start},
            )
            checkpoint(args.out / "bc_end.pt", model, optim, state)
            # Compare the same RL optimizer on the two arms.
            optim = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
            state.update(mode="RL", step=0, elapsed_s=elapsed_before + perf_counter() - t)
            checkpoint(latest, model, optim, state)
        for phase in range(state["phase"], len(SIZES)):
            jobs = SIZES[phase]
            train.prepare(jobs)
            counts = {n: len(rows) for n, rows in train.entries.items()}
            for epoch in range(state["phase_epoch"], 1 if args.pilot else LIMITS[phase]):
                cap = CAPS[str(jobs)] if args.pilot else budget(jobs, epoch)
                if epoch >= 3 and state["stale"] >= 3:
                    break
                if state["phase_cap"] != cap:
                    state.update(phase_cap=cap, phase_best=None, patience_best=None, stale=0)
                batches = size_batches(counts, jobs, BATCH, SEED, derive(SEED, jobs, epoch))
                if args.pilot:
                    batches = batches[:3]
                for step in range(state["step"], len(batches)):
                    state["step"] = step
                    items = [train.get(k) for k in batches[step]]
                    # Replayed smaller instances share the current phase's rollout cap.
                    metrics = step_rl(model, optim, items, device, settings, state, cap)
                    state.update(
                        phase=phase,
                        phase_epoch=epoch,
                        step=step + 1,
                        global_step=state["global_step"] + 1,
                        elapsed_s=elapsed_before + perf_counter() - t,
                    )
                    emit(
                        progress,
                        status,
                        dict(
                            mode="RL",
                            jobs=jobs,
                            rollouts_jobs=items[0][1].problem.operation_count // 2,
                            epoch=epoch,
                            cap=cap,
                            step=step + 1,
                            global_step=state["global_step"],
                            elapsed_s=state["elapsed_s"],
                            peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                            **metrics,
                        ),
                    )
                    if state["global_step"] % 100 == 0 or args.pilot:
                        checkpoint(latest, model, optim, state)
                    if args.pilot_exit_step == state["global_step"]:
                        return
                check = validate(model, val, device, jobs, cap)
                score = check["mean"]
                state["history"].append(
                    dict(jobs=jobs, cap=cap, epoch=epoch, step=state["global_step"], **check)
                )
                best = args.out / f"best_{jobs}.pt"
                if state["phase_best"] is None or score > state["phase_best"]:
                    state["phase_best"] = score
                    checkpoint(best, model, optim, state)
                if (
                    state["patience_best"] is None
                    or score > state["patience_best"] + MIN_IMPROVEMENT
                ):
                    state.update(patience_best=score, stale=0)
                else:
                    state["stale"] += 1
                state.update(phase_epoch=epoch + 1, step=0)
                dump(args.out / "training_history.json", state["history"])
                checkpoint(latest, model, optim, state)
                if epoch + 1 >= 3 and state["stale"] >= 3:
                    break
            # If resumed from an epoch boundary, skip further updates when
            # patience already triggered, then restore the same phase winner.
            if jobs != SIZES[-1]:
                winner = restore(args.out / f"best_{jobs}.pt", model, optim, device, settings)
                state["scale"] = winner["scale"]
            state.update(
                phase=phase + 1,
                phase_epoch=0,
                step=0,
                phase_cap=None,
                phase_best=None,
                patience_best=None,
                stale=0,
            )
            checkpoint(latest, model, optim, state)
        dump(
            status,
            {
                "state": "training_complete",
                "global_step": state["global_step"],
                "elapsed_s": elapsed_before + perf_counter() - t,
                "bc_steps": state["bc_step"],
            },
        )
    except BaseException as e:
        dump(status, {"state": "failed", "error": repr(e), "global_step": state["global_step"]})
        raise


if __name__ == "__main__":
    main()
