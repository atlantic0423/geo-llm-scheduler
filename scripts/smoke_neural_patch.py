"""Short latency, peak and real checkpoint replay checks on public Dev instances."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import torch
from train_neural_timing import checkpoint, components, curriculum, restore, size_batches, update

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.actions import FLOW_WEIGHTS
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.features import collate_features
from geo_llm_scheduler.neural_timing.pools import legal_paths, random_ms
from geo_llm_scheduler.neural_timing.trainer import execute_policy


def inputs(dev: Path, n: int, total: int) -> list[tuple[BatchEngine, NativeWitnesses]]:
    """Use ten public skeletons on an unchanging F06 workload of the requested scale."""
    import random

    problem = load_instance(dev / f"F06_{n}.json")
    engine = BatchEngine(problem)
    routes = legal_paths(problem)
    rng = random.Random(20261130 + n)
    result = []
    for _ in range(total):
        group = engine.extract_est_features(random_ms(problem, routes, rng, by_region=True))
        assert group.fastest is not None
        result.append((engine, group))
    return result


def pct(arr: list[float]) -> dict[str, float]:
    """Return median and nearest-rank p95."""
    return {"p50": median(arr), "p95": sorted(arr)[math.ceil(0.95 * len(arr)) - 1]}


def sync(device: torch.device) -> None:
    """Wait for work on the measured CUDA device."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency(dev: Path, device: torch.device) -> list[dict[str, Any]]:
    """Measure synchronized CPU/GPU forward and unbatched K=20 end-to-end latency."""
    model, _ = components(device, 2026113003, 3e-4)
    model.eval()
    w = torch.tensor(FLOW_WEIGHTS.copy(), dtype=torch.float32, device=device)[None, :]
    records = []
    with torch.inference_mode():
        for n in (50, 100, 200):
            samples = []
            all_times = []
            zero = []
            untreated = []
            for i, (engine, group) in enumerate(inputs(dev, n, 12)):

                def feature(g: NativeWitnesses):
                    raw, opts = collate_features([g])
                    return {k: t.to(device) for k, t in raw.items()}, opts[0]

                tensors, _ = feature(group)
                sync(device)
                t = time.perf_counter()
                model(tensors, w)
                sync(device)
                pure = 1000 * (time.perf_counter() - t)
                sync(device)
                t = time.perf_counter()
                fresh = engine.extract_est_features(group.genotype.ms)
                tensors, options = feature(fresh)
                logits, a, b = model(tensors, w)
                actions = logits.argmax(-1)
                frac = (a / (a + b)).gather(-1, actions[..., None]).squeeze(-1)
                result = execute_policy(
                    engine,
                    fresh,
                    options,
                    actions.cpu().numpy()[0],
                    frac.cpu().numpy()[0],
                    endpoint=True,
                )
                sync(device)
                combined = 1000 * (time.perf_counter() - t)
                assert len(result["bills"]) == 20
                if i >= 2:
                    samples.append(pure)
                    all_times.append(combined)
                    zero.append(float(logits.softmax(-1)[..., 0].mean()))
                    logits[..., 0] -= float(model.action[-1].bias[0])
                    untreated.append(float(logits.softmax(-1)[..., 0].mean()))
            records.append(
                {
                    "device": str(device),
                    "jobs": n,
                    "warmups": 2,
                    "skeletons": 10,
                    "forward_ms": pct(samples),
                    "end_to_end_ms": pct(all_times),
                    "expected_initial_zero_rate": median(zero),
                    "same_logits_without_bias": median(untreated),
                }
            )
    return records


def equal(left: Any, right: Any) -> bool:
    """Check exact nested model/optimizer equality across process boundaries."""
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(equal(a, b) for a, b in zip(left, right, strict=True))
        )
    return bool(left == right)


def phase(args: argparse.Namespace) -> None:
    """Run the 2-step initial and independently executed 1-step resume paths."""
    device = torch.device(args.device)
    torch.set_num_threads(1)
    # Exact-resume equality is checked with deterministic scatter kernels.
    torch.use_deterministic_algorithms(True)
    model, optim = components(device, 42103, 3e-4)
    label = {"seed": 42103, "cpp_workers": args.cpp_workers, "smoke": True}
    state: dict[str, Any] = {"settings": label, "scale": 0.1, "history": [], "global_step": 0}
    target = args.work / "latest.pt"
    if args.resume:
        state = restore(target, model, optim, device, label)
        assert state["global_step"] == len(state["history"]) == 2
    cases = inputs(args.dev, 200, 2)
    for step in range(state["global_step"], 3 if args.resume else 2):
        stats, scale, _ = update(
            model,
            optim,
            [cases[step % 2]],
            device=device,
            seed=42110 + step,
            scale=state["scale"],
            microbatch=1,
            entropy=0.01,
            trajectories=4,
            preferences=2,
            cpp_workers=args.cpp_workers,
            audit=True,
        )
        tracked = {
            k: stats[k]
            for k in ("loss", "spread", "reward_mean", "zero_anchor_rate", "fallback_rate")
        }
        state.update(global_step=step + 1, scale=scale)
        state["history"].append(tracked)
    checkpoint(target, model, optim, state)
    if not args.resume:
        expected = restore(target, model, optim, device, label)
        stats, scale, _ = update(
            model,
            optim,
            [cases[0]],
            device=device,
            seed=42112,
            scale=expected["scale"],
            microbatch=1,
            entropy=0.01,
            trajectories=4,
            preferences=2,
            cpp_workers=args.cpp_workers,
            audit=True,
        )
        expected.update(global_step=3, scale=scale)
        expected["history"].append(
            {
                k: stats[k]
                for k in ("loss", "spread", "reward_mean", "zero_anchor_rate", "fallback_rate")
            }
        )
        checkpoint(args.work / "expected.pt", model, optim, expected)
    else:
        left = torch.load(target, map_location="cpu", weights_only=True)
        right = torch.load(args.work / "expected.pt", map_location="cpu", weights_only=True)
        checks = {
            k: equal(left[k], right[k])
            for k in ("model", "optimizer", "scale", "history", "settings")
        }
        if not all(checks.values()):
            raise AssertionError(checks)
        dump(
            args.work / "resume.json",
            {
                "status": "PASS",
                "initial_steps": 2,
                "resumed_step": 3,
                "equality": checks,
                "device": str(device),
                "last": state["history"][-1],
            },
        )


def throughput(
    dev: Path, device: torch.device, workers: int, batch: int, micro: int
) -> list[dict[str, Any]]:
    """Measure real AdamW throughput by size on a disposable CUDA model."""
    model, optim = components(device, 56324, 3e-4)
    global_rows: list[dict[str, Any]] = []
    latencies = {r["jobs"]: r["end_to_end_ms"]["p50"] for r in latency(dev, device)}
    for n in (50, 100, 200):
        c0 = time.perf_counter()
        rows = inputs(dev, n, batch)
        cache_per_instance = (time.perf_counter() - c0) / batch
        torch.cuda.reset_peak_memory_stats(device)
        update_times = []
        scale = 0.1
        for i in range(4):
            result, scale, micro = update(
                model,
                optim,
                rows,
                device=device,
                seed=832400 + i,
                scale=scale,
                microbatch=micro,
                entropy=0.01,
                trajectories=8,
                preferences=4,
                cpp_workers=workers,
            )
            sync(device)
            if i:
                update_times.append(result["update_seconds"])
        global_rows.append(
            {
                "jobs": n,
                "traj_per_sec": batch * 32 / median(update_times),
                "step_p50_seconds": median(update_times),
                "microbatch": micro,
                "estimated_cache_seconds": cache_per_instance * 6000,
                "latency_K20_ms": latencies[n],
                "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            }
        )
    return global_rows


def estimate(rows: list[dict[str, Any]], batch: int, schedule: str) -> dict[str, Any]:
    """Compute ETA from the real schedule including replay and independent validation."""
    by_size = {r["jobs"]: r for r in rows}
    plans = curriculum(schedule)
    seconds = sum(by_size[n]["estimated_cache_seconds"] for n in by_size)
    totals = {"steps": 0, "traj_count": 0, "validation_seconds": 0.0}
    for ep, n in enumerate(plans):
        batches = size_batches({50: 1000, 100: 1000, 200: 1000}, n, batch, 2026113003, ep)
        validation = by_size[n]["latency_K20_ms"] * 0.1
        totals["steps"] += len(batches)
        totals["validation_seconds"] += validation
        for b in batches:
            count = len(b) * 32
            totals["traj_count"] += count
            seconds += count / by_size[b[0][0]]["traj_per_sec"]
    return {
        "curriculum": schedule,
        "batch_size": batch,
        "training_eta_seconds": seconds + totals["validation_seconds"],
        **totals,
        "scope": "Measured 3 updates after warmup per scale plus cache/validation estimates; MVP excluded.",
    }


def main() -> None:
    """Run only bounded smoke or server throughput, with an independent resume process."""
    t = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpp-workers", type=int, default=1)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--controller", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.work:
        phase(a)
        return
    torch.set_num_threads(1)
    if not a.controller:
        flags = ["--remote"] if a.remote else []
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                __file__,
                "--dev",
                str(a.dev),
                "--out",
                str(a.out),
                "--device",
                a.device,
                "--cpp-workers",
                str(a.cpp_workers),
                "--controller",
                *flags,
            ],
            timeout=400 if a.remote else 113,
            check=False,
        )
        raise SystemExit(result.returncode)
    d = torch.device(a.device)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    dev = a.dev.resolve()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "status": "PASS",
        "torch": torch.__version__,
        "python": sys.version.split()[0],
    }
    devices = [d] if a.remote else [torch.device("cpu"), d]
    receipt["latency"] = [row for device in devices for row in latency(dev, device)]
    with tempfile.TemporaryDirectory(dir=a.out.parent) as name:
        folder = Path(name)
        cmd = [
            sys.executable,
            "-B",
            __file__,
            "--dev",
            str(dev),
            "--out",
            str(a.out),
            "--device",
            a.device,
            "--cpp-workers",
            str(a.cpp_workers),
            "--work",
            str(folder),
        ]
        environment = dict(
            os.environ,
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        for flags in ([], ["--resume"]):
            timeout = 150 if a.remote else max(1.0, 110 - (time.perf_counter() - t))
            subprocess.run(cmd + flags, env=environment, timeout=timeout, check=True)
        receipt["resume"] = json.loads((folder / "resume.json").read_bytes())
    if a.remote:
        receipt["gpu"] = {
            "name": torch.cuda.get_device_name(d),
            "memory_mib": torch.cuda.get_device_properties(d).total_memory / 2**20,
        }
        receipt["throughput"] = throughput(dev, d, a.cpp_workers, 8, 4)
        estimates = [
            estimate(receipt["throughput"], 8, c)
            for c in (
                "50x4,100x6,200x10",
                "50x2,100x3,200x5",
                "50x1,100x1,200x2",
                "50x1,100x1,200x1",
            )
        ]
        receipt["estimates"] = estimates
        receipt["recommended"] = next(
            (q for q in estimates if q["training_eta_seconds"] <= 14400), estimates[-1]
        )
        so = next((Path(__file__).resolve().parents[1] / "build/neural_timing").glob("*.so"))
        import hashlib

        receipt["native_sha256"] = hashlib.sha256(so.read_bytes()).hexdigest()
    receipt["elapsed_seconds"] = time.perf_counter() - t
    assert a.remote or receipt["elapsed_seconds"] < 120
    dump(a.out, receipt)
    print(
        json.dumps(
            {
                "status": "PASS",
                "seconds": receipt["elapsed_seconds"],
                "recommended": receipt.get("recommended"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
