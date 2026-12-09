"""Bound the complete wiring check to less than two minutes, without formal training."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _child(dev: Path, out: Path, require_cuda: bool) -> None:
    print("Smoke: importing tensor runtime", flush=True)
    from random import Random

    import numpy as np
    import torch

    from geo_llm_scheduler.experiments.stress_v2.ledger import dump
    from geo_llm_scheduler.io.loaders import load_instance
    from geo_llm_scheduler.neural_timing.batch import BatchEngine
    from geo_llm_scheduler.neural_timing.features import collate_features
    from geo_llm_scheduler.neural_timing.model import TimingPolicy
    from geo_llm_scheduler.neural_timing.pools import legal_paths, random_ms
    from geo_llm_scheduler.neural_timing.rule_curve import rule_curve
    from geo_llm_scheduler.neural_timing.trainer import (
        device_microbatch,
        inference,
        policy_samples,
        training_loss,
    )

    start = time.perf_counter()
    print("Smoke: imported tensor runtime", flush=True)
    torch.set_num_threads(1)
    checks: list[dict[str, Any]] = []
    assert [device_microbatch(x) for x in (8, 24)] == [1, 4]
    zero = torch.full((1, 1, 2, 7), -1e9)
    zero[..., 0] = 0
    shapes = torch.full_like(zero, 2.0).requires_grad_()
    sample = policy_samples(zero, shapes, shapes, count=2, rng=torch.Generator().manual_seed(1))
    assert not sample.indices.any() and not sample.fraction.any() and not sample.log_prob.any()
    cuda = torch.cuda.is_available()
    if require_cuda and not cuda:
        raise RuntimeError("CUDA is required for this server preflight")
    devices = ["cpu"] + (["cuda:0"] if cuda else [])
    clean = []
    for n in (50, 100, 200):
        problem = load_instance(dev / f"F06_{n}.json")
        ms = random_ms(problem, legal_paths(problem), Random(20261130 + n), by_region=True)
        env = BatchEngine(problem)
        group = env.extract_est_features(ms)
        assert group.fastest is not None
        rule = rule_curve(env, group, verify="all")
        assert len(rule["verified"]) == 20
        clean.append((env, group))
    for device_name in devices:
        print("Smoke: K=20 and one backward-only check on", device_name, flush=True)
        d = torch.device(device_name)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261130)
            network = TimingPolicy().to(d)
        count = [0]

        def encoded(*_args):
            count[0] += 1

        hook = network.global_encoder.register_forward_hook(encoded)
        if d.type == "cuda":
            torch.cuda.reset_peak_memory_stats(d)
        for env, group in clean:
            features, _ = collate_features([group])
            before = count[0]
            result = inference(network, env, group, d)
            assert count[0] == before + 1
            best = group.fastest
            assert best is not None
            assert tuple(result["starts"][0]) == tuple(best["starts"])
            assert all(np.isfinite(result["flows"]))
            checks.append(
                {
                    "device": device_name,
                    "jobs": len(group.problem.jobs),
                    "K": len(result["flows"]),
                    "static_encodes": 1,
                    "tariff_shape": list(features["tariffs"].shape),
                }
            )
        hook.remove()
        # One isolated backward pass per available device, no optimizer step
        # and no checkpoint. This only tests gradients and action/physics wiring.
        loss, metrics = training_loss(
            network,
            [clean[-1]],
            device=d,
            seed=20261130,
            entropy=0.01,
            scale=0.1,
            trajectories=2,
            preferences=2,
            audit=True,
        )
        assert torch.isfinite(loss)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
        assert torch.isfinite(grad)
        checks.append(
            {
                "device": device_name,
                "backward_only": True,
                "loss": float(loss.detach().cpu()),
                "gradient": float(grad.cpu()),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(d) if d.type == "cuda" else None,
                **metrics,
            }
        )
    dump(
        out,
        {
            "status": "PASS",
            "elapsed_child_seconds": time.perf_counter() - start,
            "optimizer_steps": 0,
            "checkpoint_files": 0,
            "device_profiles": {"8 GiB": 1, "24 GiB": 4},
            "torch_version": torch.__version__,
            "checks": checks,
        },
    )


def main() -> None:
    """Enforce a hard subprocess deadline, inclusive of all model imports."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    a = parser.parse_args()
    if a.child:
        _child(a.dev, a.out, a.require_cuda)
        return
    import json
    import tempfile

    t = time.perf_counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as folder:
        temp = Path(folder) / "internal.json"
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run(
            [sys.executable, "-B", __file__, "--dev", str(a.dev), "--out", str(temp), "--child"]
            + (["--require-cuda"] if a.require_cuda else []),
            check=True,
            timeout=115,
            env=env,
        )
        value = json.loads(temp.read_bytes())
    value["elapsed_process_seconds"] = time.perf_counter() - t
    assert value["elapsed_process_seconds"] < 120
    from geo_llm_scheduler.experiments.stress_v2.ledger import dump

    dump(a.out, value)
    print("bounded smoke", value["elapsed_process_seconds"], flush=True)


if __name__ == "__main__":
    main()
