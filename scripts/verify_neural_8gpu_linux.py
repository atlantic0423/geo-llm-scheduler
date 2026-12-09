"""Offline Linux native, T1 CPU and Torch CUDA compatibility smoke."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from train_ms_ppo import configure_torch, init_model, load_episode

from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.data import indexed_entries
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.ms_policy import WORK_NAMES
from geo_llm_scheduler.neural_timing.ms_ppo import WorkScale
from geo_llm_scheduler.neural_timing.run2 import infer


def main() -> None:
    """Audit the real Linux extension and the three frozen CPU timing heads."""
    scratch = Path(sys.argv[1])
    data = scratch / "data"
    configure_torch()
    device = torch.device("cpu")
    model = init_model(31002, device)
    rows = indexed_entries(data, "train")
    for jobs in (50, 100, 200):
        row = next(r for r in rows if r["jobs"] == jobs)
        result = load_episode(
            (
                data,
                "train",
                row,
                31002,
                model.scorer(),
                "actor",
                32,
                WorkScale((1.0,) * len(WORK_NAMES), 32.0),
            )
        )
        if not result.audited:
            raise AssertionError("Missing final archive exact audit")
        trust = data / row["input"]
        pool = data / row["skeletons"]
        if pool.resolve().relative_to(data.resolve()).parts[:2] != ("skeletons", "train"):
            raise ValueError("Training skeleton escaped the frozen split")
        raw = pool.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["skeleton_sha256"]:
            raise ValueError("Frozen training skeleton SHA mismatch")
        import json

        env = BatchEngine(load_instance(trust))
        group = env.extract_est_features(tuple(json.loads(raw)[0]["ms"]))
        t1 = TimingPolicy().to(device)
        state = torch.load(
            scratch / f"weights/best_{jobs}.pt", map_location=device, weights_only=True
        )
        t1.load_state_dict(state["model"])
        result_t1 = infer(t1, env, group, device, state["settings"]["run2_caps"][str(jobs)])
        for i in range(len(result_t1["starts"])):
            cert = env.certify_row(group, result_t1, i, diagnostics=False)
            if not cert.evaluation.feasible or cert.evaluation.objectives != (
                result_t1["flows"][i],
                result_t1["bills"][i],
            ):
                raise AssertionError("T1 exact mismatch")
        print(
            jobs,
            "spatial exact points",
            result.audited,
            "T1 exact",
            len(result_t1["starts"]),
            flush=True,
        )
    if torch.cuda.device_count() != 8:
        raise RuntimeError("All eight CUDA devices must be visible in readiness preflight")
    for i in range(8):
        gpu = torch.device(f"cuda:{i}")
        x = torch.ones(16, device=gpu)
        if x.sum().item() != 16.0:
            raise RuntimeError(f"CUDA device {i} failed")


if __name__ == "__main__":
    main()
