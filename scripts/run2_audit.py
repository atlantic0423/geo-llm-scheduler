"""Verify Run 2 preflight and record paired live health snapshots."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from geo_llm_scheduler.experiments.stress_v2.ledger import dump

ARMS = ("run_gpu0_bc_rl", "run_gpu1_pure_rl")
NAMES = ("BC_WARMSTART_RL", "PURE_RL")
METRICS = (
    "changed_rate",
    "pure_changed_rate",
    "pure_move_rate",
    "pure_moves_mean",
    "operation_argmax_nonzero_rate",
    "advantage_rms",
    "grad_norm",
    "fallback_rate",
    "positive_reward_rate",
    "zero_anchor_rate",
    "traj_per_sec",
)


def read(path: Path | str) -> Any:
    """Read a complete JSON control artifact."""
    return json.loads(Path(path).read_bytes())


def sha(path: Path | str) -> str:
    """Digest one artifact without interpreting its contents."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lines(path: Path) -> list[dict[str, Any]]:
    """Accept newline-terminated status records, including while a writer is active."""
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def calibration() -> None:
    """Compare loss calibration across Windows and the offline Linux Python."""
    local = read("run2_config/run2_calibration.json")
    remote = read("preflight_calibration/run2_calibration.json")
    for key in (
        "verified_origin_count",
        "train_index_sha256",
        "origin_max_abs_errors",
        "checks",
        "perturbations",
    ):
        assert remote[key] == local[key], key
    for key in ("gamma", "fallback_penalty"):
        assert math.isclose(remote[key], local[key], rel_tol=1e-10, abs_tol=1e-12), key


def _equal(a: Any, b: Any) -> bool:
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    return bool(a == b)


def preflight() -> None:
    """Check identical fresh/resumed RL state, finite nontrivial rollouts and throughput."""
    import torch

    calibration()
    folders = [Path("preflight0"), Path("preflight1")]
    for folder in (*folders, Path("preflight_resume")):
        assert read(folder / "status.json")["state"] == "training_complete"
    assert (folders[0] / "bc_end.pt").is_file()
    equal = {}
    for ckpt in ("latest.pt", "best_50.pt", "best_100.pt", "best_200.pt"):
        fresh = torch.load(folders[1] / ckpt, map_location="cpu", weights_only=True)
        resumed = torch.load(Path("preflight_resume") / ckpt, map_location="cpu", weights_only=True)
        equal[ckpt] = _equal(
            {k: v for k, v in fresh.items() if k != "elapsed_s"},
            {k: v for k, v in resumed.items() if k != "elapsed_s"},
        )
    assert all(equal.values()), equal
    cfg = [read(p / "training_settings.json") for p in folders]
    assert cfg[0]["initial_weight_sha256"] == cfg[1]["initial_weight_sha256"]
    by_arm = {}
    nominal = {50: 750, 100: 1000, 200: 1000}
    max_rounds = {50: 15, 100: 15, 200: 20}
    early_rounds = {50: 4, 100: 4, 200: 6}
    for i, (name, folder) in enumerate(zip(NAMES, folders, strict=True)):
        rows = lines(folder / "train_progress.jsonl")
        summary: dict[int, Any] = {}
        for size in nominal:
            group = [row for row in rows if row["jobs"] == size]
            median = {k: statistics.median(row[k] for row in group) for k in METRICS}
            assert all(math.isfinite(v) for v in median.values())
            assert all(
                median[key] > 0
                for key in ("changed_rate", "pure_changed_rate", "advantage_rms", "grad_norm")
            )
            wall = statistics.median(row["update_seconds"] for row in group[1:])
            summary[size] = dict(metrics=median, step_median_seconds=wall, rows=len(group))
        bc = (
            statistics.median(r["update_seconds"] for r in lines(folder / "bc_progress.jsonl"))
            * 4500
            if i == 0
            else 0
        )
        by_arm[name] = {
            "sizes": summary,
            "bc_update_est_seconds": bc,
            "rl_update_est_early_s": sum(
                summary[n]["step_median_seconds"] * nominal[n] * early_rounds[n] for n in nominal
            ),
            "rl_update_est_max_s": sum(
                summary[n]["step_median_seconds"] * nominal[n] * max_rounds[n] for n in nominal
            ),
        }
    (native,) = Path("build/neural_timing").glob("*.so")
    parity = read("preflight_exact/cpp_vs_python_diff.json")
    assert max(v["absolute"] for v in parity["max_errors"].values()) == 0
    dump(
        Path("run2_preflight.json"),
        {
            "status": "PASS",
            "native_sha256": sha(native),
            "training_config": cfg,
            "resume_equality": equal,
            "arms": by_arm,
            "cpp_verified_points": parity["verified_points"],
            "calibration": read("preflight_calibration/run2_calibration.json"),
        },
    )


def launch(started: str, pid0: str, pid1: str) -> None:
    """Bind each process and formal entry command to the frozen deployment."""
    record = read("BUNDLE_MANIFEST.json")
    pids = (int(pid0), int(pid1))
    preflight = read("run2_preflight.json")
    for gpu, folder in enumerate(ARMS):
        dump(
            Path(folder) / "launch_meta.json",
            {
                **record,
                "arm": NAMES[gpu],
                "gpu": gpu,
                "pid": pids[gpu],
                "started_utc": started,
                "native_sha256": preflight["native_sha256"],
                "calibration_sha256": sha("run2_config/run2_calibration.json"),
                "teacher_sha256": sha("run2_config/run2_teacher.json"),
                "command": (
                    f"bash scripts/launch_neural_run2.sh worker {gpu} {NAMES[gpu]} {folder}"
                ),
            },
        )


def snapshot(filename: Path) -> None:
    """Observe both arms and recent trajectory-level policy health without changing the run."""
    data: dict[str, object] = {"utc": datetime.now(timezone.utc).isoformat(), "arms": {}}
    arms: dict[str, Any] = {}
    for gpu, folder in enumerate(ARMS):
        path = Path(folder)
        meta = read(path / "launch_meta.json")
        os.kill(meta["pid"], 0)
        children = subprocess.check_output(["pgrep", "-P", str(meta["pid"])], text=True).split()
        assert any(
            f"CUDA_VISIBLE_DEVICES={gpu}".encode()
            in (Path("/proc") / child / "environ").read_bytes().split(b"\0")
            for child in children
        )
        gpu_line = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        app = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        assert len(app.splitlines()) == 1, app
        stderr = (path / "train.stderr").read_text(errors="replace")
        assert not any(k in stderr.lower() for k in ("out of memory", "traceback", "runtimeerror"))
        rows = lines(path / "train_progress.jsonl")[-100:]
        assert len(rows) == 100 and all(row["mode"] == "RL" for row in rows)
        recent = {k: statistics.median(row[k] for row in rows) for k in METRICS}
        healthy = (
            all(math.isfinite(x) for x in recent.values())
            and recent["changed_rate"] > 0
            and recent["pure_changed_rate"] > 0
            and recent["advantage_rms"] > 1e-8
            and recent["grad_norm"] > 1e-6
            and recent["fallback_rate"] < 0.10
        )
        arms[NAMES[gpu]] = dict(
            pid=meta["pid"],
            child_pids=children,
            nvml_host_app=app,
            gpu=gpu_line,
            first_step=rows[0]["global_step"],
            last_step=rows[-1]["global_step"],
            jobs=rows[-1]["jobs"],
            cap=rows[-1]["cap"],
            medians=recent,
            healthy=healthy,
            stderr_bytes=len(stderr.encode()),
            bc_validation=read(path / "bc_validation.json") if gpu == 0 else None,
        )
    data["arms"] = arms
    dump(filename, data)
    print(json.dumps(data))


if __name__ == "__main__":
    if sys.argv[1] == "preflight":
        preflight()
    elif sys.argv[1] == "calibration":
        calibration()
    elif sys.argv[1] == "launch":
        launch(*sys.argv[2:])
    elif sys.argv[1] == "snapshot":
        snapshot(Path(sys.argv[2]))
    else:
        raise ValueError(sys.argv[1])
