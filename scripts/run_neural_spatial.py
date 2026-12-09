"""Run one research arm on hash-pinned validation inputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.data import indexed_entries
from geo_llm_scheduler.neural_timing.spatial_search import Supplement, search_spatial

BUDGET = {50: 600, 100: 1200, 200: 2400}
NEURAL_SLOTS = (0, 3, 6, 9, 12, 15, 18)
DEV_CASES = ("F05_200", "F06_200", "F09_200", "F10_200")


def digest(path: Path) -> str:
    """Return the file identity used in deployment and run manifests."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_supplement(
    path: Path,
    checkpoint_sha256: str,
    index_sha256: str,
    device_name: str,
) -> Supplement:
    """Load a caller-pinned Run 2 policy once and return only its seven learned slots."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from geo_llm_scheduler.neural_timing.model import TimingPolicy
    from geo_llm_scheduler.neural_timing.run2 import WEIGHTS, infer

    if digest(path) != checkpoint_sha256:
        raise ValueError("Checkpoint SHA256 mismatch")
    device = torch.device(device_name)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = torch.load(path, map_location=device, weights_only=True)
    settings = weights["settings"]
    if (
        settings.get("index_sha256") != index_sha256
        or settings.get("run2_caps", {}).get("200") != 8
        or settings.get("arm") != "BC_WARMSTART_RL"
    ):
        raise ValueError("Expected a 200-job Run 2 warm-start checkpoint matching the dataset")
    model = TimingPolicy().to(device)
    model.load_state_dict(weights["model"])
    model.eval()
    grid = WEIGHTS[list(NEURAL_SLOTS)].copy()

    def decorate(engine: BatchEngine, group: NativeWitnesses) -> dict[str, Any]:
        return infer(model, engine, group, device, 8, weights=grid, include_est=False)

    return decorate


def instance_spec(
    data: Path,
    index_sha256: str,
    jobs: int,
    case_index: int,
) -> tuple[Path, dict[str, Any]]:
    """Resolve exactly one signed validation entry without scanning any other panel."""
    if digest(data / "train_index.json") != index_sha256:
        raise ValueError("Frozen input index SHA256 mismatch")
    cases = [r for r in indexed_entries(data, "validation") if r["jobs"] == jobs]
    if not 0 <= case_index < len(cases):
        raise ValueError("Case index is outside the declared frozen validation split")
    entry = cases[case_index]
    path = (data / entry["input"]).resolve()
    if not path.is_relative_to((data / "inputs" / "validation").resolve()):
        raise ValueError("Only the signed frozen validation inputs are allowed")
    if digest(path) != entry["sha256"]:
        raise ValueError("Frozen instance SHA256 mismatch")
    return path, entry


def dev_instance_spec(
    data: Path, manifest_sha256: str, jobs: int, case: str
) -> tuple[Path, dict[str, Any]]:
    """Resolve a preregistered public-Dev case through its pinned manifest."""
    if jobs != 200 or case not in DEV_CASES:
        raise ValueError("This Dev screening protocol allows four 200-job cases only")
    manifest = data / "manifest.json"
    if digest(manifest) != manifest_sha256:
        raise ValueError("Public Dev manifest SHA256 mismatch")
    rel = f"dev_30/{case}.json"
    values = json.loads(manifest.read_bytes())
    declared = values["inputs"][rel]
    path = (data / rel).resolve()
    if not path.is_relative_to((data / "dev_30").resolve()) or digest(path) != declared:
        raise ValueError("Public Dev instance failed its pinned manifest check")
    return path, {"opaque": case, "sha256": declared}


def _write_arm(out: Path, result: dict[str, Any], manifest: dict[str, Any]) -> str:
    out.mkdir(parents=True, exist_ok=True)
    result["manifest"] = {**manifest, "terminal_polish": result.get("terminal_enabled", False)}
    result_file = out / "result.json"
    dump(result_file, result)
    checksum = digest(result_file)
    dump(
        out / "status.json",
        {
            "state": result["state"],
            "stop": result["stop"],
            "result_sha256": checksum,
            "counts": result.get("counts", {}),
            "archive_size": len(result.get("archive", ())),
            "branch_archive_sizes": result.get("branch_archive_sizes", {}),
            "elapsed_s": result["elapsed_s"],
        },
    )
    return checksum


def main() -> None:
    """Run a single rule or hybrid-archive experiment and save auditable results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--jobs", type=int, choices=tuple(BUDGET), required=True)
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--case-index", type=int)
    panel.add_argument("--dev-case", choices=DEV_CASES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--arm", choices=("rule", "hybrid_archive", "est", "selective_k4"), required=True
    )
    ending = parser.add_mutually_exclusive_group()
    ending.add_argument(
        "--terminal-polish",
        action="store_true",
        help="Reserve the last 5%% for exact timing-only archive refinement",
    )
    ending.add_argument("--terminal-fork", action="store_true")
    parser.add_argument("--polish-first", action="store_true")
    parser.add_argument("--seconds", type=float, help="Explicit short-budget development override")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.polish_first and not args.terminal_fork:
        parser.error("--polish-first requires --terminal-fork")
    if args.dev_case and args.arm == "hybrid_archive":
        parser.error("The public Dev screening excludes the learned supplement")
    if args.arm == "hybrid_archive":
        if args.jobs != 200 or not args.checkpoint or not args.checkpoint_sha256:
            parser.error("The approved learning arm needs 200 jobs and a SHA-pinned checkpoint")
    elif args.checkpoint or args.checkpoint_sha256:
        parser.error("Pass a checkpoint only to the hybrid_archive arm")
    seconds = BUDGET[args.jobs] if args.seconds is None else args.seconds
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("Budget must be positive and finite")
    if args.out.exists():
        parser.error("Use a fresh run directory")

    started = perf_counter()
    args.out.mkdir(parents=True)
    initial = {"state": "initializing", "budget_s": seconds, "arm": args.arm}
    dump(args.out / "status.json", initial)
    if args.dev_case:
        path, entry = dev_instance_spec(args.data, args.index_sha256, args.jobs, args.dev_case)
    else:
        path, entry = instance_spec(args.data, args.index_sha256, args.jobs, args.case_index)
    problem = load_instance(path)
    if len(problem.jobs) != args.jobs:
        raise ValueError("Indexed job count does not match the domain instance")
    serve = (
        build_supplement(args.checkpoint, args.checkpoint_sha256, args.index_sha256, args.device)
        if args.checkpoint
        else None
    )

    def progress(row: dict[str, Any]) -> None:
        dump(args.out / "status.json", row)

    result = search_spatial(
        problem,
        args.seed,
        seconds,
        supplement=serve,
        started_at=started,
        on_progress=progress,
        terminal_polish=args.terminal_polish,
        terminal_fork=args.terminal_fork,
        polish_first=args.polish_first,
        est_only=args.arm == "est",
        selective_k4=args.arm == "selective_k4",
    )
    repo = Path(__file__).resolve().parents[1]
    command = ["git", "-C", str(repo)]
    native = importlib.util.find_spec("_neural_timing")
    assert native is not None and native.origin is not None
    manifest = {
        "seed": args.seed,
        "jobs": args.jobs,
        "case_index": args.case_index,
        "dev_case": args.dev_case,
        "instance": entry["opaque"],
        "input_sha256": entry["sha256"],
        "index_sha256": args.index_sha256,
        "checkpoint_sha256": args.checkpoint_sha256,
        "native_sha256": digest(Path(native.origin)),
        "source_commit": subprocess.check_output(
            [*command, "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_git_status": subprocess.check_output(
            [*command, "status", "--porcelain"], text=True
        ).strip(),
        "mode": "development_short" if args.seconds is not None else "default_budget",
        "terminal_fork": args.terminal_fork,
        "learned_slots": list(NEURAL_SLOTS) if serve is not None else [],
        "device": args.device if serve is not None else None,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.terminal_fork:
        dump(args.out / "snapshot.json", result.pop("snapshot"))
        result["branch_archive_sizes"] = {
            label: len(arm["archive"]) for label, arm in result["branches"].items()
        }
        result["branches"] = {
            label: _write_arm(args.out / label, arm, manifest)
            for label, arm in result["branches"].items()
        }
    digest_result = _write_arm(args.out, result, manifest)
    print(
        json.dumps(
            {
                "state": result["state"],
                "arm": args.arm,
                "instance": entry["opaque"],
                "elapsed_s": result["elapsed_s"],
                "archive_size": len(result.get("archive", ())),
                "branch_archive_sizes": result.get("branch_archive_sizes", {}),
                "result_sha256": digest_result,
            }
        ),
        flush=True,
    )
    if result["state"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
