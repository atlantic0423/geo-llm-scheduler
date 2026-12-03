"""Run the additive G1.5 18-source candidate-pool & block-leverage diagnostic."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import geo_llm_scheduler
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.upper_v2_g1 import (
    BASE,
    PHASES,
    Limits,
    Source,
    calibration_medians,
    stage_draws,
)
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import (
    digest,
    encoded,
    input_path,
    require_public_root,
)
from geo_llm_scheduler.neural_timing.upper_v2_g15_diag import (
    analyze_diag_sources,
    render_diag_report,
    run_diag_source,
    select_diag_18,
)

WORKTREE = Path(__file__).resolve().parents[1]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
PROTOCOL_VERSION = "g15_v2"
DIAG_CODE = WORKTREE / "src/geo_llm_scheduler/neural_timing/upper_v2_g15_diag.py"


def _publish(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.link(temp, path)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite conflicting artifact: {path}") from None
    finally:
        temp.unlink()


def _load_artifact(
    path: Path, expected_identity: dict[str, Any] | None = None, *, raw: bytes | None = None
) -> dict[str, Any]:
    if raw is None:
        raw = path.read_bytes()
    envelope = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    if expected_identity is not None and envelope["identity"] != expected_identity:
        raise ValueError(f"Artifact provenance mismatch: {path}")
    if envelope["data_sha256"] != digest(encoded(envelope["data"])):
        raise ValueError(f"Artifact content digest mismatch: {path}")
    return dict(envelope["data"])


def _save_artifact(path: Path, identity: dict[str, Any], data: dict[str, Any]) -> None:
    raw = encoded({"identity": identity, "data_sha256": digest(encoded(data)), "data": data})
    _publish(path, gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def _load_manifest_and_norms(
    g1_out: Path, train_root: Path | None, *, smoke: bool
) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    manifest_path = g1_out / "g1_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if train_root is not None:
        idx_sha = digest((train_root / "train_index.json").read_bytes())
        if idx_sha != manifest["train_index_sha256"]:
            raise ValueError("Training index SHA disagrees with frozen manifest")
    manifest_sha = digest(manifest_bytes)
    norm_path = g1_out / "calibration_DE.json"
    raw = norm_path.read_bytes()
    norm_mode = json.loads(raw)["identity"]["smoke"]
    if type(norm_mode) is not bool or (norm_mode and not smoke):
        raise ValueError("Formal G1.5 requires formal G1 calibration")
    norms = _load_artifact(
        norm_path,
        dict(schema=1, code_base=BASE, manifest=manifest_sha, smoke=norm_mode, kind="norms"),
        raw=raw,
    )
    if norms["norms"] != calibration_medians(norms["rows"]):
        raise ValueError("G1 calibration medians disagree with the recovered rows")
    if not smoke and norms["limits"] != asdict(Limits()):
        raise ValueError("Unexpected formal G1 calibration limits")
    return manifest, manifest_sha, norms, digest(raw)


def _cohort(manifest: dict[str, Any], smoke: bool) -> list[dict[str, Any]]:
    rows = select_diag_18(manifest)
    if not smoke:
        return rows
    return [next(r for r in rows if r["jobs"] == 50 and r["arm"] == "v2fast")]


def _problem(train_root: Path, row: dict[str, Any]) -> Any:
    path = input_path(train_root, row["input"], "inputs/train")
    if digest(path.read_bytes()) != row["sha256"]:
        raise ValueError(f"Frozen input SHA mismatch: {path}")
    return load_instance(path)


def _diag_identity(
    manifest_sha: str,
    cal_sha: str,
    row: dict[str, Any],
    smoke: bool,
    max_proposals: int | None,
    g1_source_sha256: str | None,
) -> dict[str, Any]:
    if not smoke and not g1_source_sha256:
        raise ValueError("Formal G1.5 requires the historical source digest")
    identity = {
        "schema": 2,
        "protocol_version": PROTOCOL_VERSION,
        "kind": "g15_diag_source",
        "code_base": BASE,
        "diag_code_sha256": digest(DIAG_CODE.read_bytes()),
        "runner_code_sha256": digest(Path(__file__).read_bytes()),
        "manifest": manifest_sha,
        "calibration_sha256": cal_sha,
        "source": row["opaque"],
        "input_sha256": row["sha256"],
        "smoke": smoke,
        "max_proposals": max_proposals,
    }
    if not smoke:
        identity["g1_source_sha256"] = g1_source_sha256
    return identity


def _load_g1_source(
    g1_out: Path, manifest_sha: str, cal_sha: str, norms: dict[str, Any], row: dict[str, Any]
) -> tuple[list[dict[str, Any]], str]:
    path = g1_out / "sources" / f"{row['opaque']}.json.gz"
    raw = path.read_bytes()
    data = _load_artifact(
        path,
        dict(
            schema=1,
            code_base=BASE,
            manifest=manifest_sha,
            smoke=False,
            kind="source",
            source=row["opaque"],
            input_sha256=row["sha256"],
            calibration_sha256=cal_sha,
            limits=norms["limits"],
        ),
        raw=raw,
    )
    if any(data["source"][k] != row[k] for k in ("opaque", "jobs", "family", "fold", "arm")):
        raise ValueError(f"Historical source metadata mismatch: {path}")
    stages = data["stages"]
    if (
        tuple(s["stage"] for s in stages) != PHASES
        or tuple(s["draw"] for s in stages) != stage_draws(data["live_completed_draws"])
        or not all(re.fullmatch(r"[a-f0-9]{64}", s.get("live_block_sha256", "")) for s in stages)
    ):
        raise ValueError(f"Invalid historical stage set: {path}")
    return stages, digest(raw)


def _run_source_cmd(args: argparse.Namespace) -> None:
    manifest, manifest_sha, norms, cal_sha = _load_manifest_and_norms(
        args.g1_out, args.train_root, smoke=args.smoke
    )
    rows = _cohort(manifest, args.smoke)
    if args.source_id is not None:
        chosen = [r for r in rows if r["opaque"] == args.source_id]
        if len(chosen) != 1:
            raise ValueError("Requested source_id is not in the selected G1.5 panel")
    else:
        if not 0 <= args.shard_index < args.shards <= len(rows):
            raise ValueError("Shard index/count outside G1.5 cohort")
        chosen = rows[args.shard_index :: args.shards]

    limits = Limits(max_proposals=args.max_proposals) if args.smoke else None
    for row in chosen:
        dst = args.out / "sources" / f"{row['opaque']}.json.gz"
        stages, source_sha = (
            (None, None)
            if args.smoke
            else _load_g1_source(args.g1_out, manifest_sha, cal_sha, norms, row)
        )
        ident = _diag_identity(
            manifest_sha, cal_sha, row, args.smoke, args.max_proposals, source_sha
        )
        if dst.exists():
            _load_artifact(dst, ident)
            print(f"verified existing {row['opaque']}", flush=True)
            continue
        stage_targets = None
        if stages is not None:
            stage_targets = [
                (int(s["stage"]), int(s["draw"]), str(s["live_block_sha256"])) for s in stages
            ]
        src = Source(row["opaque"], row["jobs"], row["family"], row["fold"], row["arm"])
        problem = _problem(args.train_root, row)
        result = run_diag_source(
            problem,
            src,
            norms["norms"][str(src.jobs)],
            stage_targets=stage_targets,
            limits=limits,
            historical_stages=stages,
            progress=lambda msg: print(msg, flush=True),
        )
        _save_artifact(dst, ident, result)
        print(
            f"completed {src.opaque} [{src.jobs}/{src.arm}]: "
            f"{result['wall_seconds']:.1f}s ({result['rss_peak_gib']:.3f} GiB)",
            flush=True,
        )


def _analyze_cmd(args: argparse.Namespace) -> None:
    manifest, manifest_sha, norms, cal_sha = _load_manifest_and_norms(
        args.g1_out, args.train_root, smoke=args.smoke
    )
    rows = _cohort(manifest, args.smoke)
    results = []
    for row in rows:
        dst = args.out / "sources" / f"{row['opaque']}.json.gz"
        source_sha = (
            None
            if args.smoke
            else _load_g1_source(args.g1_out, manifest_sha, cal_sha, norms, row)[1]
        )
        ident = _diag_identity(
            manifest_sha, cal_sha, row, args.smoke, args.max_proposals, source_sha
        )
        results.append(_load_artifact(dst, ident))
    report = analyze_diag_sources(results)
    report["manifest_sha256"] = manifest_sha
    report["calibration_sha256"] = cal_sha
    report["smoke"] = args.smoke
    _publish(args.out / "g15_diag_report.json", encoded(report))
    _publish(args.out / "G15_DIAG_REPORT.md", render_diag_report(report).encode("utf-8"))
    print(f"wrote {args.out / 'G15_DIAG_REPORT.md'}", flush=True)


def main() -> None:
    """Validate worktree and single-thread isolation, then run one G1.5 stage."""
    if geo_llm_scheduler.__file__ is None or not Path(
        geo_llm_scheduler.__file__
    ).resolve().is_relative_to(WORKTREE / "src"):
        raise RuntimeError("geo_llm_scheduler did not import from target research worktree")
    if any(os.environ.get(key) != "1" for key in THREADS):
        raise RuntimeError(f"Set single-thread environment variables: {', '.join(THREADS)}")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--g1-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-proposals", type=int)
    sub = parser.add_subparsers(dest="stage", required=True)
    run_p = sub.add_parser("run-source")
    run_p.add_argument("--source-id")
    run_p.add_argument("--shards", type=int, default=1)
    run_p.add_argument("--shard-index", type=int, default=0)
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(WORKTREE):
        parser.error("Output directory must remain outside the git worktree")
    require_public_root(args.train_root)
    require_public_root(args.g1_out)
    if not args.smoke and args.max_proposals is not None:
        parser.error("--max-proposals requires --smoke")
    if args.stage == "run-source":
        _run_source_cmd(args)
    else:
        _analyze_cmd(args)


if __name__ == "__main__":
    main()
