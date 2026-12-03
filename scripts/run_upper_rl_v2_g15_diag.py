"""Run the additive G1.5 18-source candidate-pool & block-leverage diagnostic."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import geo_llm_scheduler
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.upper_v2_g1 import BASE, Limits, Source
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


def _load_artifact(path: Path, expected_identity: dict[str, Any] | None = None) -> dict[str, Any]:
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
    g1_out: Path, train_root: Path | None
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
    norms = _load_artifact(norm_path)
    return manifest, manifest_sha, norms, digest(norm_path.read_bytes())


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
    manifest_sha: str, cal_sha: str, row: dict[str, Any], smoke: bool, max_proposals: int | None
) -> dict[str, Any]:
    return {
        "schema": 1,
        "kind": "g15_diag_source",
        "code_base": BASE,
        "manifest": manifest_sha,
        "calibration_sha256": cal_sha,
        "source": row["opaque"],
        "input_sha256": row["sha256"],
        "smoke": smoke,
        "max_proposals": max_proposals,
    }


def _run_source_cmd(args: argparse.Namespace) -> None:
    manifest, manifest_sha, norms, cal_sha = _load_manifest_and_norms(args.g1_out, args.train_root)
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
        ident = _diag_identity(manifest_sha, cal_sha, row, args.smoke, args.max_proposals)
        if dst.exists():
            _load_artifact(dst, ident)
            print(f"verified existing {row['opaque']}", flush=True)
            continue
        stage_targets = None
        if not args.smoke:
            g1_src_file = args.g1_out / "sources" / f"{row['opaque']}.json.gz"
            g1_data = _load_artifact(g1_src_file)
            stage_targets = [
                (int(s["stage"]), int(s["draw"]), str(s["live_block_sha256"]))
                for s in g1_data["stages"]
            ]
        src = Source(row["opaque"], row["jobs"], row["family"], row["fold"], row["arm"])
        problem = _problem(args.train_root, row)
        result = run_diag_source(
            problem,
            src,
            norms["norms"][str(src.jobs)],
            stage_targets=stage_targets,
            limits=limits,
        )
        _save_artifact(dst, ident, result)
        print(
            f"completed {src.opaque} [{src.jobs}/{src.arm}]: "
            f"{result['wall_seconds']:.1f}s ({result['rss_peak_gib']:.3f} GiB)",
            flush=True,
        )


def _analyze_cmd(args: argparse.Namespace) -> None:
    manifest, manifest_sha, norms, cal_sha = _load_manifest_and_norms(args.g1_out, args.train_root)
    rows = _cohort(manifest, args.smoke)
    results = []
    for row in rows:
        dst = args.out / "sources" / f"{row['opaque']}.json.gz"
        ident = _diag_identity(manifest_sha, cal_sha, row, args.smoke, args.max_proposals)
        results.append(_load_artifact(dst, ident))
    _ = norms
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
