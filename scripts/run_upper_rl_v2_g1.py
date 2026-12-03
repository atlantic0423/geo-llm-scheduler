"""Prepare, calibrate, run one shard, or analyze the frozen public G1 experiment."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import geo_llm_scheduler
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.upper_v2_g1 import (
    BASE,
    Limits,
    Source,
    calibrate_one,
    calibration_medians,
    run_source,
)
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import (
    ARMS,
    SIZES,
    digest,
    encoded,
    input_path,
    prepare_manifest,
    require_public_root,
)

WORKTREE = Path(__file__).resolve().parents[1]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")


def _publish(path: Path, payload: bytes) -> None:
    """Publish a complete file once, rejecting a conflicting existing artifact."""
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
            raise ValueError(f"Refusing to overwrite conflicting frozen artifact: {path}") from None
    finally:
        temp.unlink()


def _body(path: Path, identity: dict[str, Any]) -> dict[str, Any]:
    raw = path.read_bytes()
    envelope = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    if envelope["identity"] != identity or envelope["data_sha256"] != digest(
        encoded(envelope["data"])
    ):
        raise ValueError(f"Artifact provenance or content digest mismatch: {path}")
    return dict(envelope["data"])


def _artifact(path: Path, identity: dict[str, Any], data: dict[str, Any]) -> None:
    raw = encoded(dict(identity=identity, data_sha256=digest(encoded(data)), data=data))
    _publish(path, gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def _plan(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    blob = (args.out / "g1_manifest.json").read_bytes()
    manifest = json.loads(blob)
    if (
        manifest["schema"] != 1
        or len(manifest["g1_60"]) != 60
        or len(manifest["calibration_30"]) != 30
    ):
        raise ValueError("Wrong frozen G1 manifest")
    if args.train_root is not None and (
        digest((args.train_root / "train_index.json").read_bytes())
        != manifest["train_index_sha256"]
    ):
        raise ValueError("Training index changed after the manifest was locked")
    return manifest, digest(blob)


def _limits(args: argparse.Namespace) -> Limits:
    scale = getattr(args, "budget_scale", 1.0)
    cap = getattr(args, "max_proposals", None)
    if not args.smoke and (scale != 1.0 or cap is not None):
        raise ValueError("Budget overrides require explicitly labeled --smoke")
    return Limits(scale, cap)


def _cohort(manifest: dict[str, Any], kind: str, smoke: bool) -> list[dict[str, Any]]:
    rows = manifest["calibration_30" if kind == "calibration" else "g1_60"]
    if not smoke:
        return list(rows)
    if kind == "calibration":
        return [next(row for row in rows if row["jobs"] == n) for n in SIZES]
    # Cheapest real fixtures, one per frozen fold, with all three source arms.
    groups = [[row for row in rows if row["jobs"] == 50 and row["fold"] == i] for i in range(5)]
    return list(
        next(
            combo
            for combo in itertools.product(*groups)
            if {row["arm"] for row in combo} == set(ARMS)
        )
    )


def _shard(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not 0 <= args.shard_index < args.shards <= len(rows):
        raise ValueError("Shard index/count is outside the frozen cohort")
    return rows[args.shard_index :: args.shards]


def _identity(manifest: str, args: argparse.Namespace, kind: str, **extra: Any) -> dict[str, Any]:
    return dict(schema=1, code_base=BASE, manifest=manifest, smoke=args.smoke, kind=kind, **extra)


def _problem(args: argparse.Namespace, row: dict[str, Any]) -> Any:
    if args.train_root is None or row["split"] != "train":
        raise ValueError("Solver inputs must come from the verified public train split")
    path = input_path(args.train_root, row["input"], "inputs/train")
    if digest(path.read_bytes()) != row["sha256"]:
        raise ValueError(f"Frozen input bytes changed: {path}")
    return load_instance(path)


def _prepare(args: argparse.Namespace) -> None:
    if args.train_root is None:
        raise ValueError("prepare requires --train-root")
    manifest = prepare_manifest(args.train_root, args.dev_root)
    target = args.out / "g1_manifest.json"
    _publish(target, encoded(manifest))
    print(f"{target} {digest(target.read_bytes())} {manifest['verification']}", flush=True)


def _calibrate(args: argparse.Namespace) -> None:
    manifest, sha = _plan(args)
    limits = _limits(args)
    rows = _cohort(manifest, "calibration", args.smoke)
    identities = [
        _identity(
            sha,
            args,
            "calibration",
            source=r["opaque"],
            input_sha256=r["sha256"],
            limits=asdict(limits),
        )
        for r in rows
    ]
    files = [args.out / "calibration" / f"{r['opaque']}.json" for r in rows]
    if not args.aggregate_only:
        for row in _shard(rows, args):
            i = rows.index(row)
            if not files[i].exists():
                result = calibrate_one(_problem(args, row), limits)
                _artifact(
                    files[i], identities[i], dict(result, jobs=row["jobs"], source=row["opaque"])
                )
            value = _body(files[i], identities[i])
            print(f"calibration {row['opaque']} [{row['jobs']}] {value['draws']} draws", flush=True)
    if args.aggregate_only or args.shards == 1:
        values = [_body(file, identity) for file, identity in zip(files, identities, strict=True)]
        if any(
            v["jobs"] != r["jobs"] or v["source"] != r["opaque"] or v["draws"] < 1
            for v, r in zip(values, rows, strict=True)
        ):
            raise ValueError("Calibration observations do not match the frozen cohort")
        output = args.out / "calibration_DE.json"
        payload = dict(norms=calibration_medians(values), rows=values, limits=asdict(limits))
        _artifact(output, _identity(sha, args, "norms"), payload)
        print(f"{output} {payload['norms']}", flush=True)


def _runs(args: argparse.Namespace) -> None:
    manifest, sha = _plan(args)
    limits = _limits(args)
    norm_path = args.out / "calibration_DE.json"
    norms = _body(norm_path, _identity(sha, args, "norms"))
    if norms["limits"] != asdict(limits) or norms["norms"] != calibration_medians(norms["rows"]):
        raise ValueError("Source and frozen calibration use incompatible limits or normalizers")
    rows = _cohort(manifest, "sources", args.smoke)
    if args.source_id is not None:
        if args.shards != 1 or args.shard_index != 0:
            raise ValueError("Choose a single source ID or a shard, not both")
        chosen = [r for r in rows if r["opaque"] == args.source_id]
        if len(chosen) != 1:
            raise ValueError("Source ID is outside this frozen cohort")
    else:
        chosen = _shard(rows, args)
    for row in chosen:
        destination = args.out / "sources" / f"{row['opaque']}.json.gz"
        identity = _identity(
            sha,
            args,
            "source",
            source=row["opaque"],
            input_sha256=row["sha256"],
            calibration_sha256=digest(norm_path.read_bytes()),
            limits=asdict(limits),
        )
        if destination.exists():
            _body(destination, identity)
            print(f"verified existing {row['opaque']}", flush=True)
            continue
        source = Source(row["opaque"], row["jobs"], row["family"], row["fold"], row["arm"])
        result = run_source(_problem(args, row), source, norms["norms"][str(source.jobs)], limits)
        _artifact(destination, identity, dict(result, source=asdict(source)))
        print(
            f"completed {source.opaque} {source.arm}: {result['wall_seconds']:.1f} s "
            f"({result['rss_peak_gib']:.3f} GiB)",
            flush=True,
        )


def _report_text(report: dict[str, Any], sha: str) -> str:
    summary = report["overall"]
    ci = report["bootstrap"]["oracle"]["ci95"]
    reason = {
        "pass": "Oracle 余量和 OOF 捕获率同时通过。",
        "oracle_insufficient": "Oracle 可复现余量不足，按协议先改候选池。",
        "ranker_insufficient": "Oracle 余量通过，OOF 捕获不足，按协议改条件特征或排序标签。",
    }[report["threshold_diagnostic"]]
    lines = [
        "# Upper RL v2 G1 同状态分叉",
        "",
        f"模式　{'本地冒烟，仅作工程验证' if report['smoke'] else '公开训练集正式 G1'}",
        f"源实例数　{report['sources']}　清单 SHA256　`{sha}`",
        f"门禁　`{report['gate']}`　{'下列阈值判断只描述冒烟样本。' if report['smoke'] else ''}{reason}",
        "",
        "| 分组 | Oracle 512 | OOF 512 | Oracle 128 | OOF 128 | Oracle 同 exact 512 | OOF 同 exact 512 | 单选率 | 阶段重复率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in [("全部", summary), *report["per_size"].items(), *report["per_arm"].items()]:
        lines.append(
            f"| {name} | {s['oracle']:+.6f} | {s['ranker']:+.6f} | {s['oracle_128']:+.6f} | "
            f"{s['ranker_128']:+.6f} | {s['oracle_common_exact']:+.6f} | "
            f"{s['ranker_common_exact']:+.6f} | {s['singleton_rate']:.1%} | {s['duplicate_stage_rate']:.1%} |"
        )
    ratio = report["capture_ratio"]
    oof_ci = report["bootstrap"]["ranker"]["ci95"]
    lines.extend(
        [
            "",
            f"按源实例、按规模分层的配对 bootstrap 共 10,000 次。Oracle 95% 区间为 "
            f"[{ci[0]:+.6f}, {ci[1]:+.6f}]，OOF 95% 区间为 [{oof_ci[0]:+.6f}, {oof_ci[1]:+.6f}]。",
            ("OOF 捕获率分母非正。" if ratio is None else f"OOF 捕获率为 {ratio:.2%}。"),
            "同 exact 列沿用对应提议视野的动作选择，在候选与参照共同 exact 前缀重算收益。",
        ]
    )
    return "\n".join(lines) + "\n"


def _analyze(args: argparse.Namespace) -> None:
    from geo_llm_scheduler.neural_timing.upper_v2_g1_stats import analyze_sources

    manifest, sha = _plan(args)
    norm_path = args.out / "calibration_DE.json"
    norms = _body(norm_path, _identity(sha, args, "norms"))
    rows = []
    for source in _cohort(manifest, "sources", args.smoke):
        result = _body(
            args.out / "sources" / f"{source['opaque']}.json.gz",
            _identity(
                sha,
                args,
                "source",
                source=source["opaque"],
                input_sha256=source["sha256"],
                calibration_sha256=digest(norm_path.read_bytes()),
                limits=norms["limits"],
            ),
        )
        if any(
            result["source"][key] != source[key]
            for key in ("opaque", "jobs", "arm", "family", "fold")
        ):
            raise ValueError("Source result does not belong to its frozen fold or trajectory arm")
        rows.append(result)
    report = analyze_sources(rows, smoke=args.smoke)
    report.update(manifest_sha256=sha, calibration_sha256=digest(norm_path.read_bytes()))
    _publish(args.out / "g1_report.json", encoded(report))
    _publish(args.out / "G1_REPORT.md", _report_text(report, sha).encode())
    print(f"{args.out / 'G1_REPORT.md'} {report['gate']}", flush=True)


def main() -> None:
    """Validate worktree and thread isolation, then execute one G1 stage."""
    if geo_llm_scheduler.__file__ is None or not Path(
        geo_llm_scheduler.__file__
    ).resolve().is_relative_to(WORKTREE / "src"):
        raise RuntimeError("geo_llm_scheduler did not import from this research worktree")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    commands = parser.add_subparsers(dest="stage", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--dev-root", type=Path, required=True)
    cal = commands.add_parser("calibrate")
    cal.add_argument("--aggregate-only", action="store_true")
    run = commands.add_parser("run-source")
    run.add_argument("--source-id")
    for sub in (cal, run):
        sub.add_argument("--shards", type=int, default=1)
        sub.add_argument("--shard-index", type=int, default=0)
        sub.add_argument("--budget-scale", type=float, default=1.0)
        sub.add_argument("--max-proposals", type=int)
    commands.add_parser("analyze")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(WORKTREE):
        parser.error("Output must be outside the research worktree")
    if args.train_root is not None:
        require_public_root(args.train_root)
    if args.stage != "prepare":
        if any(os.environ.get(key) != "1" for key in THREADS):
            parser.error(f"Set single-thread environment variables: {', '.join(THREADS)}")
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    {"prepare": _prepare, "calibrate": _calibrate, "run-source": _runs, "analyze": _analyze}[
        args.stage
    ](args)


if __name__ == "__main__":
    main()
