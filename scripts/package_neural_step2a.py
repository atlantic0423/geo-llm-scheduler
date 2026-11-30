"""Package the frozen local source, audited data and public Dev evaluation inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

from geo_llm_scheduler.experiments.stress_v2.ledger import dump


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file(bundle: tarfile.TarFile, key: str, data: bytes) -> None:
    item = tarfile.TarInfo(key)
    item.size = len(data)
    item.mode = 0o755 if key.endswith(".sh") else 0o644
    bundle.addfile(item, io.BytesIO(data))


def main() -> None:
    """Build and re-read every deployment payload hash without accessing sealed inputs."""
    parser = argparse.ArgumentParser()
    for key in ("data", "dev", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()
    if status:
        raise ValueError("Commit all research sources before packaging")
    idx = json.loads((args.data / "train_index.json").read_bytes())
    assert {s: len(rs) for s, rs in idx["splits"].items()} == {"train": 3000, "validation": 300}
    leakage = json.loads((args.out / "leakage_audit.json").read_bytes())
    smoke = json.loads((args.out / "smoke_step2a.json").read_bytes())
    assert not leakage["blind_file_reads"] and smoke["status"] == "PASS"
    names = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", commit, "src"], encoding="utf-8"
    ).splitlines()
    static = {
        "scripts/build_neural_timing.py",
        "scripts/build_neural_timing.sh",
        "scripts/prepare_neural_linux.sh",
        "scripts/train_neural_timing.py",
        "scripts/eval_neural_timing_mvp.py",
        "scripts/smoke_neural_timing.py",
        "docs/research/neural_timing_step2a_linux.md",
        "pyproject.toml",
    }
    paths: dict[str, Path] = {name: repo / name for name in set(names) | static}
    paths["data/train_index.json"] = args.data / "train_index.json"
    for split in idx["splits"].values():
        for row in split:
            for key, digest_key in (("input", "sha256"), ("skeletons", "skeleton_sha256")):
                rel = row[key]
                f = args.data / rel
                if _sha(f.read_bytes()) != row[digest_key]:
                    raise ValueError(f"Prepared input changed: {row['opaque']}")
                paths[f"data/{rel}"] = f
    dev_rows = json.loads((args.out / "dev30_eval_skeletons.json").read_bytes())
    assert len(dev_rows) == 30 and sum(len(x["skeletons"]) for x in dev_rows) == 960
    for row in dev_rows:
        name = f"{row['case']}.json"
        f = args.dev / "dev_30" / name
        if _sha(f.read_bytes()) != row["input_sha256"]:
            raise ValueError(f"Public input changed: {name}")
        paths[f"public/dev_30/{name}"] = f
    for name in ("dev30_eval_skeletons.json", "dev30_rule_k_baseline.csv", "leakage_audit.json"):
        paths[f"public/{name}"] = args.out / name
    tar = args.out / "neural_timing_step2a_linux.tar.gz"
    manifest: dict[str, Any] = {
        "source_commit": commit,
        "payload_entries": len(paths),
        "train": 3000,
        "validation": 300,
        "skeleton_count": 19800,
        "dev_skeletons": 960,
        "contents": "source, 3300 public-independent training/validation inputs, six MS pools "
        "per instance, and Dev rule baseline",
        "training_performed": False,
    }
    expected = {}
    temporary = tar.with_suffix(".tmp")
    with (
        temporary.open("wb") as raw,
        gzip.GzipFile(mode="wb", fileobj=raw, mtime=0, filename="", compresslevel=4) as gz,
    ):
        with tarfile.open(mode="w|", fileobj=gz) as out:
            for k, f in sorted(paths.items()):
                data = f.read_bytes()
                expected[k] = _sha(data)
                _file(out, k, data)
            body = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
            expected["BUNDLE_MANIFEST.json"] = _sha(body)
            _file(out, "BUNDLE_MANIFEST.json", body)
            checks = "".join(f"{d}  {k}\n" for k, d in expected.items()).encode()
            _file(out, "SHA256SUMS", checks)
    checked = set()
    with tarfile.open(temporary, "r|gz") as f:
        for entry in f:
            stream = f.extractfile(entry)
            assert stream is not None
            payload = stream.read()
            if entry.name == "SHA256SUMS":
                assert payload == checks
                continue
            assert _sha(payload) == expected[entry.name]
            checked.add(entry.name)
    assert checked == set(expected)
    temporary.replace(tar)
    archive_sha = _sha(tar.read_bytes())
    (args.out / "neural_timing_step2a_linux.sha256").write_text(
        f"{archive_sha}  {tar.name}\n", encoding="ascii"
    )
    dump(
        args.out / "linux_bundle_receipt.json",
        {
            **manifest,
            "archive_sha256": archive_sha,
            "archive_bytes": tar.stat().st_size,
            "archive_verified_entries": len(checked),
            "sha256sums_verified": True,
        },
    )
    print("VERIFIED bundle", tar.stat().st_size, len(checked), archive_sha, flush=True)


if __name__ == "__main__":
    main()
