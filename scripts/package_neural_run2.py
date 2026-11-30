"""Build a byte-verified, offline Run 2 package atop the frozen input archive."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

from package_neural_step2a import _file, _sha

from geo_llm_scheduler.experiments.stress_v2.ledger import dump

BASE = "be57b7628dea88b1e1cfa9f5e353ac220bd78916"


def main() -> None:
    """Verify prior frozen input digests and replace only tracked Run 2 implementation files."""
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    dest = args.out
    repo = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(repo)]
    clean = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    if clean:
        raise ValueError("Only a committed worktree can be deployed")
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    replaced = set(
        subprocess.check_output(
            [*git, "diff", "--name-only", BASE, commit, "--", "src", "scripts"], text=True
        ).splitlines()
    )
    existing = json.loads((args.base.parent / "linux_bundle_receipt.json").read_bytes())
    if (
        existing["source_commit"] != BASE
        or hashlib.sha256(args.base.read_bytes()).hexdigest() != existing["archive_sha256"]
    ):
        raise ValueError("Frozen archive identity changed")
    teacher = json.loads((dest / "run2_teacher.json").read_bytes())
    frozen = json.loads((dest / "run2_calibration.json").read_bytes())
    if teacher["train_index_sha256"] != frozen["train_index_sha256"]:
        raise ValueError("Teacher and calibration index disagree")
    supplement = {
        f"run2_config/{name}": dest / name
        for name in (
            "run2_calibration.json",
            "run2_teacher.json",
            "teacher_50.npz",
            "teacher_100.npz",
            "teacher_200.npz",
        )
    }
    for size, row in teacher["sizes"].items():
        assert row["sha256"] == _sha(supplement[f"run2_config/teacher_{size}.npz"].read_bytes())
    tar = dest / "neural_timing_run2_linux.tar.gz"
    tmp = tar.with_suffix(".tmp")
    found: dict[str, str] = {}
    with (
        tarfile.open(args.base) as previous,
        tmp.open("wb") as raw,
        gzip.GzipFile(mode="wb", fileobj=raw, mtime=0, filename="", compresslevel=4) as gz,
        tarfile.open(mode="w|", fileobj=gz) as out,
    ):
        manifests = previous.extractfile("SHA256SUMS")
        assert manifests is not None
        expected = dict(line.split()[::-1] for line in manifests.read().decode().splitlines())
        assert expected["data/train_index.json"] == teacher["train_index_sha256"]
        remaining = set(replaced)
        for entry in previous.getmembers():
            name = entry.name
            if name in ("SHA256SUMS", "BUNDLE_MANIFEST.json"):
                continue
            assert entry.isfile() and name in expected
            file = previous.extractfile(entry)
            assert file is not None
            body = file.read()
            assert _sha(body) == expected[name]
            if name in remaining:
                body = (repo / name).read_bytes()
                remaining.remove(name)
            if name.endswith(".sh"):
                body = body.replace(b"\r\n", b"\n")
            _file(out, name, body)
            found[name] = _sha(body)
        for name, path in sorted({**{k: repo / k for k in remaining}, **supplement}.items()):
            body = path.read_bytes()
            if name.endswith(".sh"):
                body = body.replace(b"\r\n", b"\n")
            _file(out, name, body)
            found[name] = _sha(body)
        manifest = {
            "source_commit": commit,
            "base_commit": BASE,
            "archive_verified_entries": len(found) + 1,
            "train_index_sha256": teacher["train_index_sha256"],
            "train": 3000,
            "validation": 300,
            "training_skeletons": 18000,
            "all_skeletons": 19800,
            "dev_skeletons": 960,
        }
        body = (json.dumps(manifest, indent=2) + "\n").encode()
        _file(out, "BUNDLE_MANIFEST.json", body)
        found["BUNDLE_MANIFEST.json"] = _sha(body)
        text = "".join(f"{v}  {k}\n" for k, v in sorted(found.items())).encode()
        _file(out, "SHA256SUMS", text)
    with tarfile.open(tmp) as streamed:
        seen = set()
        for entry in streamed:
            payload = streamed.extractfile(entry)
            assert payload is not None and entry.name not in seen
            raw_bytes = payload.read()
            assert (
                raw_bytes == text
                if entry.name == "SHA256SUMS"
                else _sha(raw_bytes) == found[entry.name]
            )
            seen.add(entry.name)
    assert seen == set(found) | {"SHA256SUMS"}
    tmp.replace(tar)
    value = _sha(tar.read_bytes())
    (dest / "neural_timing_run2_linux.sha256").write_bytes(f"{value}  {tar.name}\n".encode())
    dump(
        dest / "run2_bundle.json",
        {
            **manifest,
            "archive_bytes": tar.stat().st_size,
            "archive_sha256": value,
            "offline_pybind11": True,
        },
    )
    print("Run 2 deployment", commit, value, len(found), flush=True)


if __name__ == "__main__":
    main()
