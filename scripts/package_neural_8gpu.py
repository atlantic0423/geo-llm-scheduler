"""Assemble and reread the offline dual-track payload without development data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from collections.abc import Iterator
from importlib.metadata import distribution
from pathlib import Path
from typing import BinaryIO, cast

import pybind11

BRANCH = "research/neural-timing-amortizer"


def digest(path: Path) -> str:
    """Stream a SHA256 without retaining an entire package in memory."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(data: Path) -> Iterator[tuple[str, Path, str]]:
    """Enumerate solely the frozen train and validation configurations and data."""
    index = data / "train_index.json"
    metadata = json.loads(index.read_bytes())
    yield "data/train_index.json", index, digest(index)
    for split, count in (("train", 3000), ("validation", 300)):
        rows = metadata["splits"][split]
        if len(rows) != count:
            raise ValueError("Frozen training/validation cardinality changed")
        for row in rows:
            for field, folder, hash_name in (
                ("input", "inputs", "sha256"),
                ("skeletons", "skeletons", "skeleton_sha256"),
            ):
                path = (data / row[field]).resolve()
                relative = path.relative_to(data.resolve())
                if relative.parts[:2] != (folder, split) or path.suffix != ".json":
                    raise ValueError("Package item escaped the authorized frozen split")
                yield f"data/{relative.as_posix()}", path, row[hash_name]


def sha_bytes(data: bytes) -> str:
    """Hash small generated metadata."""
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    """Freeze one verified Git bundle, training-only archive and launch bootstrap."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "data", "weights", "run2-calibration", "work-calibration"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(repo)]
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise ValueError("Only committed sources can be packaged")
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "branch", "--show-current"], text=True).strip() != BRANCH:
        raise ValueError("Freeze the named research branch")
    with subprocess.Popen([*git, "rev-list", "--objects", commit], stdout=subprocess.PIPE) as scan:
        assert scan.stdout is not None
        for row in scan.stdout:
            _, _, object_path = row.rstrip(b"\r\n").partition(b" ")
            if b"blind_90" in object_path.replace(b"\\", b"/").split(b"/"):
                raise ValueError("Git history contains an excluded data path")
        if scan.wait():
            raise RuntimeError("Cannot inspect Git bundle provenance")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / "code.bundle"
    subprocess.run([*git, "bundle", "create", str(bundle), BRANCH], check=True)
    subprocess.run([*git, "bundle", "verify", str(bundle)], check=True)
    index_hash = digest(args.data / "train_index.json")
    pinned = {
        "code.bundle": bundle,
        "config/work_calibration.json": args.work_calibration,
        "config/run2_calibration.json": args.run2_calibration,
    }
    for name in ("work", "run2"):
        if (
            json.loads(pinned[f"config/{name}_calibration.json"].read_bytes()).get(
                "index_sha256" if name == "work" else "train_index_sha256"
            )
            != index_hash
        ):
            raise ValueError("Calibration and frozen data index disagree")
    for jobs in (50, 100, 200):
        pinned[f"weights/best_{jobs}.pt"] = args.weights / f"best_{jobs}.pt"
    pybind = Path(pybind11.__file__).resolve().parent
    vendored = {
        f"vendor/pybind11/{p.relative_to(pybind).as_posix()}": p
        for p in pybind.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if "vendor/pybind11/include/pybind11/pybind11.h" not in vendored:
        raise ValueError("Missing offline pybind11 headers")
    binding = distribution("pybind11")
    license_entry = next(
        file for file in binding.files or () if file.as_posix().endswith("/licenses/LICENSE")
    )
    vendored["vendor/pybind11/LICENSE"] = Path(str(binding.locate_file(license_entry)))
    archive = out / "neural_8gpu_offline.tar.gz"
    tmp = archive.with_suffix(".tmp")
    expected: dict[str, str] = {}
    with (
        tmp.open("wb") as stream,
        gzip.GzipFile(mode="wb", fileobj=stream, mtime=0, filename="", compresslevel=4) as zipped,
        tarfile.open(None, mode="w|", fileobj=cast(BinaryIO, zipped)) as tar,
    ):

        def add(name: str, body: bytes) -> None:
            if name in expected:
                raise ValueError("Duplicate tar member")
            file = tarfile.TarInfo(name)
            file.size = len(body)
            file.mode = 0o644
            tar.addfile(file, io.BytesIO(body))
            expected[name] = sha_bytes(body)

        for name, path, h in inputs(args.data):
            data = path.read_bytes()
            if sha_bytes(data) != h:
                raise ValueError(f"Frozen SHA mismatch: {name}")
            add(name, data)
        for name, path in sorted({**pinned, **vendored}.items()):
            add(name, path.read_bytes())
        manifest = dict(
            source_commit=commit,
            branch=BRANCH,
            training_instances=3000,
            validation_instances=300,
            index_sha256=index_hash,
            isolated_splits=["train", "validation"],
            pybind11=pybind11.__version__,
            calibration={key: expected[key] for key in pinned if key.startswith("config/")},
            weights={key: expected[key] for key in pinned if key.startswith("weights/")},
            bundle_sha256=expected["code.bundle"],
        )
        add("PAYLOAD_MANIFEST.json", (json.dumps(manifest, indent=2) + "\n").encode())
        sums = "".join(f"{h}  {name}\n" for name, h in sorted(expected.items())).encode()
        add("SHA256SUMS", sums)
    actual = {}
    with tarfile.open(tmp, mode="r|gz") as tar:
        for member in tar:
            entry_stream = tar.extractfile(member)
            if entry_stream is None or not member.isfile() or member.name in actual:
                raise ValueError("Invalid or duplicate payload entry")
            sha = hashlib.sha256()
            for block in iter(lambda: entry_stream.read(1024**2), b""):
                sha.update(block)
            actual[member.name] = sha.hexdigest()
    if actual != expected:
        raise ValueError("Final archive does not match generated hashes")
    tmp.replace(archive)
    bootstrap = out / "deploy_neural_8gpu.sh"
    bootstrap.write_bytes(
        (repo / "scripts/deploy_neural_8gpu.sh").read_bytes().replace(b"\r\n", b"\n")
    )
    value = digest(archive)
    (out / f"{archive.name}.sha256").write_bytes(f"{value}  {archive.name}\n".encode())
    (out / "PACKAGE_RECEIPT.json").write_bytes(
        (
            json.dumps(
                {
                    **manifest,
                    "archive_sha256": value,
                    "archive_bytes": archive.stat().st_size,
                    "verified_members": len(actual),
                    "bootstrap_sha256": digest(bootstrap),
                },
                indent=2,
            )
            + "\n"
        ).encode()
    )
    print(commit, value, len(actual), flush=True)


if __name__ == "__main__":
    main()
