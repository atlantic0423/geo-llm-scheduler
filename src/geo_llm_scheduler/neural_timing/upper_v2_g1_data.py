"""Fail-closed audit and outcome-independent G1 source allocation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from typing import Any, Literal

from geo_llm_scheduler.neural_timing.data import MASTER, derive, physical_fingerprint

SEED = 31002
SIZES = (50, 100, 200)
FAMILIES = tuple(range(1, 11))
ARMS = ("a", "zero", "v2fast")
RECIPE = "ntv1-phase-bill4x4-est-anchored-rule-2-5"
Split = Literal["train", "validation", "dev_30"]


def digest(data: bytes) -> str:
    """Return the SHA256 of the supplied immutable bytes."""
    return hashlib.sha256(data).hexdigest()


def encoded(value: object) -> bytes:
    """Encode portable manifest and artifact bytes without non-finite floats."""
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def require_public_root(root: Path) -> None:
    """Reject protected panel roots before opening any index or inputs."""
    for path in (root.absolute(), root.resolve()):
        if any(
            name.lower().startswith("stress_bench_v2_frozen_")
            or name.lower()
            in (
                "blind_90",
                "blind_90_sealed",
                "trace_12",
            )
            for name in path.parts
        ):
            raise ValueError("G1 accepts public training and Dev audit inputs only")


def input_path(root: Path, relative: str, directory: str) -> Path:
    """Resolve only paths contained in the one explicitly permitted input directory."""
    candidate = Path(relative)
    if candidate.parts[:-1] != Path(directory).parts or candidate.suffix != ".json":
        raise ValueError(f"Source path escaped {directory}: {relative}")
    path = root / candidate
    if path.resolve().parent != root.resolve() / directory:
        raise ValueError(f"Source path is redirected outside {directory}: {relative}")
    return path


@dataclass(frozen=True)
class Identity:
    """Public source identity with an independently verified generator ancestor."""

    opaque: str
    split: Split
    jobs: int
    family: int
    input: str
    sha256: str
    physical_sha256: str
    ancestor: str
    task_ancestor: str
    provenance_sha256: str
    fold: int | None = None
    arm: str | None = None


def require_disjoint(rows: Sequence[Identity]) -> None:
    """Reject duplicate bytes, canonical physics or generator lineage in the full inventory."""
    for field in ("sha256", "physical_sha256", "ancestor", "task_ancestor"):
        prior: dict[str, Identity] = {}
        for row in rows:
            key = getattr(row, field)
            if key in prior:
                other = prior[key]
                raise ValueError(
                    f"{field} collision: {other.split}/{other.opaque} and {row.split}/{row.opaque}"
                )
            prior[key] = row


def _input_hashes(path: Path, expected: str, jobs: int) -> tuple[str, str]:
    blob = path.read_bytes()
    actual = digest(blob)
    if actual != expected:
        raise ValueError(f"Input SHA256 mismatch: {path}")
    raw = json.loads(blob)
    if len(raw["jobs"]) != jobs:
        raise ValueError(f"Job count mismatch: {path}")
    return actual, physical_fingerprint(raw)


def _train_row(
    root: Path, split: Literal["train", "validation"], row: Mapping[str, Any]
) -> Identity:
    opaque = row["opaque"]
    if (
        not isinstance(opaque, str)
        or len(opaque) != 32
        or any(c not in "0123456789abcdef" for c in opaque)
    ):
        raise ValueError("Invalid indexed source identity")
    relative = f"inputs/{split}/{opaque}.json"
    if row["input"] != relative:
        raise ValueError(f"Unexpected input path for {opaque}")
    proof_path = input_path(root, f"provenance/{split}/{opaque}.json", f"provenance/{split}")
    if not proof_path.is_file():
        raise ValueError(f"Missing provenance for {split}/{opaque}")
    proof_bytes = proof_path.read_bytes()
    proof = json.loads(proof_bytes)
    for key, value in {
        "recipe": RECIPE,
        "split": split,
        "opaque": opaque,
        "input": relative,
        "jobs": row["jobs"],
        "sha256": row["sha256"],
    }.items():
        if proof.get(key) != value:
            raise ValueError(f"Provenance {key} mismatch for {opaque}")
    family, jobs, ordinal = proof["family"], proof["jobs"], proof["index"]
    limit = 100 if split == "train" else 10
    if (
        family not in FAMILIES
        or jobs not in SIZES
        or type(ordinal) is not int
        or not 0 <= ordinal < limit
    ):
        raise ValueError(f"Invalid generator coordinates for {opaque}")
    namespace = MASTER[split]
    if opaque != f"{derive(namespace, family, jobs, ordinal, 'opaque'):032x}":
        raise ValueError(f"Invalid frozen opaque identifier for {opaque}")
    rejected = proof["rejected"]
    if len(rejected) >= 5 or [item["attempt"] for item in rejected] != list(range(len(rejected))):
        raise ValueError(f"Incomplete generator attempt history for {opaque}")
    base = derive(namespace, family, jobs, ordinal, len(rejected))
    seeds = {label: derive(base, label) for label in ("task", "arrival", "physics", "skeletons")}
    if proof.get("seeds") != seeds:
        raise ValueError(f"Independent generator seed provenance mismatch for {opaque}")
    hashed, physical = _input_hashes(
        input_path(root, relative, f"inputs/{split}"), row["sha256"], jobs
    )
    if physical != proof.get("physical_sha256"):
        raise ValueError(f"Physical fingerprint mismatch for {opaque}")
    # Include the physical generator seeds rather than only using split-local indices.
    task_ancestor = digest(encoded([family, jobs, seeds["task"]]))
    return Identity(
        opaque,
        split,
        jobs,
        family,
        relative,
        hashed,
        physical,
        digest(encoded([RECIPE, namespace, family, jobs, ordinal, seeds])),
        task_ancestor,
        digest(proof_bytes),
    )


def _dev_rows(root: Path, manifest: Mapping[str, Any]) -> list[Identity]:
    rows = []
    for entry in manifest["dev"]:
        # Only identity provenance and input bytes enter this audit.
        params = entry["params"]
        family, jobs, seed = params["family"], params["jobs"], params["seed"]
        if family not in FAMILIES or jobs not in SIZES or seed != 2026112900 + jobs * 100 + family:
            raise ValueError("Unexpected public Dev generator coordinates")
        opaque = f"F{family:02d}_{jobs}"
        relative = f"dev_30/{opaque}.json"
        if (
            entry["key"] != opaque
            or entry["path"] != relative
            or manifest["inputs"][relative] != entry["sha256"]
        ):
            raise ValueError(f"Public Dev manifest identity disagreement for {opaque}")
        hashed, physical = _input_hashes(
            input_path(root, relative, "dev_30"), entry["sha256"], jobs
        )
        ancestor = digest(encoded([family, jobs, seed]))
        rows.append(
            Identity(
                opaque,
                "dev_30",
                jobs,
                family,
                relative,
                hashed,
                physical,
                digest(encoded(["stress-bench-v2/stage12", ancestor])),
                ancestor,
                digest(encoded([opaque, relative, hashed, family, jobs, seed])),
            )
        )
    if {p.name for p in (root / "dev_30").glob("*.json")} != {Path(r.input).name for r in rows}:
        raise ValueError("Public Dev input directory disagrees with the manifest")
    if Counter((r.jobs, r.family) for r in rows) != {(n, f): 1 for n in SIZES for f in FAMILIES}:
        raise ValueError("Public Dev is not the complete 30-case grid")
    return rows


def _assign(train: Sequence[Identity]) -> tuple[list[Identity], list[Identity], list[Identity]]:
    groups: dict[tuple[int, int], list[Identity]] = defaultdict(list)
    for row in train:
        groups[row.jobs, row.family].append(row)
    families = list(FAMILIES)
    Random(derive(SEED, "g1-families")).shuffle(families)
    calibration, sources, remaining = [], [], []
    for size_index, size in enumerate(SIZES):
        for j, family in enumerate(families):
            cell = sorted(groups[size, family], key=lambda r: r.opaque)
            rng = Random(derive(SEED, "g1-cell", size, family))
            rng.shuffle(cell)
            calibration.append(cell[0])
            skip = (j + 2 - size_index) % len(ARMS)
            choices = [arm for i, arm in enumerate(ARMS) if i != skip]
            rng.shuffle(choices)
            for offset, arm in enumerate(choices):
                sources.append(replace(cell[offset + 1], fold=(j + offset) % 5, arm=arm))
            remaining.extend(cell[3:])
    return calibration, sources, remaining


def prepare_manifest(train_root: Path, dev_root: Path) -> dict[str, Any]:
    """Audit exactly 3,330 approved public files and freeze the deterministic trial manifest."""
    require_public_root(train_root)
    require_public_root(dev_root)
    index_bytes = (train_root / "train_index.json").read_bytes()
    dev_bytes = (dev_root / "manifest.json").read_bytes()
    index = json.loads(index_bytes)
    if (
        index["recipe"] != RECIPE
        or index["master_namespaces"] != MASTER
        or set(index["splits"]) != set(MASTER)
    ):
        raise ValueError("Wrong public training generator namespace or recipe")
    audit = {}
    for split in ("train", "validation"):
        records = [_train_row(train_root, split, row) for row in index["splits"][split]]
        grid = Counter((r.jobs, r.family) for r in records)
        if grid != {(n, f): (100 if split == "train" else 10) for n in SIZES for f in FAMILIES}:
            raise ValueError(f"Unexpected frozen {split} grid")
        for directory in ("inputs", "provenance"):
            files = {p.name for p in (train_root / directory / split).glob("*.json")}
            if files != {r.opaque + ".json" for r in records}:
                raise ValueError(f"Index disagrees with {directory}/{split} inventory")
        audit[split] = records
    dev = _dev_rows(dev_root, json.loads(dev_bytes))
    require_disjoint([*audit["train"], *audit["validation"], *dev])
    calibration, sources, remaining = _assign(audit["train"])
    collections = dict(
        calibration_30=calibration,
        g1_60=sources,
        remaining_train=remaining,
        validation=audit["validation"],
        dev_30=dev,
    )
    return dict(
        schema=1,
        seed=SEED,
        recipe=RECIPE,
        train_index_sha256=digest(index_bytes),
        dev_manifest_sha256=digest(dev_bytes),
        master_namespaces=MASTER,
        verification=dict(
            counts=dict(train=3000, validation=300, dev_30=30),
            byte_collisions=0,
            physical_collisions=0,
            ancestor_collisions=0,
        ),
        **{key: [asdict(r) for r in rows] for key, rows in collections.items()},
    )
