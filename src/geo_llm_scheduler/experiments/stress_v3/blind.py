"""Prepare one independently seeded grid, with no per-case data on stdout."""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import subprocess
import traceback
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from geo_llm_scheduler.io.loaders import load_instance, save_instance

from ..stress_v2.anti_toy import check_grid, inspect_input
from ..stress_v2.audit import mechanism
from ..stress_v2.dev import build
from ..stress_v2.ledger import digest, dump, witness

SIZES = (50, 100, 200)
STREAMS = ("tasks", "arrivals", "labels", "tariffs")
DOMAIN = "v8/stage3/blind/v1"
SIGNED = "55a20ec416a6ef2587ccb9da607aff2517ff538d"


def derive(seed: bytes, *labels: object) -> int:
    """Derive a stable independent 128-bit random stream."""
    name = json.dumps([DOMAIN, *labels], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(seed + name).digest()[:16], "big")


def commit_seed(root: Path, source: str) -> dict:
    """Publish an exclusive pre-generation commitment and escrow its secret via DPAPI."""
    seal = root / "blind_90_sealed"
    seal.mkdir(parents=True, exist_ok=True)
    with (root / "blind_commitment.json").open("x", encoding="utf8") as fh:
        seed = secrets.token_bytes(32)
        commit = dict(
            source=source,
            signed_stage2=SIGNED,
            domain=DOMAIN,
            seed_sha256=hashlib.sha256(seed).hexdigest(),
            enumeration="families 1..10, sizes 50/100/200, replicates 1..3",
            streams=STREAMS,
            count=90,
            labels="opaque job, machine and region identifiers, semantic topology fixed",
            releases="independent jitter in F02 and wave coordinates F09/F10; other families retain fixed release geometry",
            tariffs="common positive multiplier applied to TOU and demand, preserving lambda ratios",
        )
        (seal / "seed.dpapi").write_bytes(_protect(seed))
        json.dump(commit, fh, indent=2)
    return commit


def _protect(payload: bytes, *, decrypt: bool = False) -> bytes:
    # DPAPI CurrentUser. Bytes travel over redirected streams, never in process args or output.
    verb = "Unprotect" if decrypt else "Protect"
    script = (
        "$inputStream=[Console]::OpenStandardInput();"
        "$buffer=[IO.MemoryStream]::new();$inputStream.CopyTo($buffer);"
        "$value=[Security.Cryptography.ProtectedData]::"
        + verb
        + "($buffer.ToArray(),$null,[Security.Cryptography.DataProtectionScope]::CurrentUser);"
        "[Console]::OpenStandardOutput().Write($value,0,$value.Length)"
    )
    result = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
        input=payload,
        capture_output=True,
        check=True,
    )
    if not result.stdout:
        raise RuntimeError("DPAPI produced no protected bytes")
    return result.stdout


def _archive(payloads: dict[str, dict]) -> bytes:
    result = io.BytesIO()
    with ZipFile(result, "w") as archive:
        for key, value in sorted(payloads.items()):
            info = ZipInfo(key + ".json")
            data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return result.getvalue()


def _grid(
    seed: bytes, root: Path, payloads: dict[str, dict], count: dict[str, int]
) -> dict[str, str]:
    root.mkdir()
    groups: dict[int, list[dict]] = {r: [] for r in (1, 2, 3)}
    files = {}
    for f in range(1, 11):
        for n in SIZES:
            for rep in (1, 2, 3):
                sub = {k: derive(seed, f, n, rep, k) for k in STREAMS}
                code = f"B{derive(seed, f, n, rep, 'id'):032x}"
                identity: dict = dict(family=f, size=n, replicate=rep, streams=sub)
                payloads[code] = identity
                p, plans, params = build(f, n, task_seed=sub["tasks"], arrival_seed=sub["arrivals"])
                labels = Random(sub["labels"])
                multiplier = Random(sub["tariffs"]).choice((0.88, 0.94, 1.0, 1.06, 1.12))
                p = replace(
                    p,
                    jobs=tuple(replace(j, name=f"j{labels.getrandbits(64):016x}") for j in p.jobs),
                    instances=tuple(
                        replace(m, name=f"m{labels.getrandbits(64):016x}") for m in p.instances
                    ),
                    regions=tuple(
                        replace(
                            r,
                            name=f"r{labels.getrandbits(64):016x}",
                            demand_rate=r.demand_rate * multiplier,
                            tariffs=tuple(
                                replace(t, price=t.price * multiplier) for t in r.tariffs
                            ),
                        )
                        for r in p.regions
                    ),
                )
                path = root / f"{code}.json"
                save_instance(p, path)
                count["generated"] += 1
                p = load_instance(path)
                count["validated"] += 1
                params["tariff_multiplier"] = multiplier
                books = {key: witness(p, *plan) for key, plan in plans.items()}
                count["accounted"] += 1
                proof = mechanism(f, p, books)
                if f in (9, 10):
                    count[f"F{f:02d}"] += 1
                row = inspect_input(p, params, next(iter(books.values())), proof)
                identity.update(params=params, certificates=books, mechanism=proof, G4=row)
                assert row["status"] == "PASS"
                groups[rep].append(row)
                count["G4"] += 1
                files[path.name] = digest(path)
    for rows in groups.values():
        assert check_grid(rows)["status"] == "PASS"
    assert len(files) == len(set(files.values())) == 90
    return files


def generate(root: Path, dev_hashes: set[str]) -> dict:
    """Freeze once, escrow diagnostics, and return only public counts and hashes."""
    commitment = json.loads((root / "blind_commitment.json").read_bytes())
    status = root / "blind_status.json"
    # An attempt marker is permanent, including a crash or a failed audit.
    with status.open("x", encoding="utf8") as fh:
        json.dump({"status": "IN_PROGRESS"}, fh)
    seal = root / "blind_90_sealed"
    counts = dict(generated=0, validated=0, accounted=0, G4=0, F09=0, F10=0)
    evidence: dict[str, dict] = {}
    files = {}
    result = "FAIL"
    replay_ok = False
    try:
        seed = _protect((seal / "seed.dpapi").read_bytes(), decrypt=True)
        assert hashlib.sha256(seed).hexdigest() == commitment["seed_sha256"]
        files = _grid(seed, root / "blind_90", evidence, counts)
        assert not set(files.values()) & dev_hashes
        with TemporaryDirectory(prefix="stage3-blind-replay-") as tmp:
            replay_counts = dict.fromkeys(counts, 0)
            replay: dict[str, dict] = {}
            assert _grid(seed, Path(tmp) / "blind_90", replay, replay_counts) == files
            assert replay_counts == counts and _archive(replay) == _archive(evidence)
        replay_ok = True
        result = "PASS"
    except Exception:
        evidence["failure"] = dict(traceback=traceback.format_exc())
    (seal / "proofs.zip.dpapi").write_bytes(_protect(_archive(evidence)))
    public = dict(
        status=result,
        error_count=int(result != "PASS"),
        counts=counts,
        byte_identical_inputs_and_plaintext_evidence=replay_ok,
        files=files if result == "PASS" else {},
    )
    dump(status, public)
    return public
