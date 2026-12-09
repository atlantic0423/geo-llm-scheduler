"""Verify and merge two completed public Stage 1 shards without re-running them."""

from __future__ import annotations

import argparse
from pathlib import Path

from geo_llm_scheduler.experiments.trans_runner import digest, write_json
from research.i05.stage1 import _read, _sha_json, _summary


def _verify(shard: Path) -> tuple[dict, list[dict]]:
    ledger = shard / "SHA256SUMS"
    for line in ledger.read_text(encoding="utf-8").splitlines():
        sha, relative = line.split("  ", 1)
        item = (shard / relative).resolve()
        if shard.resolve() not in item.parents or digest(item) != sha:
            raise ValueError(f"Invalid shard file: {relative}")
    manifest = _read(shard / "manifest.json")
    expected = manifest.pop("config_sha256")
    if _sha_json(manifest) != expected or manifest["mode"] != "full21":
        raise ValueError("Not a signed full21 manifest")
    results = []
    for case, seed, _roles, wall in manifest["matrix"]:
        name = f"{case}-{seed}-{wall}.json"
        result = _read(shard / "units" / name)
        if result.pop("sha256") != _sha_json(result):
            raise ValueError(f"Invalid replay unit: {name}")
        results.append(result)
    timing = _read(shard / "timing.json")["raw"]
    cold = [x for x in timing if "root" not in x]
    results.append(
        dict(candidates=[], paired_results=[], prune_audit=[], certificates=[], timing=cold)
    )
    return manifest, results


def main() -> None:
    """Validate shard coverage and regenerate combined statistics."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path, nargs=2)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    (manifest_a, results_a), (manifest_b, results_b) = map(_verify, a.shards)
    if manifest_a["source"] != manifest_b["source"] or manifest_a["power"] != manifest_b["power"]:
        raise ValueError("Incompatible shards")
    if set(manifest_a["inputs"]) & set(manifest_b["inputs"]):
        raise ValueError("Overlapping public inputs between shards")
    a.output.mkdir(parents=True, exist_ok=False)
    summary = _summary(results_a + results_b, a.output, "full21")
    write_json(
        a.output / "SHARDS.json",
        {
            "inputs": manifest_a["inputs"] | manifest_b["inputs"],
            "manifests": [digest(x / "manifest.json") for x in a.shards],
            "result": summary["overall"],
        },
    )
    files = sorted(a.output.iterdir())
    (a.output / "SHA256SUMS").write_text(
        "".join(f"{digest(x)}  {x.name}\n" for x in files), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
