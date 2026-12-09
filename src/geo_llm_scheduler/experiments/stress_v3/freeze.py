"""Stage 3 fail-closed publication and checks. Only permitted nonblind entries initialize."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from ..stress_v2.initialization import ARMS, _dispatch
from ..stress_v2.ledger import digest, dump
from . import blind, paired, trace

INIT_SEED = 29101
PanelResult = tuple[dict[str, str], list[dict] | dict, list[Path]]


def _head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()


def bind(stage2: Path, legacy: Path) -> dict:
    """Verify the accepted 58 inputs and the independently frozen historical panel read-only."""
    signed_manifest = stage2 / "manifest.json"
    signed = json.loads(signed_manifest.read_bytes())
    assert signed["source_commit"] == blind.SIGNED
    assert len(signed["inputs"]) == 58
    assert all(digest(stage2 / k) == v for k, v in signed["inputs"].items())
    assert sum(x.startswith("contract_28/") for x in signed["inputs"]) == 28
    assert sum(x.startswith("dev_30/") for x in signed["inputs"]) == 30
    signed_artifact = stage2 / "quality_receipts" / "delivery-verification.json"
    attestation = json.loads(signed_artifact.read_bytes())
    assert attestation["verified_artifacts"]["manifest.json"] == digest(signed_manifest)
    assert attestation["verified_artifacts"]["contract_28/receipts/verification.json"] == digest(
        stage2 / "contract_28" / "receipts" / "verification.json"
    )
    assert attestation["source"] == blind.SIGNED
    old_manifest = legacy / "manifest.json"
    old = json.loads(old_manifest.read_bytes())
    reference = {x["path"]: x["sha256"] for x in old["instances"]}
    assert len(reference) == 120 and all(digest(legacy / k) == v for k, v in reference.items())
    return dict(
        stage2_root=str(stage2.resolve()),
        stage2_manifest_sha256=digest(signed_manifest),
        stage2_signed_receipt_sha256=digest(signed_artifact),
        accepted_inputs=signed["inputs"],
        historical=dict(
            root=str(legacy.resolve()),
            manifest_sha256=digest(old_manifest),
            count=120,
            independent_reference=reference,
        ),
    )


def replay_panel(
    root: Path, generate: Callable[[Path], PanelResult], audit_name: str
) -> tuple[dict, list[Path]]:
    """Freeze and independently regenerate the unsealed input/provenance panel."""
    files, audit, targets = generate(root)
    dump(root / audit_name, audit)
    with TemporaryDirectory(prefix="stage3-open-replay-") as tmp:
        other = Path(tmp)
        again, evidence, _ = generate(other)
        dump(other / audit_name, evidence)
        assert files == again
        names = [audit_name, *files]
        if isinstance(audit, dict) and audit_name == "trace_source_manifest.json":
            names += [
                "trace_deployment.json",
                *[x["provenance"] for s in audit["services"].values() for x in s["validation"]],
            ]
        assert all(digest(root / k) == digest(other / k) for k in names)
    return dict(
        inputs=files, count=len(files), replay="PASS", audit_sha256=digest(root / audit_name)
    ), targets


def initialization(root: Path, targets: list[Path], workers: int) -> dict:
    """Run only the frozen Dev initializer entry points on paired extensions and Trace."""
    excluded = {"blind_90", "blind_90_sealed", "dev_30", "contract_28"}
    assert targets and all(
        path.parent.name not in excluded and path.parent.name in {"paired_36", "trace_12"}
        for path in targets
    )
    bank = root / "initialization_receipts"
    bank.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="stage3-initialization-") as temp:
        staging = Path(temp)
        inputs = staging / "dev_30"
        inputs.mkdir()
        for path in targets:
            shutil.copyfile(path, inputs / path.name)
            for arm in ARMS:
                name = f"{path.stem}__{arm}__{INIT_SEED}.json"
                old = bank / name
                if old.exists():
                    assert digest(path) == json.loads(old.read_bytes()).get("input_sha256")
                    (staging / "g3_runs").mkdir(exist_ok=True)
                    shutil.copyfile(old, staging / "g3_runs" / name)
        with ThreadPoolExecutor(workers) as pool:
            calls = [
                pool.submit(_dispatch, staging, p.stem, arm, INIT_SEED)
                for p in targets
                for arm in ARMS
            ]
            for task in calls:
                task.result()
        records = []
        for p in targets:
            expected = digest(p)
            for arm in ARMS:
                name = f"{p.stem}__{arm}__{INIT_SEED}.json"
                receipt = staging / "g3_runs" / name
                record = json.loads(receipt.read_bytes())
                shutil.copyfile(receipt, bank / name)
                records.append(
                    dict(
                        path=str(p.relative_to(root)),
                        receipt=name,
                        sha256=digest(receipt),
                        status=record["status"],
                        input_matches=expected == record.get("input_sha256"),
                    )
                )
    good = sum(r["status"] == "PASS" and r["input_matches"] for r in records)
    return dict(
        status="PASS" if good == len(records) else "FAIL",
        cells=len(records),
        passed=good,
        seed=INIT_SEED,
        arms=ARMS,
        records=records,
    )


def freeze(root: Path, stage2: Path, legacy: Path, workers: int) -> dict:
    """Run the committed Blind attempt first, then freeze public panels and initialization evidence."""
    bindings = bind(stage2, legacy)
    source = _head()
    commit = json.loads((root / "blind_commitment.json").read_bytes())
    assert commit["source"] == source
    dev_hashes = {v for p, v in bindings["accepted_inputs"].items() if p.startswith("dev_30/")}
    blind_status = blind.generate(root, dev_hashes)
    panel_blind = {k: v for k, v in blind_status.items() if k != "files"}
    print("Blind", json.dumps(panel_blind, ensure_ascii=False), flush=True)
    if blind_status["status"] != "PASS":
        dump(
            root / "freeze_receipt.json",
            dict(status="BLIND_FAILED_STOPPED", blind=panel_blind, source=source),
        )
        return panel_blind
    pair, init_pair = replay_panel(root, paired.generate, "paired_diff_audit.json")
    print("Pairs verified", pair["count"], flush=True)
    assets = trace.read_acquisition(root / "trace_raw")
    traced, init_trace = replay_panel(
        root,
        lambda path: trace.generate(path, root / "trace_raw", assets),
        "trace_source_manifest.json",
    )
    print("Trace verified", traced["count"], flush=True)
    inputs = {f"blind_90/{k}": v for k, v in blind_status["files"].items()}
    inputs.update(pair["inputs"])
    inputs.update(traced["inputs"])
    assert len(inputs) == 138 and len(set(inputs.values())) == 138
    assert not set(inputs.values()) & set(bindings["accepted_inputs"].values())
    assert bindings == bind(stage2, legacy)
    manifest = dict(
        version="v8/stage3",
        source_commit=source,
        source_parent=blind.SIGNED,
        input_count_including_bindings=196,
        stage3_new_inputs=inputs,
        bindings=bindings,
        blind_commitment=commit,
        blind_counts=panel_blind,
        blind_sealed={p.name: digest(p) for p in sorted((root / "blind_90_sealed").iterdir())},
        paired={k: v for k, v in pair.items() if k != "inputs"},
        trace={k: v for k, v in traced.items() if k != "inputs"},
        parameters=dict(
            blind_recipe="signed F01–F10 with independent child streams",
            pair_seed=paired.PAIR_SEED.decode(),
            trace_deployment_sha256=digest(root / "trace_deployment.json"),
            initializer_seed=INIT_SEED,
            workers=workers,
        ),
        environment=platform.platform(),
    )
    dump(root / "manifest.json", manifest)
    result = initialization(root, init_pair + init_trace, workers)
    dump(root / "initialization_audit.json", result)
    dump(
        root / "freeze_receipt.json",
        dict(
            status="ENGINEERING_AWAITING_TEST_SUITE" if result["status"] == "PASS" else "FAIL",
            manifest_sha256=digest(root / "manifest.json"),
            source=source,
            blind=panel_blind,
            pairs=pair["count"],
            trace=traced["count"],
            initialization={k: v for k, v in result.items() if k != "records"},
        ),
    )
    return {
        "status": result["status"],
        "pairs": pair["count"],
        "trace": traced["count"],
        "init": result["passed"],
    }


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("commit", "freeze"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage2", type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    a = parser.parse_args()
    if a.mode == "commit":
        blind.commit_seed(a.root, _head())
    else:
        if a.stage2 is None or a.legacy is None:
            parser.error("--stage2 and --legacy required")
        print(json.dumps(freeze(a.root, a.stage2, a.legacy, a.workers), ensure_ascii=False))


if __name__ == "__main__":
    _main()
