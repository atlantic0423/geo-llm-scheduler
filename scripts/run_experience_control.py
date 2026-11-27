"""Experience-driven adaptive control screen: 100/200 jobs x 20 instances each (replicates 1-2).

Supports four staged comparison groups aligned with the 2026-11-26 survey & user review:
* ``stage1`` (GS4 probability control): non-adaptive ``G4_GUIDED_RAND_D4``, formula baseline
  ``GS4_GUIDED_RAND_SWITCH_D4``, ``E1_MEM_GS4``, ``E1_SHUF_GS4`` (shuffled-memory control),
  and ``E1_TS_GS4``.
* ``stage2`` (N7 LS wall-clock share control): non-adaptive ``E0_GS4_FIXED_LS``, formula
  baseline ``GS4_GUIDED_RAND_SWITCH_D4``, 3-way decoupled ``E2_SPLIT_N7``, ``E2_MEM_N7``,
  ``E2_SHUF_N7``, and ``E2_TS_N7``.
* ``stage3`` (joint two-timescale sequential control): non-adaptive ``E0_FIXED_BOTH``,
  formula baseline ``GS4_GUIDED_RAND_SWITCH_D4``, ``E3_JOINT_MEM``, ``E3_JOINT_SHUF``,
  and ``E3_JOINT_TS``.
* ``all``: union of all 14 distinct arms across Stages 1-3.
* ``n7_v2_confirm``: prospective three-arm confirmation on replicates 3-4 with
  two new seeds, keeping the existing N7 v2 algorithm registrations unchanged.

Screening instance selection is restricted to 100 and 200 jobs, replicates 1-2 across all 10 families
(20 instances per size = 40 instances per seed), at the standard 1200/2400 s inclusive budgets.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import run_s4_moead as base
from run_lsv2 import source_hash
from slot_assignment_dispatch import dispatch

from geo_llm_scheduler.domain.models import PowerModel
from geo_llm_scheduler.experiments import s4_ablation, s4_moead
from geo_llm_scheduler.experiments.campaign.support import atomic_json
from geo_llm_scheduler.experiments.trans_runner import digest

FORMULA_REF = "GS4_GUIDED_RAND_SWITCH_D4"
STAGE1_ARMS = (
    "G4_GUIDED_RAND_D4",
    FORMULA_REF,
    "E1_MEM_GS4",
    "E1_SHUF_GS4",
    "E1_TS_GS4",
)
STAGE2_ARMS = (
    "E0_GS4_FIXED_LS",
    FORMULA_REF,
    "E2_SPLIT_N7",
    "E2_MEM_N7",
    "E2_SHUF_N7",
    "E2_TS_N7",
)
STAGE3_ARMS = (
    "E0_FIXED_BOTH",
    FORMULA_REF,
    "E3_JOINT_MEM",
    "E3_JOINT_SHUF",
    "E3_JOINT_TS",
)
CONFIRM_ARMS = ("E0_GS4_FIXED_LS", FORMULA_REF, "N7V2_LEDGER_FORMULA")
ALL_ARMS = (
    "E0_FIXED_BOTH",
    "G4_GUIDED_RAND_D4",
    "E0_GS4_FIXED_LS",
    FORMULA_REF,
    "E1_MEM_GS4",
    "E1_SHUF_GS4",
    "E1_TS_GS4",
    "E2_SPLIT_N7",
    "E2_MEM_N7",
    "E2_SHUF_N7",
    "E2_TS_N7",
    "E3_JOINT_MEM",
    "E3_JOINT_SHUF",
    "E3_JOINT_TS",
)
GROUPS: dict[str, tuple[str, ...]] = {
    "stage1": STAGE1_ARMS,
    "stage2": STAGE2_ARMS,
    "stage3": STAGE3_ARMS,
    "all": ALL_ARMS,
    "n7_v2_pilot": ("E0_GS4_FIXED_LS", FORMULA_REF, *s4_moead.N7V2_ARMS),
    "n7_v2_full": ("E0_GS4_FIXED_LS", FORMULA_REF, *s4_moead.N7V2_ARMS),
    "n7_v2_confirm": CONFIRM_ARMS,
}
SIZES = (100, 200)
REPLICATES = 2  # 10 families x 2 replicates = 20 instances per size (40 instances total)
SEEDS = (24,)
PANEL_SIZES = (50, 100, 200)
BLOCKS_PER_SEED = 40
DESIGN = "experience-adaptive-control/v1"
assert set(ALL_ARMS) <= set(s4_moead.EXTRA_ARMS)
BUDGETS = dict(s4_ablation.BUDGETS)
base.MODE.update({a: {"common_fast"} for a in (*ALL_ARMS, *s4_moead.N7V2_ARMS)})

__all__ = [
    "ALL_ARMS",
    "BLOCKS_PER_SEED",
    "BUDGETS",
    "DESIGN",
    "FORMULA_REF",
    "GROUPS",
    "REPLICATES",
    "SEEDS",
    "SIZES",
    "STAGE1_ARMS",
    "STAGE2_ARMS",
    "STAGE3_ARMS",
    "atomic_json",
    "complete",
    "plan",
    "preflight",
    "prepare",
    "shard_blocks",
    "validate_inputs",
    "worker",
]

complete = base.complete
preflight = base.preflight


def worker(root: Path, key: str, arm: str, cpu: int) -> None:
    """Run one sealed arm task through the shared S4 worker."""
    base.worker(root, key, arm, cpu)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _order(index: int, arms: tuple[str, ...]) -> list[str]:
    """Rotate the group's arms' start order cyclically by block index."""
    k = index % len(arms)
    return list(arms[k:] + arms[:k])


def plan(
    records: list[dict], folds: dict, seeds: tuple[int, ...] = SEEDS, group: str = "all"
) -> list[dict]:
    """Selected 100/200-job panel blocks: replicates 1..2 (20 instances per size) x seeds."""
    assert base.SEEDS == (1,) and seeds
    if group == "n7_v2_confirm" and seeds != (31, 32):
        raise ValueError("Confirmation seeds are fixed at 31,32")
    out = []
    for b in base.plan(records, folds):
        if b["n"] not in SIZES:
            continue
        replicate = int(b["key"].split("_r")[-1][:2])
        if group == "n7_v2_confirm":
            if replicate not in (3, 4):
                continue
        elif replicate > REPLICATES:
            continue
        if group == "n7_v2_pilot" and b["key"].split("_", 2)[2] not in {
            "f01_r01",
            "f04_r01",
            "f07_r01",
            "f10_r01",
        }:
            continue
        out += [dict(b, block=f"{b['key']}_s{seed}", seed=seed) for seed in seeds]
    return out


def shard_blocks(
    blocks: list[dict], shard: str = "0/1", group: str = "all"
) -> list[tuple[int, dict]]:
    """Deal blocks to shards longest budget first."""
    k, n = (int(x) for x in shard.split("/"))
    assert 0 <= k < n
    if group == "n7_v2_confirm" and n == 2:
        # Swap the seed-to-host assignment between replicates within each family and size.
        return [(i, b) for i, b in enumerate(blocks) if (int(b["key"][-2:]) + b["seed"]) % 2 == k]
    dealt = sorted(enumerate(blocks), key=lambda ib: (-BUDGETS[ib[1]["n"]], ib[1]["block"]))
    return sorted((ib for j, ib in enumerate(dealt) if j % n == k), key=lambda ib: ib[0])


def _check_panel(panel: Path) -> dict:
    manifest = _read(panel / "manifest.json")
    assert PowerModel(**manifest["power_model"]) == base.LOAD
    assert digest(panel / "manifest.json") == base.PANEL
    assert Counter(r["jobs"] for r in manifest["instances"]) == {n: 40 for n in PANEL_SIZES}
    return manifest


def prepare(
    root: Path,
    panel: Path,
    calibration: Path,
    host: str,
    shard: str = "0/1",
    group: str = "stage1",
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    """Seal inputs, power model, fold mapping, commands and the chosen group's arms."""
    assert group in GROUPS and digest(calibration) == base.CAL
    arms = GROUPS[group]
    panel_manifest = _check_panel(panel)
    folds = _read(calibration)
    chosen = plan(panel_manifest["instances"], folds, seeds=seeds, group=group)
    assert len(chosen) == (8 if group == "n7_v2_pilot" else BLOCKS_PER_SEED) * len(seeds)
    selected = shard_blocks(chosen, shard, group)
    root.mkdir(parents=True, exist_ok=False)
    files = {}
    for p, name in [
        (calibration, "calibration.json"),
        (panel / "manifest.json", "panel_manifest.json"),
    ]:
        target = root / name
        target.write_bytes(p.read_bytes())
        files[name] = digest(target)
    for i, b in selected:
        row = b["row"]
        target = root / row["path"]
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            target.write_bytes((panel / row["path"]).read_bytes())
        assert digest(target) == row["sha256"]
        files[row["path"]] = row["sha256"]
        t = BUDGETS[b["n"]]
        cal = folds[b["fold"]]
        spec = dict(
            key=b["block"],
            instance=b["key"],
            family=b["key"].split("_")[2],
            n=b["n"],
            seed=b["seed"],
            input=row["path"],
            input_sha256=row["sha256"],
            seconds=t,
            calibration_fold=b["fold"],
            power_model=panel_manifest["power_model"],
            order=_order(i, arms),
            config={a: base._config(a, b["seed"], t, cal) for a in arms},
            entry=(
                f"scripts/run_experience_control.py worker"
                f" --root ROOT --key {b['block']} --arm ARM --cpu CPU"
            ),
        )
        path = root / "specs" / (b["block"] + ".json")
        atomic_json(path, spec)
        files[path.relative_to(root).as_posix()] = digest(path)
    m = dict(
        source=source_hash(),
        commit=base._head(),
        design=DESIGN,
        group=group,
        sizes=list(SIZES),
        replicates=1 if group == "n7_v2_pilot" else REPLICATES,
        files=files,
        arms=list(arms),
        formula_ref=FORMULA_REF,
        blocks=[b["block"] for _, b in selected],
        seeds=list(seeds),
        runs=len(selected) * len(arms),
        shard=shard,
        host=host,
        level="prospective panel replication" if group == "n7_v2_confirm" else "development screen",
        window_seconds=20 * 3600,
        power_model=panel_manifest["power_model"],
        solver_seconds=sum(len(arms) * BUDGETS[b["n"]] for _, b in selected),
    )
    atomic_json(root / "manifest.json", m)
    atomic_json(root / "manifest.sha256.json", dict(sha256=digest(root / "manifest.json")))


def validate_inputs(root: Path) -> dict:
    """Reject any matrix, policy, power-model, source or input drift before dispatch."""
    assert digest(root / "manifest.json") == _read(root / "manifest.sha256.json")["sha256"]
    m = _read(root / "manifest.json")
    group = m["group"]
    seeds = tuple(m["seeds"])
    assert m["commit"] == base._head() and m["source"] == source_hash()
    assert m["design"] == DESIGN and group in GROUPS and seeds
    arms = GROUPS[group]
    assert tuple(m["arms"]) == arms and m["replicates"] == (
        1 if group == "n7_v2_pilot" else REPLICATES
    )
    assert PowerModel(**m["power_model"]) == base.LOAD
    assert digest(root / "panel_manifest.json") == base.PANEL
    assert digest(root / "calibration.json") == base.CAL
    for name, sha in m["files"].items():
        assert digest(root / name) == sha, name
    folds = _read(root / "calibration.json")
    records = _read(root / "panel_manifest.json")["instances"]
    chosen = plan(records, folds, seeds=seeds, group=group)
    expected = {b["block"] for _, b in shard_blocks(chosen, m["shard"], group)}
    assert expected == set(m["blocks"]) and len(m["blocks"]) == len(expected)
    for key in m["blocks"]:
        s = _read(root / "specs" / (key + ".json"))
        assert s["seconds"] == BUDGETS[s["n"]] and set(s["order"]) == set(arms)
        assert len(s["order"]) == len(arms) and s["n"] in SIZES
        assert s["seed"] in seeds and PowerModel(**s["power_model"]) == base.LOAD
        for arm in arms:
            want = json.loads(
                json.dumps(base._config(arm, s["seed"], s["seconds"], folds[s["calibration_fold"]]))
            )
            assert s["config"][arm] == want
    assert m["runs"] == len(m["blocks"]) * len(arms)
    return m


def _parse_seeds(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return SEEDS
    vals = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    assert vals and len(vals) == len(set(vals))
    return vals


def main() -> None:
    """Prepare, validate, preflight, run one case or dispatch on distinct physical cores."""
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "validate", "preflight", "dispatch", "worker"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--panel", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--host", default="local")
    p.add_argument("--group", choices=tuple(GROUPS))
    p.add_argument("--seeds", default=None)
    p.add_argument("--key")
    p.add_argument("--arm", choices=(*ALL_ARMS, *s4_moead.N7V2_ARMS))
    p.add_argument("--cpu", type=int)
    p.add_argument("--cpus")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    if a.action == "prepare":
        prepare(
            a.root,
            a.panel,
            a.calibration,
            a.host,
            a.shard,
            a.group or "stage1",
            _parse_seeds(a.seeds or ("31,32" if a.group == "n7_v2_confirm" else None)),
        )
    elif a.action == "validate":
        manifest = validate_inputs(a.root)
        if a.group is not None and a.group != manifest["group"]:
            p.error("--group does not match the sealed manifest")
        print(manifest["runs"])
    elif a.action == "preflight":
        preflight(a.root, a.key)
    elif a.action == "worker":
        worker(a.root, a.key, a.arm, a.cpu)
    else:
        cores = [int(c) for c in a.cpus.split(",")]
        topo = {
            tuple(
                (Path(f"/sys/devices/system/cpu/cpu{c}/topology") / f).read_text().strip()
                for f in ("physical_package_id", "core_id")
            )
            for c in cores
        }
        assert len(cores) == len(topo) >= 1 and set(cores) <= os.sched_getaffinity(0)
        result = dispatch(
            a.root, sys.modules[__name__], cores, Path(__file__).resolve(), interval=2
        )
        print(json.dumps(result), flush=True)
        if result["state"] != "complete":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
