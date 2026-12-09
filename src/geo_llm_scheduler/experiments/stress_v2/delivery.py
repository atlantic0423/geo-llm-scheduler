"""Rebuild the Stage 1/2 records from Dev-only recipes, independent of solver output."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import median
from typing import Any

from geo_llm_scheduler.io.loaders import load_instance, save_instance
from geo_llm_scheduler.io.validation import validate_problem

from .anti_toy import check_grid, inspect_input
from .audit import features, mechanism
from .contracts import contracts
from .dev import CAPS, REGIONS, SEEDS, build
from .ledger import digest, dump, witness
from .moves import reconcile

NAMES = (
    "独占路障与短任务",
    "正交资源与碎片",
    "长 Decode / D 窄池",
    "长 Prefill / P 窄池",
    "可隔离单峰",
    "窄谷与正需量冲突",
    "单向跌价悬崖",
    "高 idle 可压缩尾部",
    "跨前沿结构切换",
    "单迁陷阱",
)
RECIPES = (
    "20% exclusive roadblocks and affordable concurrent shorts; Hb=1600s.",
    "80% orthogonal pairs, distributed lanes, fixed final release computed from serial lane work.",
    "10% long Decode jobs, narrow D pool, 12:1 long-stage ratio, fixed Hb=9000s.",
    "10% long Prefill jobs, narrow P pool, 12:1 long-stage ratio, fixed Hb=9000s.",
    "Complementary pairs in the source region produce one isolated 900s peak; fixed background schedules.",
    "The same 900s cohort placement crosses the source valley; positive demand rate 1.4 times break-even.",
    "Staggered regional downward cliffs; compare Prefill timing with fixed Decode and whole-batch delay.",
    "60% idle/active power; an idle region and 450s removable batch tail under geographic TOU.",
    "40% receiver block; continuous work-share and critical-path bounds exclude intersections of three rectangles.",
    "40% joint migration; per-job two-resource savings bound vs the receiver peak or extended idle horizon.",
)
REVISIONS = (
    "Prior Dev release dc05a37 was rejected. Its zero idle, constant tariffs and shrinking/dust jobs remain documented in the archived release.",
    "F02 fixed the final release to the serial lane completion plus 120s after N=200 failed the equal-horizon witness.",
    "F05 lowered all target-family demand multipliers from .95 to .55 after the original 50-task witness exceeded the .75 demand-share ceiling.",
    "F02/F07/F08 originally grew 6/8/12 machines, causing nearly doubled load. Recalibrated to 3/6/12 with fixed 3600s; F05/F06 now use 4/8/14 machines and fixed 2700s. Inputs with matching SHA256 retain their genuine initialization receipts.",
    "F09/F10 raised idle from the preliminary .005 to .12. The revised singleton proof covers final partial windows through an explicit tail-energy term.",
)
ACCEPTED_STAGE1 = "ff12350a3c806fd7d8296ce7e152b7c652d4c5d0ff07781439283598edd052b7"


def _stage1(root: Path) -> None:
    folder = root / "contract_28"
    receipt = folder / "receipts" / "verification.json"
    if not list(folder.rglob("*.json")):
        dump(receipt, contracts(root))
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*.json")):
        h.update(path.relative_to(folder).as_posix().encode() + bytes([0]) + path.read_bytes())
    assert h.hexdigest() == ACCEPTED_STAGE1, "Signed Stage 1 inputs or ledger changed"


def _source() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()


def generate(root: Path) -> dict:
    """Produce only the 58 authorized inputs, reference ledgers and hash manifest."""
    for name in ("dev_30", "certificates", "contract_28"):
        (root / name).mkdir(parents=True, exist_ok=True)
    _stage1(root)
    anti_rows = []
    rows: list[dict] = []
    for f in range(1, 11):
        for n in (50, 100, 200):
            key = f"F{f:02d}_{n}"
            p, plans, params = build(f, n)
            validate_problem(p)
            assert (
                p.power_model.legacy
                and len({(m.vram, m.idle_kw, m.active_kw) for m in p.instances}) == 1
            )
            assert all(r.demand_rate > 0 for r in p.regions)
            path = root / "dev_30" / f"{key}.json"
            staged = path.with_suffix(".tmp")
            save_instance(p, staged)
            staged.replace(path)
            p = load_instance(path)
            books = {k: witness(p, g, s) for k, (g, s) in plans.items()}
            evidence = mechanism(f, p, books)
            first, second = list(plans)[:2]
            g, s = plans[first]
            g2, s2 = plans[second]
            movement = reconcile(p, g, s, g2, s2)
            check = features(p, params, books[first])
            audit_row = inspect_input(p, params, books[first], evidence)
            anti_rows.append(audit_row)
            ops = sum(p.profile(o).duration for o in range(2 * n))
            params.update(
                recipe=RECIPES[f - 1],
                compute_capacity=1,
                vram_gb=16,
                activity_model="two-state",
                total_processing_seconds=ops,
                first_witness=first,
                input_sha256=digest(path),
                template_revision=3,
            )
            cert = root / "certificates" / f"{key}.json"
            dump(
                cert,
                dict(
                    key=key,
                    recipe=params,
                    witnesses=books,
                    mechanism=evidence,
                    incremental_comparison=dict(
                        source=first,
                        target=second,
                        edits=movement["edits"],
                        max_abs_errors=movement["max_abs_errors"],
                    ),
                ),
            )
            rows.append(
                dict(
                    key=key,
                    path="dev_30/" + path.name,
                    sha256=digest(path),
                    params=params,
                    metrics=check,
                    anti_toy=audit_row,
                    certificate="certificates/" + cert.name,
                    certificate_sha256=digest(cert),
                )
            )
    gate4 = check_grid(anti_rows)
    dump(root / "G4_ANTI_TOY.json", gate4)
    assert gate4["status"] == "PASS", gate4["scale_checks"]
    drift = {}
    for f in range(1, 11):
        cells = [x for x in rows if x["params"]["family"] == f]
        table = {}
        for x in cells:
            m = x["metrics"]
            r = m["rho"]
            size = x["params"]["jobs"]
            table[size] = dict(
                all_c=r["all"]["compute"],
                all_v=r["all"]["vram"],
                p_c=r["P"]["stage_compute"],
                p_v=r["P"]["stage_vram"],
                d_c=r["D"]["stage_compute"],
                d_v=r["D"]["stage_vram"],
                paths=m["limits_actual"][2],
                kv=m["kappa_quantiles"][2],
                exclusive=m["exclusive_share"],
                complement=m["complement_share"],
                duration_p_to_d=m["duration_p_to_d"],
                tail_fraction=m["tail_job_work_share"],
                demand_share=m["demand_share"],
            )
        drift[f"F{f:02d}"] = {
            "by_size": table,
            "absolute_spread": {
                k: max(v[k] for v in table.values()) - min(v[k] for v in table.values())
                for k in table[50]
            },
        }
    inputs = {
        x.relative_to(root).as_posix(): digest(x)
        for name in ("contract_28", "dev_30")
        for x in sorted((root / name).glob("*.json"))
    }
    assert len(inputs) == 58
    manifest = dict(
        protocol="stress-bench-v2/stage12",
        model="Math Model v8 + Coding Contract v1",
        base="514c543c5218160220242de927e1ff8a1d4d4401",
        source_commit=_source(),
        families={
            f"F{f:02d}": dict(name=NAMES[f - 1], regions=REGIONS[f - 1], recipe=RECIPES[f - 1])
            for f in range(1, 11)
        },
        seeds=SEEDS,
        selection="Predeclared Dev grid; no quality screening.",
        unit="seconds, GB, kW, CNY",
        caps=dict(
            max_regional=CAPS[0],
            max_per_job=CAPS[1],
            mean_per_job=CAPS[2],
            topology=CAPS[3],
            global_cartesian=CAPS[4],
            full_pass_per_job=40,
        ),
        initialization=dict(
            seeds=SEEDS,
            budgets_seconds={50: 600, 100: 1200, 200: 2400},
            median_fraction_cap=0.15,
            individual_fraction_cap=0.25,
        ),
        revisions=REVISIONS,
        accepted_stage1=ACCEPTED_STAGE1,
        G4_sha256=digest(root / "G4_ANTI_TOY.json"),
        inputs=inputs,
        dev=rows,
        drift=drift,
    )
    dump(root / "manifest.json", manifest)
    return manifest


def summarize(root: Path) -> dict:
    """Validate the complete receipt matrix and write both machine and human summaries."""
    from . import initialization
    from .initialization import ARMS

    harness_hash = digest(Path(initialization.__file__))

    m = json.loads((root / "manifest.json").read_bytes())
    contract = json.loads((root / "contract_28" / "receipts" / "verification.json").read_bytes())
    stats = []
    failures = []
    error_max: dict[str, float] = {}
    assert len(contract) == 28 and all(v["status"] == "PASS" for v in contract.values())
    _stage1(root)
    assert digest(root / "G4_ANTI_TOY.json") == m["G4_sha256"]
    gate4 = json.loads((root / "G4_ANTI_TOY.json").read_bytes())
    proof_table = []
    for name, case in contract.items():
        if name.startswith("K6"):
            for key, error in case["updated"]["max_abs_errors"].items():
                error_max[key] = max(error_max.get(key, 0.0), error)
    for x in m["dev"]:
        cert = json.loads((root / x["certificate"]).read_bytes())
        assert digest(root / x["certificate"]) == x["certificate_sha256"]
        if x["params"]["family"] >= 9:
            proof = cert["mechanism"]
            proof_table.append(
                dict(
                    key=x["key"],
                    result=proof["result"],
                    core=proof["core_fraction"],
                    gaps=proof.get("interval_gaps"),
                    distances=proof.get("signature_distances"),
                    bounds=[r["weighted_migration_interval"] for r in proof["rows"]]
                    if "interval_gaps" in proof
                    else None,
                    max_q=proof.get("max_single_q"),
                    D=proof.get("uniform_D"),
                    sum_q=proof.get("block_sum_q"),
                    paths=proof.get("legal_moves"),
                    jobs=proof.get("moves"),
                    joint_gain=proof.get("joint_bill_gain"),
                    compact_gain=proof.get("compact_joint_bill_gain"),
                    min_bill_margin=min(
                        (r["bill_margin"] for r in proof["rows"] if "bill_margin" in r),
                        default=None,
                    ),
                )
            )
        for key, value in cert["incremental_comparison"]["max_abs_errors"].items():
            error_max[key] = max(error_max.get(key, 0), value)
    for key, sha in m["inputs"].items():
        assert digest(root / key) == sha
    for arm in ARMS:
        for n in (50, 100, 200):
            fractions = []
            runs = []
            for f in range(1, 11):
                key = f"F{f:02d}_{n}"
                for seed in SEEDS:
                    path = root / "g3_runs" / f"{key}__{arm}__{seed}.json"
                    r: dict[str, Any] = (
                        json.loads(path.read_bytes())
                        if path.exists()
                        else dict(status="MISSING", key=key, seed=seed, algorithm=arm)
                    )
                    if (
                        r["status"] != "PASS"
                        or r.get("harness_sha256") != harness_hash
                        or r.get("input_sha256") != m["inputs"][f"dev_30/{key}.json"]
                    ):
                        failures.append(
                            dict(
                                key=key,
                                seed=seed,
                                algorithm=arm,
                                status=r["status"],
                                harness_ok=r.get("harness_sha256") == harness_hash,
                                hash_ok=r.get("input_sha256") == m["inputs"][f"dev_30/{key}.json"],
                            )
                        )
                    else:
                        fractions.append(r["fraction"])
                        for field, error in r["single_step_errors"].items():
                            error_max[field] = max(error_max.get(field, 0.0), error)
                    runs.append(r)
            q = sorted(fractions)
            stats.append(
                dict(
                    algorithm=arm,
                    n=n,
                    passed=len(q),
                    expected=30,
                    median=median(q) if q else None,
                    p90=q[math.ceil(0.9 * len(q)) - 1] if q else None,
                    worst=max(q, default=None),
                    retries=sum(x.get("retries", 0) for x in runs),
                    rows=runs,
                )
            )
    quality = (
        json.loads((root / "quality.json").read_bytes()) if (root / "quality.json").exists() else {}
    )
    g3 = (
        "PASS"
        if not failures and all(x["median"] <= 0.15 and x["worst"] <= 0.25 for x in stats)
        else "FAIL"
    )
    g1 = {
        k: dict(
            peaks=v["exact_peaks"],
            a8=v["a8_original_peaks"],
            reduced=v["strict_reduced"],
            moved=v["moved_windows"],
        )
        for k, v in contract.items()
        if k.startswith("K3")
    }
    report = dict(
        source_commit=m["source_commit"],
        G1=dict(status="PASS_WITH_KNOWN_DIFFERENCE", cases=g1),
        G2=dict(status="PASS", cases=[k for k in contract if k.startswith(("K1", "K2"))]),
        G3=dict(
            status=g3, failed_or_stale=failures, groups=stats, maximum_incremental_errors=error_max
        ),
        G4_ANTI_TOY=gate4,
        quality=quality,
        contracts={k: v["status"] for k, v in contract.items()},
        strict_certificates=proof_table,
    )
    dump(root / "gate_report.json", report)
    from .report import render

    lines = render(m, report)
    (root / "STAGE12_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "summarize"))
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    if a.root.name != "stress_bench_v2_dev_20261129":
        raise ValueError("Dedicated Stage 1/2 output required")
    (generate if a.mode == "generate" else summarize)(a.root)


if __name__ == "__main__":
    _main()
