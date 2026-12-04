"""Run the focused V3 terminal comparisons against paired local baselines."""

from __future__ import annotations

import argparse
import importlib
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

import run_terminal_dedup_chain as v2

from geo_llm_scheduler.neural_timing.terminal_a7 import ZERO_RAW_ROOT_LIMIT

OUT = v2.ROOT / "outputs/terminal_dedup_chain_v3_patch_20261205"
BASE = "37ada32"
ARMS = (v2.ARMS[0], v2.ARMS[3])
CASES = ("F04_50", "F04_100", "F02_50", "F03_50", "F05_100", "F06_200", "F08_100")
PAIRS = (
    ("F04_100", 31002),
    ("F04_100", 31003),
    ("F04_50", 31003),
    ("F03_50", 31002),
    ("F03_50", 31003),
)
REPORT = "TERMINAL_DEDUP_CHAIN_V3_PATCH_REPORT.md"
RECEIPT = "TERMINAL_DEDUP_CHAIN_V3_PATCH_RECEIPT.json"


def verify_v2() -> dict[str, str]:
    """Read back all 111 registered old outputs without altering the old campaign."""
    manifest = {}
    for line in (v2.OUT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert Path(name).name == name and v2.sha(v2.OUT / name) == digest
        manifest[name] = digest
    assert len(manifest) == 111
    return manifest


def copy_prefix(folder: Path, case: str, seed: int, hashes: dict[str, str]) -> None:
    """Materialize the three verified V2 prefix files into the new campaign."""
    core = f"S2-{case}-{seed}"
    for name in (f"{core}.prefix.pkl", f"{core}.prefix.sha.json", f"{core}-prefix.json.gz"):
        path = folder / name
        digest = hashes[name]
        if not path.is_file():
            part = path.with_suffix(".part")
            shutil.copyfile(v2.OUT / name, part)
            assert v2.sha(part) == digest
            part.replace(path)
        assert v2.sha(path) == digest


def stage_readouts(
    first: list[dict[str, Any]], second: list[dict[str, Any]], phase: dict[str, Any]
) -> dict[str, Any]:
    """Record paired deltas, subdivisions and the focused local checks."""

    def saving(a: dict[str, Any], b: dict[str, Any]) -> float | None:
        delta = v2.difference(a["tight_bill"], b["tight_bill"])
        return delta if math.isfinite(delta) else None

    result: dict[str, Any] = dict(stage1={}, stage2={})
    for row in first:
        name = row["case"]
        a, b = (row["arms"][arm] for arm in ARMS)
        result["stage1"][name] = dict(
            delta_hv=b["hv"] - a["hv"],
            saving=saving(a, b),
            pass1_net_hv=phase["stage1"][name][ARMS[1]]["hv_gain"][1],
            arm3_hv=b["hv"],
            breadth=b["breadth"],
            released_s=b["released_s"],
        )
    for row in second:
        name, seed = row["case"], row["seed"]
        key = f"S2-{name}-{seed}"
        a, b = (row[k] for k in ("Base_E2E", "Winner_E2E"))
        result["stage2"][key] = dict(
            delta_hv=b["hv"] - a["hv"],
            saving=saving(a, b),
            pass1_net_hv=phase["stage2"][key]["Winner_E2E"]["hv_gain"][1],
            breadth=b["breadth"],
        )
    result["stage2_checks"] = v2.online_gate(second)["checks"]
    return result


def render(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    stats: dict[str, Any],
    root: dict[str, Any],
    audit: dict[str, Any],
) -> str:
    """Render evidence from both stages, keeping Windows and Linux claims separate."""
    lines = [
        "# 末段目标去重 V3 收口补丁",
        "",
        "Windows 核 2 串行逻辑与定向配对复验。F08 等墙钟吞吐与全量 10 对正式裁决留待 48 核 Linux。"
        "阶段 1 使用历史冻结 95% 档案和真实 30/60/120 秒尾窗。阶段 2 复用 V2 同一份 95% 快照、"
        "提议去重表、随机流和入档事件，计时排除序列化及独立复算。",
        "",
        "## V2 根因及快剪定标",
        "",
        "| V2 场次 | P1 入档 | P1 参考框外 | P1 ΔHV | 首个有效物理根 | A7 秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in root["rows"]:
        lines.append(
            f"| {row['key']} | {row['old_p1_admits']} | {row['old_p1_outside_ref']} | "
            f"{row['p1_hv_gain']:+.6f} | {row['first_legal'] or '无'} | {row['old_a7_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            "V2 冻结入档事件重建 A7 交接，按 MS 与开始时刻去重，"
            "逐根重算压缩移动，不受当时剩余墙钟影响。F05_100 的第 4 根首现有效移动，"
            "F06_200 为第 3 根，F04 为第 1 根。连续四个不同物理根的原始移动数均为零才快剪。"
            "这一阈值保护已核查的旧交接，不能保证所有新交接的晚根机会。",
            "",
            "扫描以主前沿快照整轮完成，再吸收新入档。同一轮备选有界，A7 续跑从暂停的原轮次和候选继续。"
            "T1 上限仍为三分之一，Pass 1 初段上限仍为剩余时间 55%，每桶最多 3 个备选 MS。",
            "",
            "## 阶段 1｜14 场配对",
            "",
            "| 案例 | HV 基线 → V3 | 紧档元 基线 → V3 | V3 P1 ΔHV | 首轮 扫/计划（紧档） | "
            "首轮源 Flow 范围 | A7 秒 / 物理根 / 快剪 | 续跑 秒 / exact | 释放秒 |",
            "|---|---|---|---:|---|---|---|---|---:|",
        ]
    )

    def cells(b: dict[str, Any]) -> str:
        q = b["breadth"]
        return (
            f"{q['first_round_with_resume_scan']}/{q['first_round_sources_planned']} ({q['first_round_tight_sources']}) | "
            f"{q['first_round_flow_range']} | {b['a7_s']:.3f} / {q['a7_checked_roots']} / "
            f"{q['a7_early_prune'] or '无'} | {b['p1_resume_s']:.3f} / {b['p1_resume_exact']}"
        )

    for row in first:
        name = row["case"]
        a, b = (row["arms"][arm] for arm in ARMS)
        p1 = stats["stage1"][name]["pass1_net_hv"]
        lines.append(
            f"| {name} | {a['hv']:.6f} → {b['hv']:.6f} | {v2.fmt(a['tight_bill'])} → "
            f"{v2.fmt(b['tight_bill'])} | {p1:+.6f} | {cells(b)} | {b['released_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 阶段 2｜5 对定向复验",
            "",
            "| 配对 | HV 基线 → V3 | 省电费元 | V3 P1 ΔHV | 首轮 扫/计划（紧档） | "
            "首轮源 Flow 范围 | A7 秒 / 物理根 / 快剪 | 续跑 秒 / exact | 配对门 |",
            "|---|---|---:|---:|---|---|---|---|---|",
        ]
    )
    for row in second:
        name, seed = row["case"], row["seed"]
        a, b = (row[arm] for arm in ("Base_E2E", "Winner_E2E"))
        s = stats["stage2"][f"S2-{name}-{seed}"]
        passed = stats["stage2_checks"][f"{name}/{seed}"]
        lines.append(
            f"| {name}/{seed} | {a['hv']:.6f} → {b['hv']:.6f} | {s['saving']:+.6f} | "
            f"{s['pass1_net_hv']:+.6f} | {cells(b)} | {passed} |"
        )
    lines.extend(
        [
            "",
            "## 复算与交付",
            "",
            f"- 阶段 1 复算 {audit['stage1']['admissions']} 条入档事件、"
            f"{audit['stage1']['archives']} 个终态档案点。",
            f"- 阶段 2 复算 {audit['stage2']['admissions']} 条入档事件（含共享前缀一次）、"
            f"{audit['stage2']['archives']} 个终态档案点。",
            "- 最大误差为零，硬截止后入档为零。两阶段逐相位 HV 见 PHASE_ATTRIBUTION.json。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Execute the frozen V3 panel without modifying any historic artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    proc = importlib.import_module("psutil").Process()
    proc.cpu_affinity([v2.CPU])
    assert all(os.environ.get(key) == "1" for key in v2.THREADS)
    assert proc.cpu_affinity() == [v2.CPU]
    torch = importlib.import_module("torch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    extension = importlib.import_module("_neural_timing").__file__
    assert extension is not None
    native = Path(extension).resolve()
    assert (
        native.is_relative_to(v2.HERE / "build/terminal_a7_native") and v2.sha(native) == v2.NATIVE
    )
    for path, digest in v2.WEIGHTS.values():
        assert v2.sha(path) == digest
    head = v2.git("rev-parse", "HEAD")
    base = v2.git("rev-parse", BASE)
    assert args.smoke or (head != base and not v2.git("status", "--porcelain"))
    assert v2.git("merge-base", head, base) == base
    assert not v2.git(
        "diff",
        "--name-only",
        BASE,
        "HEAD",
        "--",
        "src/geo_llm_scheduler/neural_timing/native.cpp",
        "src/geo_llm_scheduler/archive/pareto.py",
    )
    folder = v2.HERE / "build/dedup_chain_v3_smoke" if args.smoke else OUT
    folder.mkdir(exist_ok=True, parents=True)
    hashes = verify_v2()
    root = v2.read(OUT / "V2_ROOT_AUDIT.json")
    protected = [
        r["first_legal"]
        for r in root["rows"]
        if any(name in r["key"] for name in ("F04", "F05", "F06"))
    ]
    assert all(isinstance(r, int) and 0 < r <= ZERO_RAW_ROOT_LIMIT for r in protected)
    assert ZERO_RAW_ROOT_LIMIT in protected
    identity = dict(
        v2_commit=base,
        commit=head,
        stage1=CASES,
        stage2=PAIRS,
        cutoff_roots=ZERO_RAW_ROOT_LIMIT,
        single_core=v2.CPU,
        arms=ARMS,
        weights={str(n): dict(path=str(p), sha256=h, cap=8) for n, (p, h) in v2.WEIGHTS.items()},
        native_sha256=v2.NATIVE,
        input_sha256={name: v2.sha(v2.DEV / f"{name}.json") for name in CASES},
        reference_sha256=v2.sha(v2.HISTORY / "DEV30_RESULTS.json"),
        flow_caps_sha256=v2.sha(v2.HISTORY / "DEV30_FLOW_CAPS.csv"),
        releases="Windows focused only",
    )
    ident = folder / "RUN_IDENTITY.json"
    if ident.is_file():
        assert v2.read(ident) == identity | dict(
            stage1=list(CASES), stage2=[list(p) for p in PAIRS], arms=list(ARMS)
        )
    else:
        v2.publish(ident, identity)
    if not args.smoke:
        assert v2.read(folder / "QUALITY_GATES.json")["commit"] == head

    prior, caps, _ = v2.prior_info()
    first, second = [], []
    cases = ("F08_100",) if args.smoke else CASES
    pairs = (("F08_100", 31002),) if args.smoke else PAIRS
    for case in cases:
        path = folder / f"S1-{case}.json"
        if not path.is_file():
            result = v2.stage1_case(
                folder,
                case,
                v2.load_instance(v2.DEV / f"{case}.json"),
                prior[case]["physical_reference"],
                caps[case],
                smoke=args.smoke,
                arms=ARMS,
                cover_breadth=True,
                prune_empty_a7_roots=True,
            )
            v2.publish(path, result)
        first.append(v2.read(path))
        print("DONE", path.stem, flush=True)
    for case, seed in pairs:
        path = folder / f"S2-{case}-{seed}.json"
        if not args.smoke:
            copy_prefix(folder, case, seed, hashes)
        if not path.is_file():
            result = v2.stage2_pair(
                folder,
                case,
                v2.load_instance(v2.DEV / f"{case}.json"),
                prior[case]["physical_reference"],
                caps[case],
                seed,
                ARMS[1],
                smoke=args.smoke,
                cover_breadth=True,
                prune_empty_a7_roots=True,
            )
            v2.publish(path, result)
        second.append(v2.read(path))
        print("DONE", path.stem, flush=True)
    phase = v2.phase_attribution(folder, first, second, prior, caps)
    v2.publish(folder / "PHASE_ATTRIBUTION.json", phase)
    if args.smoke:
        return
    assert len(first) == 7 and len(second) == 5
    stats = stage_readouts(first, second, phase)
    groups = dict(
        stage1=[a["audit"] for r in first for a in r["arms"].values()],
        stage2=[r[key]["audit"] for r in second for key in ("Base_E2E", "Winner_E2E")]
        + [r["prefix_checks"] for r in second],
    )
    exact = {
        s: {k: sum(r[k] for r in rows) for k in ("archives", "admissions")}
        for s, rows in groups.items()
    }
    report = render(first, second, stats, root, exact)
    assert not re.search(r"\\[()\[\]]", report) and report.count("$$") % 2 == 0
    (folder / REPORT).write_text(report, encoding="utf-8")
    assert verify_v2() == hashes
    receipt = dict(
        identity=identity,
        stage1_arms=14,
        stage2_pairs=5,
        local_checks=stats,
        independent_exact=exact,
        maximum_exact_abs_error=0,
        hard_late_admissions=0,
        v2_unchanged=len(hashes),
        quality=v2.read(folder / "QUALITY_GATES.json"),
    )
    v2.publish(folder / RECEIPT, receipt)
    v2.write_hashes(folder)
    print(exact, flush=True)


if __name__ == "__main__":
    main()
