"""Public Dev paired diagnostic for objective-deduplicated T1 and terminal chaining."""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import importlib
import json
import os
import pickle
import re
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

from run_terminal_chained_a7 import (
    CASES,
    CPU,
    DEV,
    HERE,
    HISTORY,
    NATIVE,
    ROOT,
    SEEDS,
    THREADS,
    WEIGHTS,
    candidate,
    git,
    historical_prefix,
    metrics,
    persist_snapshot,
    prepare,
    publish,
    sha,
    spatial_args,
    view,
)

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.terminal_neural import neural_terminal, physical_row
from geo_llm_scheduler.neural_timing.terminal_sources import frontier_owners

BASE = "3a009c8"
OUT = ROOT / "outputs/terminal_dedup_chain_20261204"
ARMS = ("Arm0_base", "Arm1_dedup_t1cap", "Arm2_dedup_p1_a7", "Arm3_dedup_chain_p1_a7")
CORE = ("F04_50", "F04_100", "F02_50", "F03_50")
ONLINE = (*CORE, "F08_100")
GUARDS = ("F05_100", "F06_200", "F08_100", "F08_200")
HV_TOL = 1e-9
SIGNIFICANT_HV = 0.005
BILL_TOL = 1e-9
SIGNIFICANT_BILL = 0.01
GS4_GAP_FRACTION = 0.25
PASS1_CHAIN_SHARE = 0.55


def arm_options(arm: str) -> dict[str, Any]:
    """Return the preregistered treatment switches."""
    if arm == ARMS[0]:
        return {}
    chain = arm in ARMS[2:]
    return dict(
        dedup_terminal_sources=True,
        t1_budget_share=1 / 3,
        chained_scan=arm == ARMS[3],
        pass1_budget_share=PASS1_CHAIN_SHARE if chain else 1.0,
        chained_a7=chain,
        chained_a7_budget_share=1.0,
    )


def physical(point: Candidate) -> dict[str, Any]:
    """Include actual OS so independent feasibility and timing can be replayed."""
    return physical_row(point) | {"os": point.genotype.os}


def archived_rows(
    terminal: dict[str, Any], updates: list[dict[str, Any]], cutoff: float
) -> list[dict[str, Any]]:
    """Serialize every terminal archive insertion, including transient front members."""
    by_exact = {row["exact"]: row["elapsed_s"] for row in updates}
    assert len(by_exact) == len(updates)
    result = []
    position = terminal["prefix_exact"] if "prefix_exact" in terminal else 0
    for row in terminal["expansion"]:
        position += 1
        if row.get("admitted") is True:
            result.append(
                dict(
                    phase="T1",
                    commit_s=by_exact.pop(position),
                    cutoff_s=terminal["expansion_cutoff_s"],
                    point=row,
                )
            )
    polish = terminal["polish"]
    for call in polish["calls"]:
        phase = call.get("phase", "pass1")
        default_cut = polish.get("pass1_cutoff_s", cutoff)
        if phase == "pass2":
            ms, os_ = call["incumbent_ms"], call["incumbent_os"]
            limit = call.get("chain_deadline_s", polish["pass2_deadline_s"])
        else:
            if "source_ms" in call:
                ms, os_ = call["source_ms"], call["source_os"]
            else:
                source = terminal["sources"][call["source"]]
                ms = source["ms"]
                os_ = source.get("os", tuple(i // 2 for i in range(len(ms))))
            limit = default_cut
        for row in call["candidates"]:
            position += 1
            if row["outcome"] == "inserted":
                t = by_exact.pop(position)
                assert t == row["completed_s"]
                point = {name: row[name] for name in ("starts", "flow", "bill", "tou", "demand")}
                point.update(ms=ms, os=os_, origin="terminal:" + call["operator"])
                result.append(dict(phase=phase, commit_s=t, cutoff_s=limit, point=point))
    assert not by_exact and position == terminal["exact"] + terminal.get("prefix_exact", 0)
    return result


def timing(terminal: dict[str, Any], deadline: float) -> dict[str, Any]:
    """Account for setup, evaluated sources, phase times and unused wall clock."""
    audit = terminal["polish"]
    extend = terminal["expansion"]
    before = terminal.get("before", {}).get("archive", ())
    pass2 = [call for call in audit["calls"] if call.get("phase") == "pass2"]
    pass1 = [call for call in audit["calls"] if call.get("phase") != "pass2"]
    p1_end = audit.get("pass1_finished_s", audit.get("pass2_start_s", audit["finished_s"]))
    return dict(
        archive_input=len(before) if before else None,
        t1_frontier_sources=terminal.get("t1_frontier_sources"),
        t1_planned_ms=terminal.get("t1_planned_ms", len({tuple(r["ms"]) for r in before}) or None),
        expanded_ms=terminal["expanded_ms"],
        t1_exact=len(extend),
        t1_s=terminal["expansion_end_s"] - terminal["started_s"],
        t1_cutoff_s=terminal["expansion_cutoff_s"],
        t1_overrun_s=max(0.0, terminal["expansion_end_s"] - terminal["expansion_cutoff_s"]),
        p1_s=max(0.0, p1_end - audit["started_s"]),
        p1_planned=audit.get("frontier_sources", len(audit["source_order"])),
        p1_sources=len(dict.fromkeys(call["source"] for call in pass1)),
        p1_calls=len(pass1),
        p1_exact=sum(len(call["candidates"]) for call in pass1),
        p1_stop=audit["stop"],
        a7_s=audit.get("pass2_elapsed_s", 0.0),
        a7_overrun_s=audit.get("pass2_overrun_s", 0.0),
        a7_steps=len(pass2),
        a7_roots=len({call["chain_id"] for call in pass2}),
        a7_exact=sum(len(call["candidates"]) for call in pass2),
        a7_insertions=sum(
            row["outcome"] == "inserted" for call in pass2 for row in call["candidates"]
        ),
        a7_raw_moves=sum(call["raw_moves"] for call in pass2),
        released_s=max(0.0, deadline - terminal["finished_s"]),
        actual_reclaim_s=max(0.0, deadline - terminal.get("reclaimed_start_s", deadline)),
        reclaim_exact=terminal.get("reclaimed_exact", 0),
        terminal_finish_s=terminal["finished_s"],
        total_terminal_exact=terminal["exact"],
    )


def score(rows: list[dict[str, Any]], frame: dict[str, Any], cap: float) -> dict[str, Any]:
    """Evaluate with the case's frozen historical reference and physical Flow cap."""
    return metrics([(r["flow"], r["bill"]) for r in rows], frame, cap)


def read(path: Path) -> Any:
    """Read an immutable JSON result."""
    return json.loads(path.read_bytes())


def pack(path: Path, value: Any) -> None:
    """Atomically publish a compressed physical audit."""
    temp = path.with_suffix(".part")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temp.replace(path)


def unpack(path: Path) -> Any:
    """Read a finished compressed audit."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def audit(
    path: Path, problem: ProblemInstance, budget: float, prefix_cutoff: float | None
) -> dict[str, int]:
    """Independently rescore every persisted admitted and final point."""
    data = unpack(path)
    counts = dict(admissions=0, archives=0)
    for row in data["admissions"]:
        t, limit = row["commit_s"], row["cutoff_s"]
        assert 0 <= t < limit <= budget
        if row["phase"] == "spatial_prefix":
            assert prefix_cutoff is not None and t < prefix_cutoff
        candidate(problem, row["point"])
        counts["admissions"] += 1
    for row in data["final"]:
        candidate(problem, row)
        counts["archives"] += 1
    return counts


def prior_info() -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Load the common historical frame, frozen tight bounds and GS4 bills."""
    history = read(HISTORY / "DEV30_RESULTS.json")["cases"]
    with (HISTORY / "DEV30_FLOW_CAPS.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["case"] in CASES and float(r["ratio"]) == 1.05
        ]
    caps = {r["case"]: float(r["cap_s"]) for r in rows if r["arm"] == "v2"}
    bills = {r["case"]: float(r["bill"]) for r in rows if r["arm"] == "default"}
    assert set(caps) == set(bills) == set(CASES)
    return history, caps, bills


def stage1_case(
    folder: Path,
    name: str,
    problem: ProblemInstance,
    frame: dict[str, Any],
    cap: float,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Replay the four complete tails from one independently checked historical archive."""
    p, digest, _ = historical_prefix(name, problem)
    size = len(problem.jobs)
    budget = 1.5 if smoke else {50: 30.0, 100: 60.0, 200: 120.0}[size]
    result: dict[str, Any] = dict(
        case=name,
        budget=budget,
        source_sha256=digest,
        archive_members=len(p.members),
        frontier_points=len(frontier_owners(p.members)),
        exact_objectives=len({c.evaluation.objectives for c in p.members}),
        prefix=metrics(view(p), frame, cap),
        arms={},
    )
    # Keep arm identity fixed and alternate order across instances.
    arm_order = ARMS if CASES.index(name) % 2 == 0 else ARMS[::-1]
    for arm in arm_order:
        print(f"  S1 {name} {arm}", flush=True)
        start = perf_counter()
        archive, tail, updates = neural_terminal(
            problem,
            p,
            Random(derive(SEEDS[0], "step4-terminal")),
            lambda: perf_counter() - start,
            budget,
            functools.partial(prepare, size),
            **arm_options(arm),
        )
        assert all(h["elapsed_s"] < budget for h in updates)
        final = [physical(row) for row in archive.members]
        readout = timing(tail, budget)
        if readout["t1_planned_ms"] is None:
            readout["t1_planned_ms"] = len({point.genotype.ms for point in p.members})
        inserts = archived_rows(tail, updates, budget)
        payload = folder / f"S1-{name}-{arm}.json.gz"
        pack(payload, dict(admissions=inserts, final=final))
        checked = audit(payload, problem, budget, None)
        result["arms"][arm] = dict(
            **score(final, frame, cap),
            **readout,
            input_archive_members=len(p.members),
            audit=checked,
            insertions={
                phase: sum(r["phase"] == phase for r in inserts)
                for phase in ("T1", "pass1", "pass2")
            },
        )
    return result


def difference(before: float | None, after: float | None) -> float:
    """Return improvement of a minimizing objective, allowing a newly feasible cap."""
    if before is None:
        return float("inf") if after is not None else 0.0
    return float("-inf") if after is None else before - after


def select_stage2(rows: list[dict[str, Any]], gs4: dict[str, float]) -> dict[str, Any]:
    """Apply the frozen Stage 1 success and no-regression gates before Stage 2."""
    outcome = {}
    for arm in ARMS[1:]:
        successes = []
        strong = []
        regressions = []
        deltas = []
        for row in rows:
            base, new = row["arms"][ARMS[0]], row["arms"][arm]
            case = row["case"]
            delta = new["hv"] - base["hv"]
            bill = difference(base["tight_bill"], new["tight_bill"])
            if case in CORE:
                deltas.append(delta)
                if delta >= SIGNIFICANT_HV:
                    successes.append(case)
            if case in CORE[:3]:
                base_gain = base["hv"] - row["prefix"]["hv"]
                doubled = delta >= SIGNIFICANT_HV and new["hv"] - row["prefix"]["hv"] >= 2 * max(
                    0, base_gain
                )
                gap = (
                    0.0 if base["tight_bill"] is None else max(0.0, base["tight_bill"] - gs4[case])
                )
                if doubled or bill >= max(SIGNIFICANT_BILL, GS4_GAP_FRACTION * gap):
                    strong.append(case)
            if case in GUARDS and (delta < -HV_TOL or bill < -BILL_TOL):
                regressions.append(case)
            if case.startswith("F08") and new["released_s"] < 0.80 * row["budget"]:
                regressions.append(f"{case}:release")
        outcome[arm] = dict(
            hv_core_pass=successes,
            strong_pass=strong,
            regressions=regressions,
            mean_core_delta=sum(deltas) / len(deltas) if deltas else 0.0,
            passed=len(successes) >= 3 and len(strong) >= 2 and not regressions,
        )
    eligible = [arm for arm in ARMS[1:] if outcome[arm]["passed"]]
    choice = (
        max(eligible, key=lambda arm: (outcome[arm]["mean_core_delta"], -ARMS.index(arm)))
        if eligible
        else None
    )
    return dict(winner=choice, candidates=outcome)


def stage2_pair(
    folder: Path,
    name: str,
    problem: ProblemInstance,
    frame: dict[str, Any],
    cap: float,
    seed: int,
    winner: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Restore the same 95% archive, library, pending draw and RNG into both arms."""
    size = len(problem.jobs)
    budget = 6.0 if smoke else {50: 120.0, 100: 240.0}[size]
    prefix_cut = 0.95 * budget
    key = f"S2-{name}-{seed}"
    snap_file = folder / f"{key}.prefix.pkl"
    proof = snap_file.with_suffix(".sha.json")
    evidence = folder / f"{key}-prefix.json.gz"
    snapshot_rows = []
    options = spatial_args(size)
    if proof.is_file():
        digest = read(proof)["sha256"]
        assert sha(snap_file) == digest
        with snap_file.open("rb") as stream:
            snap = pickle.load(stream)
    else:

        def record_prefix(_phase: str, seconds: float, c: Candidate) -> None:
            snapshot_rows.append(
                dict(
                    phase="spatial_prefix", commit_s=seconds, cutoff_s=prefix_cut, point=physical(c)
                )
            )

        state = search_spatial(
            problem,
            seed,
            budget,
            **options,
            capture_pre_terminal=True,
            on_archive_admission=record_prefix,
        )
        snap = state["upper_v2_snapshot"]
        pack(evidence, dict(admissions=snapshot_rows, final=[]))
        digest = persist_snapshot(snap_file, snap)
    assert (
        snap.stage == "pre-terminal" and snap.spatial_cutoff == prefix_cut and snap.terminal is None
    )
    assert len(unpack(evidence)["admissions"]) == snap.archive.insertions
    prefix_checks = audit(evidence, problem, budget, prefix_cut)
    raw_time = snap.elapsed
    prefix = metrics(view(snap.archive), frame, cap)
    results = {}
    choices = (("Base_E2E", ARMS[0]), ("Winner_E2E", winner))
    for label, arm in choices if seed == SEEDS[0] else choices[::-1]:
        print(f"  S2 {name} {seed} {label} {arm}", flush=True)
        spatial = []

        def record_reclaim(phase: str, seconds: float, c: Candidate) -> None:
            assert phase == "reclaimed-search"
            spatial.append(dict(phase=phase, commit_s=seconds, cutoff_s=budget, point=physical(c)))

        config = options | {
            "terminal_pass": functools.partial(
                neural_terminal, prepare=functools.partial(prepare, size), **arm_options(arm)
            )
        }
        out = search_spatial(
            problem, seed, budget, **config, resume=snap, on_archive_admission=record_reclaim
        )
        terminal = out["terminal"]
        assert out["history"][: len(snap.history)] == snap.history
        assert terminal["prefix_exact"] == snap.exact
        assert terminal["before"]["cutoff_s"] == prefix_cut
        assert all(row["elapsed_s"] < budget for row in out["history"])
        after_terminal = terminal["after"]["archive"]
        # T1 and Pass 1/A7 history precedes the first reclaimed search exact.
        tail_updates = [
            h
            for h in out["history"][len(snap.history) :]
            if h["exact"] <= snap.exact + terminal["exact"]
        ]
        admissions = archived_rows(terminal, tail_updates, budget)
        final = out["archive"]
        assert (
            len(admissions) + len(spatial)
            == out["archive_totals"]["insertions"] - snap.archive.insertions
        )
        payload = folder / f"{key}-{label}.json.gz"
        pack(payload, dict(admissions=admissions + spatial, final=final))
        checked = audit(payload, problem, budget, prefix_cut)
        after = score(after_terminal, frame, cap)
        results[label] = dict(
            **score(final, frame, cap),
            **timing(terminal, budget),
            after_terminal=after,
            audit=checked,
            wall_return_s=out["elapsed_s"],
            reclaim_insertions=len(spatial),
            terminal_insertions={
                phase: sum(r["phase"] == phase for r in admissions)
                for phase in ("T1", "pass1", "pass2")
            },
        )
    return dict(
        case=name,
        seed=seed,
        budget=budget,
        prefix_sha256=digest,
        prefix_checks=prefix_checks,
        prefix=prefix,
        prefix_observed_s=raw_time,
        **results,
    )


def online_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use paired end-to-end evidence for the F04 bottleneck and protected controls."""
    if not rows:
        return {"verdict": "STAGE1_NO_PASS"}
    targets = {}
    for row in rows:
        case, seed = row["case"], row["seed"]
        control, trial = row["Base_E2E"], row["Winner_E2E"]
        delta = trial["hv"] - control["hv"]
        bill = difference(control["tight_bill"], trial["tight_bill"])
        if case in ("F04_50", "F04_100"):
            ok = delta >= -HV_TOL and bill >= SIGNIFICANT_BILL
        elif case.startswith("F08"):
            # Allow 5% single-core evaluation count noise with equal or better HV/bill.
            ok = (
                delta >= -HV_TOL
                and bill >= -BILL_TOL
                and trial["reclaim_exact"] >= 0.95 * control["reclaim_exact"]
            )
        else:
            ok = delta > HV_TOL and bill >= -BILL_TOL
        targets[f"{case}/{seed}"] = bool(ok)
    return dict(
        verdict="PROMOTE_TO_WIDER_DEV" if all(targets.values()) else "HOLD_AFTER_E2E",
        checks=targets,
    )


def fmt(x: float | None, ndigits: int = 6) -> str:
    """Render a physical metric without conflating infeasibility and zero."""
    return "NA" if x is None else f"{x:.{ndigits}f}"


def render(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    gate: dict[str, Any],
    outcome: dict[str, Any],
    gs4: dict[str, float],
    historical: dict[str, Any],
) -> str:
    """Produce the full two-phase comparison, denominator and release telemetry."""
    lines = [
        "# 末段目标去重交接、T1 限时与链式精修",
        "",
        f"- 阶段 1 胜出 **{gate['winner'] or '无'}**。",
        f"- 最终裁决 **{outcome['verdict']}**。",
        "",
        "冻结为 30/60/120 秒真实尾窗与 120/240 秒端到端窗口。"
        "三规模均使用已批准冻结 T1 权重与 cap=8，阶段 1 与阶段 2 统一使用 Dev30 同例历史物理参考系。"
        "GS4 列为历史全预算锚点，阶段 2 的等墙钟比较为 Base 与 Winner。",
        "",
        "## 阶段 1｜完整 T1 + 精修 + A7",
        "",
        "| 案例 | 臂 | 95% 档案 / 精确目标 / 严格前沿 | T1 计划 / 实际 MS | P1 实际 / 初始源 |"
        " T1 / P1 / A7 秒 | A7 根 / exact / 入档 | 余时 s | 初始 / 终态 HV | 紧档元 | 历史 GS4 紧档元 |",
        "|---|---|---|---|---|---|---|---:|---|---:|---:|",
    ]
    for item in first:
        for arm in ARMS:
            cell = item["arms"][arm]
            lines.append(
                f"| {item['case']} | {arm} | {item['archive_members']} / {item['exact_objectives']} "
                f"/ {item['frontier_points']} | {cell['t1_planned_ms'] or 'NA'} / {cell['expanded_ms']} "
                f"| {cell['p1_sources']} / {cell['p1_planned']} "
                f"| {cell['t1_s']:.3f} / {cell['p1_s']:.3f} / {cell['a7_s']:.3f} "
                f"| {cell['a7_roots']} / {cell['a7_exact']} / {cell['a7_insertions']} "
                f"| {cell['released_s']:.3f} | {item['prefix']['hv']:.6f} / {cell['hv']:.6f} "
                f"| {fmt(cell['tight_bill'])} | {gs4[item['case']]:.6f} |"
            )
    lines.extend(["", "### 事前晋级门", ""])
    for arm, j in gate["candidates"].items():
        lines.append(
            f"- {arm}：过线 {j['passed']}，核心显著 HV {j['hv_core_pass']}，"
            f"双倍净增或账单追近 {j['strong_pass']}，保护例异常 {j['regressions']}。"
        )
    lines.extend(
        [
            "",
            "显著 HV 指增 0.005 以上。紧档至少降低 0.01 元，且消除原臂到历史 GS4 正差距的至少四分之一。"
            "F05/F06/F08 要求 HV 与紧档同时无退化，两例 F08 还需释放至少 80% 尾窗。"
            "同一候选需同时满足所有门，多个胜出时按核心平均 HV 增量选定。",
            "",
            "## 阶段 2｜同 95% 前缀端到端",
            "",
        ]
    )
    if not second:
        lines.append("阶段 1 无候选整体过线，按合同结束于阶段 1。")
    else:
        lines.extend(
            [
                "| 案例 | 种子 | 总秒 | T1→P1→A7 s Base / Winner | 终态 HV Base → Winner |"
                " 紧档元 Base → Winner | 历史 GS4 HV / 紧档元 | 回收 s / exact Base → Winner | 门 |",
                "|---|---:|---:|---|---|---|---|---|---|",
            ]
        )
        for item in second:
            x, y = item["Base_E2E"], item["Winner_E2E"]
            name = item["case"]
            seed = item["seed"]
            ok = outcome["checks"][f"{name}/{seed}"]
            phases = [
                "→".join(f"{cell[f'{stage}_s']:.3f}" for stage in ("t1", "p1", "a7"))
                for cell in (x, y)
            ]
            lines.append(
                f"| {name} | {item['seed']} | {item['budget']:.0f} | {' / '.join(phases)} "
                f"| {x['hv']:.6f} → {y['hv']:.6f} | {fmt(x['tight_bill'])} → {fmt(y['tight_bill'])} "
                f"| {historical[name]['default']['hv_wall']:.6f} / {gs4[name]:.6f} "
                f"| {x['actual_reclaim_s']:.3f} / {x['reclaim_exact']} → "
                f"{y['actual_reclaim_s']:.3f} / {y['reclaim_exact']} "
                f"| {ok} |"
            )
        lines.append("")
        lines.append(
            "F04 各对的紧档门为 0.01 元且 HV 不劣。F02/F03 各种子要求 HV 正向且紧档不劣。"
            "F08 要求两个目标均不退化，余时搜索 exact 至少保留 95%。"
        )
    lines.extend(
        [
            "",
            "## 实现和计时口径",
            "",
            "- 同目标代表按精确 MS、starts、OS 字典序选定。T1 对同一 MS 只推理一次，用规划与实际数单列覆盖。",
            "- T1 上限为开始时余窗的三分之一。两个带 A7 的臂共享 Pass 1 剩余 refine 时间 55% 上限，"
            "提前收敛的余时交给 A7，剩余时间由端到端空间搜索回收。",
            "- A7 的非末起点软派发上限为 A7 初始窗口的三分之一，给不同起点公平进入机会。"
            "已证实无合法压缩移动的物理起点在另一模式中直接跳过。",
            "- 链式 Pass 1 对物理键和目标向量各记账一次，入档变动后重选当前严格有效的非支配代表。"
            "档案内部保留原有身份语义。",
            "- 核 2 串行。同步工作可能晚返，但所有入档时间均严格早于各自硬截止。"
            "落盘与独立复算在计时外。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run the frozen stages serially with per-case recovery and final read-back."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    process = importlib.import_module("psutil").Process()
    process.cpu_affinity([CPU])
    assert process.cpu_affinity() == [CPU] and all(os.environ.get(key) == "1" for key in THREADS)
    torch = importlib.import_module("torch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    extension = importlib.import_module("_neural_timing").__file__
    assert extension is not None
    native = Path(extension).resolve()
    assert native.is_relative_to(HERE / "build/terminal_a7_native") and sha(native) == NATIVE
    head = git("rev-parse", "HEAD")
    assert args.smoke or not git("status", "--porcelain")
    base = git("rev-parse", BASE)
    assert git("merge-base", head, base) == base
    assert not git(
        "diff",
        "--name-only",
        BASE,
        "HEAD",
        "--",
        "src/geo_llm_scheduler/neural_timing/native.cpp",
        "src/geo_llm_scheduler/archive/pareto.py",
    )
    for path, digest in WEIGHTS.values():
        assert sha(path) == digest
    folder = HERE / "build/dedup_chain_smoke" if args.smoke else OUT
    folder.mkdir(exist_ok=True, parents=True)
    frozen = dict(
        schema=1,
        commit=head,
        base=base,
        affinity=[CPU],
        weights={str(n): dict(path=str(p), sha256=d, cap=8) for n, (p, d) in WEIGHTS.items()},
        native_sha256=NATIVE,
        inputs={name: sha(DEV / f"{name}.json") for name in CASES},
        caps_sha256=sha(HISTORY / "DEV30_FLOW_CAPS.csv"),
        references_sha256=sha(HISTORY / "DEV30_RESULTS.json"),
        gate_reference_sha256=sha(
            ROOT / "outputs/terminal_chained_a7_f04_gate_20261204/F04_GATE_REPORT.md"
        ),
        t1_share=1 / 3,
        pass1_share=PASS1_CHAIN_SHARE,
        a7_first_root_share=1 / 3,
        hv_threshold=SIGNIFICANT_HV,
        bill_cny_threshold=SIGNIFICANT_BILL,
        gs4_gap_share=GS4_GAP_FRACTION,
        gs4_eval_context="historic frozen full budget; paired reference is the same-case frame",
    )
    identity = folder / "RUN_IDENTITY.json"
    if identity.is_file():
        assert read(identity) == frozen
    else:
        publish(identity, frozen)
    prior, caps, gs4 = prior_info()
    full = CASES if not args.smoke else ("F08_100",)
    stage1 = []
    for name in full:
        case_file = folder / f"S1-{name}.json"
        problem = load_instance(DEV / f"{name}.json")
        if not case_file.is_file():
            value = stage1_case(
                folder,
                name,
                problem,
                prior[name]["physical_reference"],
                caps[name],
                smoke=args.smoke,
            )
            publish(case_file, value)
        stage1.append(read(case_file))
        print(f"DONE S1 {name}", flush=True)
    gate = select_stage2(stage1, gs4)
    print("GATE", json.dumps(gate, ensure_ascii=False), flush=True)
    publish(folder / "STAGE1_GATE.json", gate)
    winner = ARMS[3] if args.smoke else gate["winner"]
    stage2 = []
    if winner is not None:
        names = ONLINE if not args.smoke else full
        for name in names:
            problem = load_instance(DEV / f"{name}.json")
            for seed in SEEDS if not args.smoke else SEEDS[:1]:
                file = folder / f"S2-{name}-{seed}.json"
                if not file.is_file():
                    pair = stage2_pair(
                        folder,
                        name,
                        problem,
                        prior[name]["physical_reference"],
                        caps[name],
                        seed,
                        winner,
                        smoke=args.smoke,
                    )
                    publish(file, pair)
                stage2.append(read(file))
                print(f"DONE S2 {name} {seed}", flush=True)
    if args.smoke:
        return
    assert len(stage1) == 8 and len(stage2) == (10 if winner is not None else 0)
    outcome = online_gate(stage2)
    checked1 = [a["audit"] for row in stage1 for a in row["arms"].values()]
    checked2 = [row[key]["audit"] for row in stage2 for key in ("Base_E2E", "Winner_E2E")]
    checked2.extend(row["prefix_checks"] for row in stage2)
    report = render(stage1, stage2, gate, outcome, gs4, prior)
    assert not re.search(r"\\[()[\]]", report) and report.count("$$") % 2 == 0
    (folder / "TERMINAL_DEDUP_CHAIN_REPORT.md").write_text(report, encoding="utf-8")
    receipt = dict(
        identity=frozen,
        stage1_cases=len(stage1),
        stage1_arms=len(stage1) * len(ARMS),
        stage2_pairs=len(stage2),
        gate=gate,
        outcome=outcome,
        independent_exact={
            name: {kind: sum(r[kind] for r in rows) for kind in ("admissions", "archives")}
            for name, rows in (("stage1", checked1), ("stage2", checked2))
        },
        maximum_exact_abs_error=0.0,
        hard_late_admissions=0,
        worktree_clean=not git("status", "--porcelain"),
        decisions=[
            "T1 weights locked at cap 8 per all three sizes.",
            "T1 one-third; both A7 arms reserve at least 45% of the polish phase.",
            "Deterministic full-objective dedup; exact physical key and objective tracked in chain.",
            "Native binary reused by hash; no server, no default change.",
            "Stage 2 gated by independently audited Stage 1; F08 reclaim requires 95% exact.",
        ],
    )
    qa = folder / "QUALITY_GATES.json"
    if qa.is_file():
        receipt["quality"] = read(qa)
    publish(folder / "TERMINAL_DEDUP_CHAIN_RECEIPT.json", receipt)
    write_hashes(folder)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def write_hashes(folder: Path) -> None:
    """Hash the completed artifacts and verify them in a second pass."""
    manifest = folder / "SHA256SUMS"
    members = [p for p in sorted(folder.iterdir()) if p.is_file() and p != manifest]
    assert all(p.suffix != ".part" for p in members)
    manifest.write_text("".join(f"{sha(p)}  {p.name}\n" for p in members), encoding="utf-8")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert sha(folder / name) == digest


if __name__ == "__main__":
    main()
