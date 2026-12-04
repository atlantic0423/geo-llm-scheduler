"""Public Dev paired diagnostic for objective-deduplicated T1 and terminal chaining."""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import importlib
import importlib.util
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
    path_for,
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
from geo_llm_scheduler.neural_timing.terminal_refine import refine_archive
from geo_llm_scheduler.neural_timing.terminal_sources import frontier_owners, pass1_sources

BASE = "f5b6777"
PREVIOUS = ROOT / "outputs/terminal_dedup_chain_20261204"
OUT = ROOT / "outputs/terminal_dedup_chain_v2_20261204"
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
ALTERNATIVES = 3
ALTERNATE_PEAK_ONLY = False
CORE_RELEASE_S = 5.0
PHASES = ("T1", "pass1", "pass2", "pass1_resume")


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
        pass1_alternatives=ALTERNATIVES,
        alternate_peak_only=ALTERNATE_PEAK_ONLY,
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
        default_cut = cutoff if phase == "pass1_resume" else polish.get("pass1_cutoff_s", cutoff)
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
            limit = call.get("cutoff_s", default_cut)
            assert limit == default_cut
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


def breadth_coverage(terminal: dict[str, Any], frame: dict[str, Any], cap: float) -> dict[str, Any]:
    """Summarize real source coverage of the chained scan and A7's root probes."""
    polish = terminal["polish"]
    calls = polish["calls"]
    flow_ref = frame["ideal"][0] + frame["span"][0] * frame["reference"][0]
    plan: dict[tuple[int, str, int], float] = {}
    for call in calls:
        if "source_round" in call:
            plan[call["source_round"], call["phase"], call["source"]] = call["source_flow"]
    primary = [f for (n, phase, _), f in plan.items() if n == 1 and phase == "pass1"]
    first_full = list({source: f for (n, _, source), f in plan.items() if n == 1}.values())
    return dict(
        first_pass1_round_scan=len(primary),
        first_round_with_resume_scan=len(first_full),
        first_round_sources_planned=polish.get("frontier_sources"),
        first_round_tight_sources=sum(f <= cap for f in first_full),
        first_round_flow_range=[min(first_full), max(first_full)] if first_full else None,
        pass1_reference_flow=flow_ref,
        pass1_covered_in_frame=sum(f <= flow_ref for f in primary),
        total_rounds=max((n for n, _, _ in plan), default=0),
        a7_checked_roots=polish.get("pass2_checked_roots"),
        a7_early_prune=polish.get("pass2_early_prune"),
        a7_root_initial_moves=[
            [c["chain_id"], c["raw_moves"]]
            for c in calls
            if c.get("phase") == "pass2" and c["step"] == 0
        ],
    )


def timing(terminal: dict[str, Any], deadline: float) -> dict[str, Any]:
    """Account for setup, evaluated sources, phase times and unused wall clock."""
    audit = terminal["polish"]
    extend = terminal["expansion"]
    before = terminal.get("before", {}).get("archive", ())
    pass2 = [call for call in audit["calls"] if call.get("phase") == "pass2"]
    pass1 = [call for call in audit["calls"] if call.get("phase", "pass1") == "pass1"]
    resumes = [call for call in audit["calls"] if call.get("phase") == "pass1_resume"]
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
        p1_resume_s=audit.get("pass1_resume_finished_s", 0.0)
        - audit.get("pass1_resume_started_s", 0.0),
        p1_resume_sources=len({(c["source_ms"], c["source_starts"]) for c in resumes}),
        p1_resume_exact=sum(len(c["candidates"]) for c in resumes),
        p1_resume_insertions=sum(
            row["outcome"] == "inserted" for c in resumes for row in c["candidates"]
        ),
        p1_resume_stop=audit.get("pass1_resume_stop"),
        p1_alternate_sources=len(
            {
                (call["source_ms"], call["source_starts"])
                for call in pass1 + resumes
                if call.get("alternate_rank", 0)
            }
        ),
        p1_continued_batches=sum(c.get("continuation", False) for c in resumes),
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
        if row["phase"] == "pass1_resume":
            assert limit == budget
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
    arms: tuple[str, ...] = ARMS,
    cover_breadth: bool = False,
    prune_empty_a7_roots: bool = False,
) -> dict[str, Any]:
    """Replay the complete tails from one independently checked historical archive."""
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
    arm_order = arms if CASES.index(name) % 2 == 0 else arms[::-1]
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
            prune_empty_a7_roots=prune_empty_a7_roots,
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
            **(dict(breadth=breadth_coverage(tail, frame, cap)) if cover_breadth else {}),
            input_archive_members=len(p.members),
            audit=checked,
            insertions={phase: sum(r["phase"] == phase for r in inserts) for phase in PHASES},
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
        core_protection = []
        f04 = CORE[:2]
        for row in rows:
            base, new = row["arms"][ARMS[0]], row["arms"][arm]
            case = row["case"]
            delta = new["hv"] - base["hv"]
            bill = difference(base["tight_bill"], new["tight_bill"])
            if case in CORE:
                deltas.append(delta)
                if delta >= SIGNIFICANT_HV:
                    successes.append(case)
            if case in CORE[2:] and (
                delta < -HV_TOL or bill < -BILL_TOL or new["released_s"] < CORE_RELEASE_S
            ):
                core_protection.append(case)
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
        strict = len(successes) >= 3 and len(strong) >= 2 and not regressions
        calibrated = (
            all(n in successes and n in strong for n in f04)
            and not core_protection
            and not regressions
        )
        outcome[arm] = dict(
            hv_core_pass=successes,
            strong_pass=strong,
            regressions=regressions,
            calibrated_core_failures=core_protection,
            mean_core_delta=sum(deltas) / len(deltas) if deltas else 0.0,
            strict_gate=strict,
            calibrated_gate=calibrated,
            passed=strict or calibrated,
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
    cover_breadth: bool = False,
    prune_empty_a7_roots: bool = False,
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
                neural_terminal,
                prepare=functools.partial(prepare, size),
                prune_empty_a7_roots=prune_empty_a7_roots,
                **arm_options(arm),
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
            **(dict(breadth=breadth_coverage(terminal, frame, cap)) if cover_breadth else {}),
            after_terminal=after,
            audit=checked,
            wall_return_s=out["elapsed_s"],
            reclaim_insertions=len(spatial),
            terminal_insertions={
                phase: sum(r["phase"] == phase for r in admissions) for phase in PHASES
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
    attribution: dict[str, Any],
    preflight: dict[str, Any],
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
        "| 案例 | 臂 | 95% 档案 / 精确目标 / 容差前沿 | T1 计划 / 实际 MS | P1 实际 / 主源 |"
        " T1 / P1 / A7 秒 | A7 根 / exact / 入档 | P1 续跑 s / 源 / exact / 入档 | 余时 s | 初始 / 终态 HV | 紧档元 | 历史 GS4 紧档元 |",
        "|---|---|---|---|---|---|---|---|---:|---|---:|---:|",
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
                f"| {cell['p1_resume_s']:.3f} / {cell['p1_resume_sources']} / {cell['p1_resume_exact']} / {cell['p1_resume_insertions']} "
                f"| {cell['released_s']:.3f} | {item['prefix']['hv']:.6f} / {cell['hv']:.6f} "
                f"| {fmt(cell['tight_bill'])} | {gs4[item['case']]:.6f} |"
            )
    lines.extend(["", "### 事前晋级门", ""])
    for arm, j in gate["candidates"].items():
        lines.append(
            f"- {arm} 的原门禁为 {j['strict_gate']}，校准门禁为 {j['calibrated_gate']}。"
            f"核心显著 HV {j['hv_core_pass']}，强改善 {j['strong_pass']}，"
            f"核心持平或余时未达 {j['calibrated_core_failures']}，保护例异常 {j['regressions']}。"
        )
    lines.extend(
        [
            "",
            "显著 HV 指增 0.005 以上。紧档至少降低 0.01 元，且消除原臂到历史 GS4 正差距的至少四分之一。"
            "F05/F06/F08 要求 HV 与紧档同时无退化，两例 F08 还需释放至少 80% 尾窗。"
            "校准门要求两例 F04 同时显著且强改善，F02/F03 同时守住 HV 与紧档且各释放至少 5 秒。"
            "两套门均检查四个保护例及 F08 余时。通过任一门可晋级，多臂过门按核心平均 HV 增量选定。",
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
                "| 案例 | 种子 | 总秒 | T1→P1→A7→续跑 s Base / Winner | 终态 HV Base → Winner |"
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
                "→".join(f"{cell[f'{stage}_s']:.3f}" for stage in ("t1", "p1", "a7", "p1_resume"))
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
            "- 容差桶以按目标排序首点为固定锚，桶内主代表按 MS、starts、OS 字典序选定。"
            "T1 仅使用主代表，Pass 1 在主代表后轮转每桶最多 3 个 max-min MS 汉明备选，均跑三算子。",
            "- T1 上限为开始时余窗的三分之一。两个带 A7 的臂共享 Pass 1 剩余 refine 时间 55% 上限，"
            "提前收敛的余时交给 A7，剩余时间由端到端空间搜索回收。",
            "- A7 的非末起点软派发上限为 A7 初始窗口的三分之一，给不同起点公平进入机会。"
            "已证实无合法压缩移动的物理起点在另一模式中直接跳过。",
            "- 链式 Pass 1 按物理键和容差桶分别记账。A7 早退后续跑未完成算子或其尚未求值的候选。"
            "已在子截止前派发但晚返的评价只记一次并丢弃，续跑按总截止提交。",
            "- 核 2 串行。同步工作可能晚返，但所有入档时间均严格早于各自硬截止。"
            "落盘与独立复算在计时外。",
            "",
        ]
    )
    lines.extend(
        [
            "## 原始证据与预检",
            "",
            "- 旧 F02_50 的 5 个有效入档均来自 PeakCoalition，且相应 MS 全未入旧去重候选。"
            "流时间 71050 的同目标簇在本机重算为 3 个仅相差数 ULP 的浮点账单。"
            "其中一个有效源原本就和最低账单同桶，证实只修 ULP 不足。历史候选并未证明字典序系统性压向最紧克隆。",
            "- 旧 Arm2 在 F05_100 扫过 132/236 个源，A7 用 1.939 秒、释放 17.623 秒。"
            "在 F06_200 扫过 107/239 个源，A7 用 9.349 秒、释放 29.772 秒。续跑收益按同臂的物理入档事件单列。",
            f"- F02_50 预检各配置的 HV 与耗时见 `PREFLIGHT.json`。选定 3 个备选与全算子，"
            f"历史基线 HV {preflight['old_base_hv']:.6f}。预检只测 Pass 1，正式回放含完整 T1 与真实尾窗。",
            "",
            "## 按精修阶段归因",
            "",
            "| 案例 | 臂 | T1 ΔHV | 初段 P1 ΔHV | A7 ΔHV | 续跑 P1 ΔHV |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for case, row in attribution["stage1"].items():
        for arm in ARMS:
            gains = row[arm]["hv_gain"]
            lines.append(f"| {case} | {arm} | " + " | ".join(f"{x:+.6f}" for x in gains) + " |")
    lines.extend(["", "逐阶段物理紧档、净增量与端到端对照见 `PHASE_ATTRIBUTION.json`。", ""])
    return "\n".join(lines)


def phase_attribution(
    folder: Path,
    stage1: list[dict[str, Any]],
    stage2: list[dict[str, Any]],
    prior: dict[str, Any],
    caps: dict[str, float],
) -> dict[str, Any]:
    """Rebuild phase quality on the frozen frame from serialized physical admissions."""
    spec = importlib.util.spec_from_file_location(
        "dedup_v2_bounded_history", HISTORY / "bounded_json.py"
    )
    assert spec is not None and spec.loader is not None
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)

    def summarize(
        prefix: list[tuple[float, float]],
        payload: Path,
        phases: tuple[str, ...],
        name: str,
        want: dict[str, Any],
    ) -> dict[str, Any]:
        frame, cap = prior[name]["physical_reference"], caps[name]
        evidence = unpack(payload)
        readouts = [metrics(prefix, frame, cap)]
        accumulated = list(prefix)
        for phase in phases:
            accumulated.extend(
                (event["point"]["flow"], event["point"]["bill"])
                for event in evidence["admissions"]
                if event["phase"] == phase
            )
            readouts.append(metrics(accumulated, frame, cap))
        assert score(evidence["final"], frame, cap) == {
            k: want[k] for k in ("hv", "tight_bill", "archive_points")
        }
        drift = abs(readouts[-1]["hv"] - want["hv"])
        assert drift < 1e-9
        return dict(
            hv_after=[r["hv"] for r in readouts],
            tight_bill_after=[r["tight_bill"] for r in readouts],
            hv_gain=[b["hv"] - a["hv"] for a, b in zip(readouts, readouts[1:])],
            hv_union_drift=drift,
        )

    first, second = {}, {}
    for row in stage1:
        name = row["case"]
        path = path_for(name, "v2")
        assert sha(path) == row["source_sha256"]
        stored = reader.fields(path, ("terminal",))["terminal"]["before"]["archive"]
        prefix = [(r["flow"], r["bill"]) for r in stored]
        first[name] = {
            arm: summarize(prefix, folder / f"S1-{name}-{arm}.json.gz", PHASES, name, values)
            for arm, values in row["arms"].items()
        }
    for row in stage2:
        name = row["case"]
        key = f"S2-{name}-{row['seed']}"
        path = folder / f"{key}.prefix.pkl"
        assert sha(path) == row["prefix_sha256"]
        with path.open("rb") as stream:
            prefix = view(pickle.load(stream).archive)
        second[key] = {
            arm: summarize(
                prefix,
                folder / f"{key}-{arm}.json.gz",
                (*PHASES, "reclaimed-search"),
                name,
                row[arm],
            )
            for arm in ("Base_E2E", "Winner_E2E")
        }
    return dict(stage1=first, stage2=second, stages=["prefix", *PHASES, "reclaimed-search"])


def run_preflight(folder: Path) -> None:
    """Measure F02 alternate coverage using only the shared frozen Pass 1 input."""
    name = "F02_50"
    problem = load_instance(DEV / f"{name}.json")
    archive, source_sha, _ = historical_prefix(name, problem)
    old_base = read(PREVIOUS / f"S1-{name}.json")["arms"][ARMS[0]]["hv"]
    prior, caps, _ = prior_info()
    frame, cap = prior[name]["physical_reference"], caps[name]
    evidence = unpack(PREVIOUS / f"S1-{name}-{ARMS[0]}.json.gz")
    original_hits = {
        tuple(r["point"]["ms"]) for r in evidence["admissions"] if r["phase"] == "pass1"
    }

    def run(k: int, peak: bool) -> dict[str, Any]:
        selected = pass1_sources(archive.members, k)
        old_hits = len(original_hits & {archive.members[i].genotype.ms for _, i, _ in selected})
        start = perf_counter()
        polished, info, _ = refine_archive(
            problem,
            archive,
            Random(derive(SEEDS[0], "step4-terminal")),
            lambda: perf_counter() - start,
            4.75,
            dedup_terminal_sources=True,
            pass1_alternatives=k,
            alternate_peak_only=peak,
        )
        return dict(
            options=[k, peak],
            elapsed_s=perf_counter() - start,
            **metrics(view(polished), frame, cap),
            sources=len(selected),
            original_winner_ms=old_hits,
            exact=info["counts"]["exact_checks"],
            stop=info["stop"],
        )

    results = [run(k, peak) for peak in (True, False) for k in (2, 3)]
    eligible = [
        r for r in results if r["hv"] >= old_base - HV_TOL and r["stop"] == "sources_exhausted"
    ]
    choice = min(eligible, key=lambda r: r["elapsed_s"])["options"]
    assert choice == [ALTERNATIVES, ALTERNATE_PEAK_ONLY]
    repeat = run(ALTERNATIVES, ALTERNATE_PEAK_ONLY)
    assert repeat["hv"] == next(r["hv"] for r in results if r["options"] == choice)
    publish(
        folder / "PREFLIGHT.json",
        dict(
            case=name,
            scope="frozen 95% input, Pass 1 only; at most 4.75s of dispatch per configuration",
            source_sha256=source_sha,
            old_pass1_artifact_sha256=sha(PREVIOUS / f"S1-{name}-{ARMS[0]}.json.gz"),
            old_base_hv=old_base,
            selected=choice,
            results=results,
            repeat=repeat,
        ),
    )
    print(json.dumps(results), flush=True)


def main() -> None:
    """Run the frozen stages serially with per-case recovery and final read-back."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--preflight", action="store_true")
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
    assert args.smoke or args.preflight or not git("status", "--porcelain")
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
    folder = HERE / "build/dedup_chain_v2_smoke" if args.smoke else OUT
    folder.mkdir(exist_ok=True, parents=True)
    if args.preflight:
        run_preflight(folder)
        return
    frozen = dict(
        schema=2,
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
        alternatives=ALTERNATIVES,
        alternate_peak_only=ALTERNATE_PEAK_ONLY,
        calibrated_release_s=CORE_RELEASE_S,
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
    if not args.smoke:
        for gate_file in ("QUALITY_GATES.json", "PREFLIGHT.json"):
            assert (folder / gate_file).is_file(), gate_file
        assert read(folder / "QUALITY_GATES.json")["commit"] == head
        assert read(folder / "PREFLIGHT.json")["selected"] == [ALTERNATIVES, ALTERNATE_PEAK_ONLY]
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
    attribution = phase_attribution(folder, stage1, stage2, prior, caps)
    publish(folder / "PHASE_ATTRIBUTION.json", attribution)
    preflight = read(folder / "PREFLIGHT.json")
    report = render(stage1, stage2, gate, outcome, gs4, prior, attribution, preflight)
    assert not re.search(r"\\[()[\]]", report) and report.count("$$") % 2 == 0
    (folder / "TERMINAL_DEDUP_CHAIN_V2_REPORT.md").write_text(report, encoding="utf-8")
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
        preflight=preflight,
        decisions=[
            "T1 weights locked at cap 8 per all three sizes.",
            "T1 one-third; both A7 arms reserve at least 45% of the polish phase.",
            "Fixed-anchor TOL buckets; three farthest distinct MS per bucket, all initially frozen operators.",
            "A suspended Pass 1 retains the operator and unevaluated suffix across A7.",
            "Native binary reused by hash; no server, no default change.",
            "Stage 2 gated by independently audited Stage 1; F08 reclaim requires 95% exact.",
        ],
    )
    qa = folder / "QUALITY_GATES.json"
    if qa.is_file():
        receipt["quality"] = read(qa)
    publish(folder / "TERMINAL_DEDUP_CHAIN_V2_RECEIPT.json", receipt)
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
