"""Serial public-Dev Chain A7 terminal diagnostics and complete-state paired forks."""

from __future__ import annotations

import argparse
import csv
import functools
import importlib
import importlib.util
import json
import os
import pickle
import re
import subprocess
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

from run_order_b_stage_b0 import DEV, HERE, HISTORY, ROOT, path_for, publish, sha

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.curve_union import Frame, local_front
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.run2 import infer
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.terminal_a7_replay import replay_a7
from geo_llm_scheduler.neural_timing.terminal_neural import Expander, neural_terminal
from geo_llm_scheduler.neural_timing.terminal_refine import (
    extend_terminal_refinement,
    refine_archive,
)
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot
from geo_llm_scheduler.utils.numeric import TOL

CASES = ("F04_50", "F04_100", "F02_50", "F03_50", "F08_100", "F08_200", "F06_200", "F05_100")
SEEDS = (31002, 31003)
CPU = 2
BASE = "1d455ed548f1eb5d4e4143a9e3778a63f10b7803"
NATIVE = "3696f993c2d591bdd83efedf7a003b41c9be61821a431da1ec8e20ef0995b281"
OUT = ROOT / "outputs/terminal_chained_a7_20261204"
WEIGHTS = {
    50: (
        ROOT / "outputs/neural_msrl_a48b3fb4eb0f/campaign/gpu5_t1_50_expanded/best_50.pt",
        "da1c65c6cfb9e30378b71dbb17f265cd947f9f2e5c70c4fe8e57c6861802b3f7",
    ),
    100: (
        HISTORY / "deploy/assets/best_100.pt",
        "681db2d9c94fc50470e5c141ba8f55eff5e18dd79821217373dc884597bfc385",
    ),
    200: (
        HISTORY / "deploy/assets/best_200.pt",
        "db604d6e2b6038c177200378abe582d2b9ccbd6ee7554538ef32131c9db5685c",
    ),
}
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TORCH_NUM_THREADS",
)


def git(*args: str) -> str:
    """Read the checked-out code identity without refreshing the index."""
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args], cwd=HERE, text=True
    ).strip()


def prepare(size: int) -> Expander:
    """Load one frozen CPU T1 and preserve cap 8 across all arms and sizes."""
    torch = importlib.import_module("torch")
    device = torch.device("cpu")
    model = TimingPolicy().to(device)
    model.load_state_dict(
        torch.load(WEIGHTS[size][0], map_location=device, weights_only=True)["model"]
    )
    model.eval()
    return functools.partial(infer, model, device=device, cap=8)


def candidate(
    problem: ProblemInstance, row: dict[str, Any], *, historical: bool = False
) -> Candidate:
    """Independently certify one stored physical schedule and recover canonical EST OS if omitted."""
    from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics

    ms = tuple(row["ms"])
    fallback = tuple(i // 2 for i in range(len(ms)))
    g = Genotype(ms, tuple(row.get("os", fallback)))
    schedule = Schedule(tuple(row["starts"]))
    score = evaluate(problem, g, schedule)
    values = (score.flow, score.bill, score.tou, *score.demand)
    stored = (row["flow"], row["bill"], row["tou"], *row["demand"])
    limit = TOL.cost if historical else 0.0
    if not score.feasible or any(abs(a - b) > limit for a, b in zip(values, stored, strict=True)):
        raise AssertionError("Stored terminal point failed independent exact comparison")
    if historical:
        schedule = refresh_diagnostics(problem, g, schedule)
    return Candidate(g, schedule, score, row["origin"])


def metrics(
    points: Sequence[tuple[float, float]], common: dict[str, Any], cap: float
) -> dict[str, Any]:
    """Project to the frozen Dev30 reference frame and read the common 1.05 Flow cap."""
    ideal, span = common["ideal"], common["span"]
    projected = [
        ((flow - ideal[0]) / span[0], (bill - ideal[1]) / span[1]) for flow, bill in points
    ]
    reference = tuple(common["reference"])
    in_frame = [p for p in projected if p[0] <= reference[0] and p[1] <= reference[1]]
    return dict(
        hv=hypervolume(in_frame, reference),
        tight_bill=min((bill for flow, bill in points if flow <= cap + TOL.time), default=None),
        archive_points=len(points),
    )


def view(archive: Archive) -> list[tuple[float, float]]:
    """Return raw objectives from the committed archive."""
    return [c.evaluation.objectives for c in archive.members]


def historical_prefix(case: str, problem: ProblemInstance) -> tuple[Archive, str, dict[str, Any]]:
    """Read the audited public v2 archive at the historical 95% boundary."""
    result = path_for(case, "v2")
    proof = json.loads(result.with_name("audit.json").read_bytes())
    digest = sha(result)
    assert digest == proof["result_sha256"] and proof["input_sha256"] == sha(DEV / f"{case}.json")
    spec = importlib.util.spec_from_file_location(
        "historical_terminal_json", HISTORY / "bounded_json.py"
    )
    assert spec is not None and spec.loader is not None
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    before = reader.fields(result, ("terminal",))["terminal"]["before"]
    archive = Archive()
    archive.members = [candidate(problem, row, historical=True) for row in before["archive"]]
    archive.attempts = before["archive_attempts"]
    archive.insertions = before["archive_insertions"]
    archive.peak_size = len(archive.members)
    return archive, digest, before


def a7_slice(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    """View Pass 2 rows in their committed evaluation order."""
    return [call for call in ledger["calls"] if call.get("phase") == "pass2"]


def timing(ledger: dict[str, Any]) -> dict[str, Any]:
    """Summarize exposed chain stages independently of whether work was admitted."""
    calls = a7_slice(ledger)
    raw = sum(c["raw_moves"] for c in calls)
    scores = sum(c["proxy_scored"] for c in calls)
    return dict(
        entered=ledger["pass2_entered"],
        skip_reason=ledger["pass2_skip_reason"],
        start=ledger["pass2_start_s"],
        deadline=ledger["pass2_deadline_s"],
        elapsed=ledger["pass2_elapsed_s"],
        overrun=ledger["pass2_overrun_s"],
        pass1_overrun=ledger["pass1_overrun_s"],
        remaining=ledger["reclaim_budget_left_s"],
        steps=len(calls),
        accepted=sum(c["next_winner"] is not None for c in calls),
        raw=raw,
        proxy_scores=scores,
        modes={m: sum(c["mode"] == m for c in calls) for m in {c["mode"] for c in calls}},
        stages_s=ledger["pass2_work_s"],
        median_step_s=median_or_none(c["finished_s"] - c["started_s"] for c in calls),
    )


def median_or_none(values: Any) -> float | None:
    """Preserve missing step timing when no opportunity existed."""
    from statistics import median

    xs = list(values)
    return median(xs) if xs else None


def audit_members(problem: ProblemInstance, archive: Archive) -> int:
    """Check all committed output schedules through the independent evaluator."""
    for point in archive.members:
        assert evaluate(problem, point.genotype, point.schedule) == point.evaluation
    return len(archive.members)


def stage_a(
    case: str, problem: ProblemInstance, frame: dict[str, Any], cap: float
) -> dict[str, Any]:
    """Run one shared Pass 1, then spend only the remaining historical tail in the chained arm."""
    base, digest, before = historical_prefix(case, problem)
    budget = {50: 30.0, 100: 60.0, 200: 120.0}[len(problem.jobs)]
    assert before["cutoff_s"] == budget * 19
    began = perf_counter()
    pass1, ledger, history = refine_archive(
        problem,
        base,
        Random(derive(SEEDS[0], "step4-terminal")),
        lambda: perf_counter() - began,
        budget,
    )
    at = perf_counter() - began
    chain_audit = deepcopy(ledger)
    branch_start = perf_counter()
    final, updates, checks = extend_terminal_refinement(
        problem, pass1, lambda: at + (perf_counter() - branch_start), budget, chain_audit
    )
    recovered, n = replay_a7(problem, pass1, chain_audit, updates)
    assert (
        recovered.members == final.members and recovered.attempts == final.attempts and n == checks
    )
    return dict(
        stage="A",
        case=case,
        seed=SEEDS[0],
        budget=budget,
        historical_sha256=digest,
        prefix_cutoff=before["cutoff_s"],
        cap_flow=cap,
        prefix=metrics(view(base), frame, cap),
        arm0=metrics(view(pass1), frame, cap),
        arm1=metrics(view(final), frame, cap),
        a7=timing(chain_audit),
        pass1_wall=at,
        audited_final_points=audit_members(problem, pass1) + audit_members(problem, final),
        replayed_exact=n,
        pass1_updates=history,
        pass2_updates=updates,
        ledger=chain_audit,
    )


def spatial_args(size: int) -> dict[str, Any]:
    """Replicate the public v2-Fast spatial path with the approved locked T1."""
    return dict(
        est_only=True,
        optimize_est=True,
        terminal_polish=True,
        reclaim_tail=True,
        protect_macro_parent_slots=True,
        macro_selector=StateTrigger(),
        retain_proposal_trace=False,
        terminal_pass=functools.partial(neural_terminal, prepare=functools.partial(prepare, size)),
    )


def persist_snapshot(path: Path, snap: SearchSnapshot) -> str:
    """Atomically publish this process's immutable prefix for local resumption."""
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        pickle.dump(snap, stream, protocol=5)
    temp.replace(path)
    digest = sha(path)
    publish(path.with_suffix(".sha.json"), {"sha256": digest})
    return digest


def stage_b(
    case: str,
    seed: int,
    problem: ProblemInstance,
    frame: dict[str, Any],
    cap: float,
    folder: Path,
    budget: float,
) -> dict[str, Any]:
    """Run one shared spatial/T1/Pass-1 prefix and independently restore it for both arms."""
    options = spatial_args(len(problem.jobs))
    snapshot_path = folder / f"{case}-{seed}.prefix.pkl"
    proof = snapshot_path.with_suffix(".sha.json")
    if proof.is_file():
        digest = json.loads(proof.read_bytes())["sha256"]
        assert sha(snapshot_path) == digest
        with snapshot_path.open("rb") as stream:
            snap = pickle.load(stream)
    else:
        prefix = search_spatial(problem, seed, budget, capture_post_pass1=True, **options)
        snap = prefix["upper_v2_snapshot"]
        assert snap is not None and snap.stage == "post-pass1" and snap.terminal
        digest = persist_snapshot(snapshot_path, snap)
    assert snap.terminal and snap.tail_deadline == budget
    at = snap.elapsed
    scaled = Frame.fit(local_front(view(snap.archive)))
    local = dict(ideal=scaled.low, span=scaled.span, reference=scaled.reference)
    out = {}
    for active in (False, True) if seed == SEEDS[0] else (True, False):
        raw = search_spatial(
            problem, seed, budget, resume=snap, reclaim_chained_a7=active, **options
        )
        terminal = raw["terminal"]
        sequence = raw["history"]
        assert all(row["elapsed_s"] < budget for row in sequence)
        assert sequence[: len(snap.history)] == snap.history
        terminal_exact = terminal["exact"] - snap.terminal["exact"]
        pass2_ledger = terminal["polish"]
        updates = [
            row
            for row in sequence[len(snap.history) :]
            if row["exact"] <= snap.exact + terminal_exact
        ]
        actual = [candidate(problem, row) for row in raw["archive"]]
        post_terminal = [candidate(problem, row) for row in terminal["after"]["archive"]]
        chained = timing(pass2_ledger) if active else None
        if active:
            recovered, n = replay_a7(problem, snap.archive, pass2_ledger, updates)
            assert [(c.genotype, c.evaluation, c.schedule.starts) for c in recovered.members] == [
                (c.genotype, c.evaluation, c.schedule.starts) for c in post_terminal
            ]
            assert n == terminal_exact
        else:
            assert terminal_exact == 0 and not updates
            n = 0
        final = metrics([c.evaluation.objectives for c in actual], local, cap)
        after = metrics([c.evaluation.objectives for c in post_terminal], local, cap)
        historic_hv = metrics([c.evaluation.objectives for c in actual], frame, cap)["hv"]
        out[f"arm{int(active)}"] = dict(
            **final,
            historic_hv=historic_hv,
            after_terminal=after,
            reclaim_hv=final["hv"] - after["hv"],
            reclaim_exact=terminal.get("reclaimed_exact", 0),
            audit_points=len(actual) + len(post_terminal),
            replayed_exact=n,
            a7=chained,
            updates=updates,
            pass2_calls=a7_slice(pass2_ledger),
            archive=raw["archive"],
            reclaim_start=terminal.get("reclaimed_start_s"),
            elapsed=raw["elapsed_s"],
            total_exact=raw["exact_scoring_count"],
        )
    return dict(
        stage="B",
        case=case,
        seed=seed,
        budget=budget,
        cap_flow=cap,
        prefix_sha256=digest,
        pass1_completed_s=at,
        shared_frame=local,
        prefix=metrics(view(snap.archive), local, cap),
        **out,
    )


def fmt(value: float | None, digits: int = 6) -> str:
    """Render unavailable tight Flow values as NA."""
    return "NA" if value is None else f"{value:.{digits}f}"


def report(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> str:
    """Report offline mechanics and paired end-to-end effects separately."""
    lines = [
        "# 线 1 末段双模式链式 A7 V2",
        "",
        "公开 Dev，逻辑核 2，单线程。1.05 倍 Flow 档沿用历史 Dev30 固定物理上限，"
        "只用于分析。两阶段都从同一 Pass 1 结果分叉。",
        "",
        "## 阶段 A · 真实尾预算离线诊断",
        "",
        "逐例使用历史 v2 的 95% 验证档案，恢复后用 30/60/120 秒运行 Pass 1 和机会型 Pass 2。"
        "HV 使用冻结 Dev30 物理参考框。正体积参考矩形之外的点贡献为 0。",
        "",
        "| 例 | 秒 | Pass 2 调用 / exact | Pass 2 秒 | 平均每步 ms | HV 变化 | 1.05 倍账单 Pass 1 → +链 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows_a:
        a, b = row["arm0"], row["arm1"]
        chain = row["a7"]
        lines.append(
            f"| {row['case']} | {row['budget']:.0f} | {chain['steps']} / {row['replayed_exact']} "
            f"| {chain['elapsed']:.3f} | {fmt(1000 * chain['elapsed'] / chain['steps'] if chain['steps'] else None, 3)} "
            f"| {b['hv'] - a['hv']:+.6f} | {fmt(a['tight_bill'])} → {fmt(b['tight_bill'])} |"
        )
    lines.extend(
        [
            "",
            "## 阶段 B · 60/120/240 秒总预算开发筛选",
            "",
            "共享 95% 空间搜索、锁定 T1 和 Pass 1。Arm 0 直接回收，Arm 1 先用至多一半余时启动链，"
            "再回收。主 HV 框由该对子共同 Pass 1 前沿固定，原 Dev30 框读数另存。"
            "两种子交换后缀执行顺序。快照序列化和独立审计在计时外。",
            "",
            "| 例 | 种子 | 总秒 | Pass 2 进入 / 调用 | Pass 2 秒 / 越界 | 终态 HV 0 → 1 |"
            " 1.05 倍账单 0 → 1 | 回收 HV 0 → 1 |",
            "|---|---:|---:|---|---|---|---|---|",
        ]
    )
    for row in rows_b:
        a, b = row["arm0"], row["arm1"]
        chain = b["a7"]
        lines.append(
            f"| {row['case']} | {row['seed']} | {row['budget']:.0f} "
            f"| {chain['entered']} / {chain['steps']} "
            f"| {chain['elapsed']:.3f} / {chain['overrun']:.3f} "
            f"| {fmt(a['hv'])} → {fmt(b['hv'])} "
            f"| {fmt(a['tight_bill'])} → {fmt(b['tight_bill'])} "
            f"| {fmt(a['reclaim_hv'])} → {fmt(b['reclaim_hv'])} |"
        )
    delta = [r["arm1"]["hv"] - r["arm0"]["hv"] for r in rows_b]
    wins = sum(d > 1e-9 for d in delta)
    losses = sum(d < -1e-9 for d in delta)
    entered = sum(r["arm1"]["a7"]["entered"] for r in rows_b)
    exposed = sum(r["arm1"]["a7"]["steps"] > 0 for r in rows_b)
    lines.extend(
        [
            "",
            f"- 阶段 B 共 {len(rows_b)} 对。Pass 2 进入 {entered} 对，完成至少一次提议调用 {exposed} 对。"
            f"终态 HV 胜/平/负 {wins}/{len(delta) - wins - losses}/{losses}。",
            "- 真实同步调用跨子截止点的时间单列，截止后的 exact 只记账，提交不计入结果。",
            "- 等墙钟差包含 Pass 2 后减少的回收时间。阶段 A 只用于定位链式 A7 的独立收益。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run the frozen matrix with per-pair restart and output hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    folder = HERE / "build/terminal_a7_smoke" if args.smoke else OUT
    folder.mkdir(parents=True, exist_ok=True)
    psutil = importlib.import_module("psutil")
    process = psutil.Process()
    process.cpu_affinity([CPU])
    assert process.cpu_affinity() == [CPU] and all(os.environ.get(k) == "1" for k in THREADS)
    torch = importlib.import_module("torch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    mod = importlib.import_module("_neural_timing")
    assert mod.__file__ is not None
    native = Path(mod.__file__).resolve()
    assert native.is_relative_to(HERE / "build/terminal_a7_native") and sha(native) == NATIVE
    for path, digest in WEIGHTS.values():
        assert sha(path) == digest
    head = git("rev-parse", "HEAD")
    assert git("merge-base", head, BASE) == BASE
    assert args.smoke or not git("status", "--porcelain")
    qa = folder / "QUALITY_GATES.json"
    checks = {} if args.smoke else json.loads(qa.read_bytes())
    assert args.smoke or checks["commit"] == head
    historical = json.loads((HISTORY / "DEV30_RESULTS.json").read_bytes())["cases"]
    with (HISTORY / "DEV30_FLOW_CAPS.csv").open(encoding="utf-8-sig", newline="") as stream:
        bounds = {
            r["case"]: float(r["cap_s"])
            for r in csv.DictReader(stream)
            if r["case"] in CASES and r["arm"] == "v2" and float(r["ratio"]) == 1.05
        }
    meta = dict(
        commit=head,
        base=BASE,
        affinity=[CPU],
        threads=dict.fromkeys(THREADS, 1),
        t1={str(n): dict(sha256=digest, cap=8) for n, (_, digest) in WEIGHTS.items()},
        native_sha256=NATIVE,
        caps_sha256=sha(HISTORY / "DEV30_FLOW_CAPS.csv"),
        reference_sha256=sha(HISTORY / "DEV30_RESULTS.json"),
        public_inputs={case: sha(DEV / f"{case}.json") for case in CASES},
    )
    identity = folder / "RUN_IDENTITY.json"
    if identity.is_file():
        assert json.loads(identity.read_bytes()) == meta
    else:
        publish(identity, meta)
    names = CASES[:1] if args.smoke else CASES
    rows_a = []
    rows_b = []
    for case in names:
        dest = folder / f"A-{case}.json"
        if not dest.is_file():
            print(f"START A {case}", flush=True)
            problem = load_instance(DEV / f"{case}.json")
            publish(
                dest, stage_a(case, problem, historical[case]["physical_reference"], bounds[case])
            )
        row = json.loads(dest.read_bytes())
        rows_a.append(row)
        print(f"DONE A {case} {row['a7']['steps']} steps", flush=True)
    for case in names:
        problem = load_instance(DEV / f"{case}.json")
        budget = 6.0 if args.smoke else {50: 60.0, 100: 120.0, 200: 240.0}[len(problem.jobs)]
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            dest = folder / f"B-{case}-{seed}.json"
            if not dest.is_file():
                print(f"START B {case} {seed} {budget:.0f}s", flush=True)
                publish(
                    dest,
                    stage_b(
                        case,
                        seed,
                        problem,
                        historical[case]["physical_reference"],
                        bounds[case],
                        folder,
                        budget,
                    ),
                )
            row = json.loads(dest.read_bytes())
            rows_b.append(row)
            print(f"DONE B {case} {seed} {row['arm1']['a7']['steps']} steps", flush=True)
    if args.smoke:
        return
    assert len(rows_a) == 8 and len(rows_b) == 16
    md = report(rows_a, rows_b)
    assert not re.search(r"\\[()[\]]", md) and md.count("$$") % 2 == 0
    (folder / "STAGE_LINE1_REPORT.md").write_text(md, encoding="utf-8")
    receipt = dict(
        **meta,
        quality=checks,
        stage_A_pairs=len(rows_a),
        stage_B_pairs=len(rows_b),
        independent_final_checks=sum(r["audited_final_points"] for r in rows_a)
        + sum(r[arm]["audit_points"] for r in rows_b for arm in ("arm0", "arm1")),
        independent_row_replays=sum(r["replayed_exact"] for r in rows_a)
        + sum(r[arm]["replayed_exact"] for r in rows_b for arm in ("arm0", "arm1")),
        wall_overruns={
            "A": [r["case"] for r in rows_a if r["a7"]["overrun"] > 0],
            "B": [[r["case"], r["seed"]] for r in rows_b if r["arm1"]["a7"]["overrun"] > 0],
        },
        max_exact_abs_error=0.0,
        worktree_clean=not git("status", "--porcelain"),
    )
    publish(folder / "STAGE_LINE1_RECEIPT.json", receipt)
    manifest = folder / "SHA256SUMS"
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p != manifest]
    manifest.write_text("".join(f"{sha(p)}  {p.name}\n" for p in files), encoding="utf-8")
    assert all(
        sha(folder / name) == digest
        for digest, name in (
            line.split("  ", 1) for line in manifest.read_text(encoding="utf-8").splitlines()
        )
    )
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
