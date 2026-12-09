"""Run the frozen local Order A V2.4 diagnostic on eight public Dev families."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]
import torch

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, local_front
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.order_a import MODES, OrderAActor, OrderAMode
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.second_est import EST2_EPS, SecondEST, SecondESTMode
from geo_llm_scheduler.neural_timing.spatial_search import OrderABoundary, search_spatial

ROOT = Path(__file__).resolve().parents[1]
BASE = "3d3f00d4da9a218b79da6d38c7c76d4a0f068f14"
CASES = ("F03_50", "F04_50", "F08_50", "F02_100", "F05_100", "F10_100", "F01_200", "F06_200")
SIZES = (50, 100, 200)
A1_BUDGET = {50: 10, 100: 15, 200: 20}
A2_BUDGET = {50: 12, 100: 20, 200: 30}
A1_MODES: tuple[SecondESTMode, ...] = ("off", "archive", "tight_lib")
SEEDS = (31002, 31003)
PHASE2_CASES = ("F04_50", "F05_100", "F06_200")
PHASE2_FRACTIONS = (0.5, 0.8)
BLOCK = 256
FEATURE_NAMES = ("n_regions", "spec_frac", "tou_pv_contrast", "mean_idle_kw", "mean_demand_rate")
Run = dict[str, Any]
Branch = Callable[[OrderABoundary, random.Random, random.Random, OrderAActor], SecondESTMode]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _size(case: str) -> int:
    return int(case.split("_")[-1])


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, text: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _write(path: Path, value: Any) -> None:
    _atomic(
        path, json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )


def _digest(value: Any) -> str:
    return sha256(repr(value).encode()).hexdigest()


def _frame(row: dict[str, Any]) -> Frame:
    low, span = row["low"], row["span"]
    return Frame(
        tuple(low),  # type: ignore[arg-type]
        (max(span[0], 0.01 * max(1.0, abs(low[0]))), max(span[1], 0.01 * max(1.0, abs(low[1])))),
        tuple(row["reference"]),  # type: ignore[arg-type]
    )


def _hv(frame: Frame, front: Sequence[Point]) -> float:
    rx, y_edge = frame.reference
    area = 0.0
    for point in front:
        x, y = frame.project(point)
        if x < rx and y < y_edge:
            area += (rx - x) * (y_edge - y)
            y_edge = y
    return area


def _bill(front: Sequence[Point], cap: float) -> float | None:
    return min((b for f, b in front if f <= cap), default=None)


def _audit(problem: ProblemInstance, rows: Sequence[Run]) -> int:
    canonical = tuple(o // 2 for o in range(problem.operation_count))
    for r in rows:
        gt = Genotype(tuple(r["ms"]), tuple(r.get("os", canonical)))
        result = evaluate(problem, gt, Schedule(tuple(r["starts"])))
        if (
            not result.feasible
            or result.objectives != (r["flow"], r["bill"])
            or result.tou != r["tou"]
            or result.demand != tuple(r["demand"])
        ):
            raise AssertionError("Exported archive row failed independent exact re-score")
    return len(rows)


def _mode_for(mode: OrderAMode, shared: SecondESTMode) -> SecondESTMode:
    return "lib" if mode in ("M0_lib", "M2_cheap") else shared


def _run(
    problem: ProblemInstance,
    seed: int,
    seconds: float,
    mode: OrderAMode,
    second: SecondESTMode,
    frame: Frame | None = None,
    *,
    steps: int | None = None,
    branch: Branch | None = None,
    collect_ms: list[MS] | None = None,
) -> Run:
    actor = OrderAActor(seed, mode)
    online_ms = completed_draws = 0
    timeline: list[tuple[int, int, float, tuple[Point, ...]]] = []
    initial_seen = False

    def boundary(
        view: OrderABoundary, rng: random.Random, macro_rng: random.Random
    ) -> SecondESTMode:
        nonlocal initial_seen
        actor.pre_frame = view.frame
        if not initial_seen:
            timeline.append((0, 0, perf_counter() - started, tuple(view.front)))
            initial_seen = True
        return second if branch is None else branch(view, rng, macro_rng, actor)

    def observe(row: Run, front: list[Point]) -> None:
        nonlocal online_ms, completed_draws
        actor.observe(row, front)
        completed_draws += 1
        if row["outcome"] in ("retained", "rejected"):
            online_ms += 1
            if collect_ms is not None:
                collect_ms.append(row["order_a_child_ms"])
            if row.get("front_changed") or not timeline:
                timeline.append((online_ms, completed_draws, row["elapsed_s"], tuple(front)))

    started = perf_counter()
    result = search_spatial(
        problem,
        seed,
        seconds,
        est_only=True,
        optimize_est=True,
        max_proposals=steps,
        spatial_proposer=actor,
        on_proposal=observe,
        order_a_boundary=boundary,
        second_est_mode=second,
        certified_by_ms={},
        protect_macro_parent_slots=True,
        defer_archive_diagnostics=True,
        compact_seen=True,
        retain_proposal_trace=False,
        started_at=started,
    )
    wall_s = perf_counter() - started
    archive = result["archive"]
    if not archive or result["state"] != "complete":
        raise AssertionError("Order A has no feasible starting archive")
    if collect_ms is not None:
        collect_ms[:0] = [tuple(item["ms"]) for item in result["initialization"]]
    if result["counts"]["distinct_ms_evaluated"] - len(result["initialization"]) != online_ms:
        raise AssertionError("Online distinct-MS telemetry differs from the committed counter")
    if completed_draws != result["counts"].get("proposal_draws", 0) - int(
        bool(result["proposal_trace"]) and result["proposal_trace"][-1]["outcome"] == "unfinished"
    ):
        raise AssertionError("Completed draw telemetry disagrees with the transaction log")
    frame = frame or _frame(result["initial_frame"])
    front = local_front([(r["flow"], r["bill"]) for r in archive])
    if timeline and timeline[-1][3] != front:
        raise AssertionError("Committed online front differs from terminal front")
    if not timeline:
        raise AssertionError("Order A budget ended before any online draw")
    return dict(
        mode=mode,
        second=second,
        seed=seed,
        nominal_s=seconds,
        wall_s=wall_s,
        completed_draws=completed_draws,
        online_ms=online_ms,
        hv=_hv(frame, front),
        bill=_bill(front, 1.05 * frame.low[0]),
        init_sha=_digest(result["initialization"]),
        initial_frame=result["initial_frame"],
        exact_count=result["counts"].get("python_exact_checks", 0),
        audit_exact=_audit(problem, archive),
        front=front,
        archive=archive,
        timeline=timeline,
        counters=result["counts"],
        initialization_s=result["initialization_s"],
        last_improvement_s=timeline[-1][2] if len(timeline) > 1 else None,
        macro_attempt_rate=result["action_families"].get("macro", {}).get("draws", 0)
        / max(1, result["counts"].get("proposal_draws", 0)),
        descent_share=actor.telemetry["descent_draws"] / max(1, completed_draws),
        mode_telemetry=dict(actor.telemetry),
        constructor_ms=actor.constructor_ms,
        post_descent_macro_intervals=actor.macro_intervals,
    )


def _calibration(problem: ProblemInstance) -> tuple[Run, tuple[float, float], int, dict[str, int]]:
    skeletons: list[MS] = []
    baseline = _run(problem, SEEDS[0], 1800.0, "M0_base", "off", steps=96, collect_ms=skeletons)
    engine = BatchEngine(problem)
    flow = bill = 0.0
    origins: dict[str, int] = {}
    for ms in dict.fromkeys(skeletons):
        second = SecondEST.extract(engine.build_witnesses(ms))
        if second is None:
            continue
        exact = second.certify(engine, replay=True)
        flow = max(flow, abs(exact.evaluation.flow - second.objectives[0]))
        bill = max(bill, abs(exact.evaluation.bill - second.objectives[1]))
        origins[second.origin] = origins.get(second.origin, 0) + 1
    return baseline, (flow, bill), sum(origins.values()), origins


def _annotate_panel(arms: Sequence[Run], frame: Frame) -> None:
    prefix = min(row["online_ms"] for row in arms)
    if len({row["init_sha"] for row in arms}) != 1:
        raise AssertionError("Paired arms did not share first-EST initialization")
    for row in arms:
        row["prefix_ms"] = prefix
        row["hv_at_prefix"] = _hv(
            frame, next(ev[3] for ev in reversed(row["timeline"]) if ev[0] <= prefix)
        )
        row["stage_hv"] = {
            str(fraction): _hv(
                frame,
                next(
                    (
                        ev[3]
                        for ev in reversed(row["timeline"])
                        if ev[2] <= fraction * row["nominal_s"]
                    ),
                    (),
                ),
            )
            for fraction in (0.25, 0.5, 0.75, 1.0)
        }


def _a1_gate(panel: dict[str, dict[str, Run]], arm: SecondESTMode) -> Run:
    size_rows: dict[str, Run] = {}
    deltas = []
    for size in SIZES:
        ratios = []
        bills = []
        lost = 0
        for case in CASES:
            if _size(case) != size:
                continue
            control, current = panel[case]["off"], panel[case][arm]
            if not control["online_ms"]:
                raise AssertionError("Baseline performed no online distinct-MS evaluations")
            ratios.append(current["online_ms"] / control["online_ms"])
            a, b = control["bill"], current["bill"]
            if a is not None and b is None:
                lost += 1
            elif a is None:
                bills.append(-math.inf if b is not None else 0.0)
            else:
                bills.append(b - a)
            deltas.append(current["hv"] - control["hv"])
        med = statistics.median(bills) if bills else None
        size_rows[str(size)] = dict(
            ratio=statistics.median(ratios),
            bill_delta="-inf" if med == -math.inf else med,
            lost=lost,
            tight_pass=not lost and med is not None and med <= 0,
        )
    gain = statistics.mean(deltas)
    accepted = gain >= 0 and all(r["ratio"] >= 0.92 and r["tight_pass"] for r in size_rows.values())
    return dict(passed=accepted, hv_delta=gain, size=size_rows)


def _features(p: ProblemInstance) -> list[float]:
    # Weight regions equally. Tariff contrast is the mean within-region normalized spread.
    contrasts = []
    for region in p.regions:
        high = max(t.price for t in region.tariffs)
        low = min(t.price for t in region.tariffs)
        contrasts.append((high - low) / max(abs(high), 1e-9))
    return [
        float(len(p.regions)),
        statistics.mean(len(m.phases) == 1 for m in p.instances),
        statistics.mean(contrasts),
        statistics.mean(m.idle_kw for m in p.instances),
        statistics.mean(r.demand_rate for r in p.regions),
    ]


def _drop_max(deltas: Sequence[float]) -> float:
    return statistics.mean(sorted(deltas)[:-1])


def _first_gate(panel: Run, features: dict[str, list[float]]) -> Run:
    discovery, test = (str(s) for s in SEEDS)

    def value(seed: str, case: str, mode: OrderAMode) -> float:
        return float(panel[case][seed][mode]["hv"])

    def best(seed: str, cases: Sequence[str]) -> OrderAMode:
        return max(MODES, key=lambda m: statistics.mean(value(seed, c, m) for c in cases))

    winners = {c: best(discovery, (c,)) for c in CASES}
    base, hindsight = best(discovery, CASES), best(test, CASES)
    x = {c: value(test, c, winners[c]) - value(test, c, base) for c in CASES}
    oof: dict[str, Run] = {}
    for case in CASES:
        train = [c for c in CASES if c != case]
        X = np.asarray([features[c] for c in train])
        mean, sigma = X.mean(axis=0), X.std(axis=0)
        sigma[sigma == 0] = 1.0
        target = (np.asarray(features[case]) - mean) / sigma
        distances = np.sum(((X - mean) / sigma - target) ** 2, axis=1)
        neighbor = train[int(np.argmin(distances))]
        prediction, comparator = winners[neighbor], best(discovery, train)
        oof[case] = dict(
            nearest=neighbor,
            mode=prediction,
            baseline=comparator,
            gain=value(test, case, prediction) - value(test, case, comparator),
            correct=prediction == best(test, (case,)),
        )
    xs, dropped = statistics.mean(x.values()), _drop_max(list(x.values()))
    nonnegative = sum(d >= 0 for d in x.values())
    loo = statistics.mean(r["gain"] for r in oof.values())
    return dict(
        pass_second=xs >= 0.012 and dropped > 0 and nonnegative >= 5 and loo > 0,
        baseline=base,
        test_hindsight=hindsight,
        winners=winners,
        paired=x,
        xseed=xs,
        drop1=dropped,
        nonnegative=nonnegative,
        lofo=loo,
        oof=oof,
        lofo_accuracy=statistics.mean(r["correct"] for r in oof.values()),
        against_hindsight=statistics.mean(
            value(test, c, winners[c]) - value(test, c, hindsight) for c in CASES
        ),
    )


def _fingerprint(
    view: OrderABoundary, actor: OrderAActor, rng: random.Random, macro_rng: random.Random
) -> str:
    return _digest(
        (
            tuple(view.archive),
            view.members,
            tuple(sorted(view.seen)),
            view.frame,
            view.draws,
            list(actor.recent),
            actor.total_macro,
            list(actor.observations),
            actor.descent,
            rng.getstate(),
            macro_rng.getstate(),
            actor.mode_rng.getstate(),
            actor.recombine.rng.getstate(),
        )
    )


def _stage_two(
    problems: dict[str, ProblemInstance],
    frames: dict[str, Frame],
    panel: Run,
    base: OrderAMode,
    shared: SecondESTMode,
    out: Path,
) -> Run:
    rows: list[Run] = []
    for case in PHASE2_CASES:
        n = panel[case][str(SEEDS[1])][base]["completed_draws"]
        for fraction in PHASE2_FRACTIONS:
            prefix = max(1, int(n * fraction))
            fingerprints: set[str] = set()

            def sample(mode: OrderAMode, future: str) -> float:
                def branch(
                    view: OrderABoundary,
                    rng: random.Random,
                    macro_rng: random.Random,
                    actor: OrderAActor,
                ) -> SecondESTMode:
                    draw = view.draws
                    if draw in (prefix, prefix + BLOCK):
                        tag = "pulse" if draw == prefix else "suffix"
                        if draw == prefix:
                            fingerprints.add(_fingerprint(view, actor, rng, macro_rng))
                            if len(fingerprints) != 1:
                                raise AssertionError("Order A common-prefix state mismatch")
                            if mode != base:
                                actor.switch(mode)
                        else:
                            actor.switch(base)
                        key = derive(SEEDS[1], "order-a-future", case, prefix, future, tag)
                        rng.seed(derive(key, "proposal"))
                        macro_rng.seed(derive(key, "macro"))
                        actor.rekey(key)
                    return _mode_for(actor.search_mode, shared)

                r = _run(
                    problems[case],
                    SEEDS[1],
                    3600.0,
                    base,
                    _mode_for(base, shared),
                    frames[case],
                    steps=prefix + 2 * BLOCK,
                    branch=branch,
                )
                if r["completed_draws"] != prefix + 2 * BLOCK:
                    raise AssertionError("Incomplete fixed-draw switch comparison")
                return float(r["hv"])

            sampled = {m: sample(m, "A") for m in MODES}
            winner = max(MODES, key=lambda m: sampled[m])
            control = sample(base, "B")
            tested = sample(winner, "B") if winner != base else control
            rows.append(
                dict(
                    case=case,
                    fraction=fraction,
                    prefix=prefix,
                    fingerprint=next(iter(fingerprints)),
                    discovery=sampled,
                    winner=winner,
                    B_control=control,
                    B_selected=tested,
                    B_delta=tested - control,
                )
            )
            _write(out / "stage2_progress.json", rows)
            print(
                f"{_now()} A2.2 {case} {fraction:.0%} {winner} {tested - control:+.6f}", flush=True
            )
    grouped = [
        statistics.mean(float(r["B_delta"]) for r in rows if r["case"] == c) for c in PHASE2_CASES
    ]
    avg, drop = statistics.mean(grouped), _drop_max(grouped)
    return dict(ran=True, go=avg > 0 and drop > 0, mean=avg, drop1=drop, rows=rows)


def _report(result: Run) -> str:
    a1, a2 = result["a1"], result["a2"]
    verdict = result["verdict"]
    g = result["gate"]
    lines = [
        "# 顺序 A V2.4｜本地公开 Dev 实测",
        "",
        f"- 裁决 **{verdict}**",
        f"- 源码提交 `{result['commit']}`",
        f"- 起止时间 {result['started']} 至 {result['finished']}",
        f"- CPU 逻辑核 {result['cpu']}。所有臂包含初始化，原生模块以回执 SHA256 标识。",
        "- 在线第二点采用全认证。固定提议流误差仅用于面板审计，线上跳评次数为 0。",
        "",
        "## A1｜工程核验和验收",
        "",
        f"固定流第二点数 {sum(r['rows'] for r in result['calibration'].values())}。"
        f"逐位终态独立 exact 对拍 {result['total_archive_audits']} 次。",
        "",
        "| 臂 | 平均等墙钟 HV 差 | 50/100/200 吞吐倍率中位 | 紧档账单差中位 | 验收 |",
        "|---|---:|---|---|---|",
    ]
    for mode, row in result["a1_gate"].items():
        ratios = " / ".join(f"{r['ratio']:.4f}" for r in row["size"].values())
        bills = " / ".join(str(r["bill_delta"]) for r in row["size"].values())
        lines.append(f"| {mode} | {row['hv_delta']:+.6f} | {ratios} | {bills} | {row['passed']} |")
    lines.extend(
        [
            "",
            f"A1 选择 `{result['a1_choice']}`。A2 公共外档层 `{result['a2_shared']}`。",
            "",
            "| 实例 | E0 HV | E1 HV | E2 HV | E0/E1/E2 紧档账单 | E0/E1/E2 在线 MS |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for case, arms in a1.items():
        arm_rows = [arms[m] for m in A1_MODES]
        hv = " | ".join(f"{r['hv']:.6f}" for r in arm_rows)
        bills = " / ".join("-" if r["bill"] is None else f"{r['bill']:.6f}" for r in arm_rows)
        ms = " / ".join(str(r["online_ms"]) for r in arm_rows)
        lines.append(f"| {case} | {hv} | {bills} | {ms} |")
    lines.extend(
        [
            "",
            "## A2｜固定模式和跨种子第一关",
            "",
            f"- 31002 冻结固定策略 `{g['baseline']}`。31003 事后固定赢家 `{g['test_hindsight']}`。",
            f"- Cross-Seed Oracle {g['xseed']:+.6f}，门槛 ≥ +0.012。",
            f"- 去最大贡献家族 {g['drop1']:+.6f}，门槛 > 0。",
            f"- 跨种子非负 {g['nonnegative']}/8，门槛 ≥ 5/8。",
            f"- 跨家族跨种子 LOFO {g['lofo']:+.6f}，门槛 > 0。准确率 {g['lofo_accuracy']:.1%}。",
            f"- 对 31003 事后最强固定模式 {g['against_hindsight']:+.6f}，仅描述。",
            "",
            "| 实例 | 种子 | " + " | ".join(MODES) + " |",
            "|---|---|---:" + "|---:" * (len(MODES) - 1) + "|",
        ]
    )
    for case, seeds in a2.items():
        for seed, arms in seeds.items():
            hv = " | ".join(f"{arms[m]['hv']:.6f}" for m in MODES)
            lines.append(f"| {case} | {seed} | {hv} |")
    for a, b in (("M0_lib", "M0_base"), ("M2_cheap", "M0_lib"), ("M3_k10", "M3_k0")):
        paired = [a2[c][str(s)][a]["hv"] - a2[c][str(s)][b]["hv"] for c in CASES for s in SEEDS]
        lines.append(f"\n- `{a} − {b}` 等墙钟 HV 均值 {statistics.mean(paired):+.6f}。")
    lines.append(
        "- M0_lib 对 M0_base 衡量第二点入亲本库的反馈。"
        if result["a2_shared"] == "archive"
        else "- M0_lib 对 M0_base 衡量第二点投外档加进亲本库的整包效果。"
    )
    lines.append("- M2_cheap 对 M0_lib 比较廉价亲本偏向与微算子权重的组合。")
    lines.extend(
        [
            "",
            "### 重组构造耗时",
            "",
            "| 规模 | 冷热与分支 | 构造次数 | 中位 ms | p95 ms |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for size in SIZES:
        groups: dict[str, list[float]] = {}
        for case in CASES:
            if _size(case) != size:
                continue
            for seed in SEEDS:
                for mode in ("M3_k0", "M3_k10"):
                    for key, times in a2[case][str(seed)][mode]["constructor_ms"].items():
                        groups.setdefault(key, []).extend(times)
        for key, times in sorted(groups.items()):
            lines.append(
                f"| {size} | {key} | {len(times)} | {statistics.median(times):.4f} "
                f"| {np.percentile(times, 95):.4f} |"
            )
    lines.extend(["", "## A2｜同状态切换第二关", ""])
    second = result["stage2"]
    if second["ran"]:
        lines.append(
            f"独立未来流 B 均值 {second['mean']:+.6f}，去最大正贡献家族后 {second['drop1']:+.6f}。"
        )
    else:
        lines.append("第一关未达到全部硬门槛，第二关未触发。")
        averages = {
            m: statistics.mean(a2[c][str(s)][m]["hv"] for c in CASES for s in SEEDS) for m in MODES
        }
        top = max(averages, key=lambda m: averages[m])
        fixed_gains = [
            statistics.mean(
                a2[c][str(seed)][top]["hv"] - a2[c][str(seed)]["M0_base"]["hv"] for c in CASES
            )
            for seed in SEEDS
        ]
        family_gains = [
            statistics.mean(
                a2[c][str(seed)][top]["hv"] - a2[c][str(seed)]["M0_base"]["hv"] for seed in SEEDS
            )
            for c in CASES
        ]
        stable = min(fixed_gains) > 0 and _drop_max(family_gains) > 0
        recommendation = (
            "建议在固定模式路线保留该臂，后续按正式预算确认。"
            if stable
            else "建议转入顺序 B。固定模式相对 M0_base 的增益未同时通过双种子与去最大贡献家族检查。"
        )
        lines.append(
            f"双种子面板平均 HV 最高的固定模式为 `{top}`，"
            f"对 M0_base 的逐种子均值为 {fixed_gains[0]:+.6f}、{fixed_gains[1]:+.6f}。"
            f"{recommendation}"
        )
    lines.extend(
        [
            "",
            "完整逐臂账单、等在线 MS 前缀、阶段 HV、最后改善时点、重组冷热分支计时及下坡遥测见同目录 JSON。",
        ]
    )
    return "\n".join(lines) + "\n"


def _load_inputs(path: Path) -> tuple[dict[str, ProblemInstance], dict[str, str]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    entries = next(
        v for v in manifest.values() if isinstance(v, dict) and f"dev_30/{CASES[0]}.json" in v
    )
    problems, checksums = {}, {}
    for c in CASES:
        relative = f"dev_30/{c}.json"
        file = path / relative
        actual = _sha(file)
        if actual != entries[relative]:
            raise AssertionError(f"Frozen public input hash differs for {c}")
        problems[c], checksums[c] = load_instance(file), actual
    return problems, checksums


def _execute(args: argparse.Namespace) -> None:
    import _neural_timing  # type: ignore[import-not-found]

    import geo_llm_scheduler

    process = psutil.Process()
    process.cpu_affinity([args.cpu])
    if process.cpu_affinity() != [args.cpu]:
        raise RuntimeError("Order A did not acquire the requested single-core affinity")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = _now()
    source = Path(geo_llm_scheduler.__file__).resolve()
    native = Path(_neural_timing.__file__).resolve()
    if not source.is_relative_to(ROOT / "src") or not native.is_relative_to(ROOT / "build"):
        raise RuntimeError("Runner must load source and native binary from the designated worktree")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True
    ).strip()
    if (
        branch != "research/upper-rl-v2-20261203"
        or subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE, commit], cwd=ROOT, check=False
        ).returncode
    ):
        raise RuntimeError("Incorrect worktree branch or implementation base")
    if subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain"], cwd=ROOT):
        raise RuntimeError("Freeze implementation in a clean commit before timed launch")
    inputs, hashes = _load_inputs(args.dev)
    metadata = dict(
        contract="Order A V2.4",
        commit=commit,
        baseline=BASE,
        source=str(source),
        native=str(native),
        native_sha256=_sha(native),
        input_sha256=hashes,
        cpu=args.cpu,
        seeds=SEEDS,
        cases=CASES,
        started=started,
        pid=os.getpid(),
        expected_timed_seconds=3 * sum(A1_BUDGET[_size(c)] for c in CASES)
        + 2 * len(MODES) * sum(A2_BUDGET[_size(c)] for c in CASES),
        screen_online=False,
        stage2_cases=PHASE2_CASES,
        stage2_fractions=PHASE2_FRACTIONS,
    )
    _write(args.out / "ORDER_A_LAUNCH.json", metadata)
    calibration, frames = {}, {}
    print(f"{started} public input hashes verified; starting fixed-flow certification", flush=True)
    for c, p in inputs.items():
        raw, error, count, origins = _calibration(p)
        frames[c] = _frame(raw["initial_frame"])
        calibration[c] = dict(
            rows=count,
            errors=error,
            origins=origins,
            init_sha=raw["init_sha"],
            archive_audits=raw["audit_exact"],
            reporting_frame=asdict(frames[c]),
            cap=1.05 * frames[c].low[0],
            panel_margin_pass=all(a <= 0.5 * e for a, e in zip(error, EST2_EPS, strict=True)),
        )
        print(f"{_now()} calibration {c}: {count}, max errors={error}", flush=True)

    a1: dict[str, dict[str, Run]] = {}
    for i, (c, p) in enumerate(inputs.items()):
        a1[c] = {}
        stage = A1_MODES[i % 3 :] + A1_MODES[: i % 3]
        for arm in stage:
            a1[c][arm] = _run(p, SEEDS[0], A1_BUDGET[_size(c)], "M0_base", arm, frames[c])
            print(f"{_now()} A1 {c} {arm} MS={a1[c][arm]['online_ms']}", flush=True)
        _annotate_panel(list(a1[c].values()), frames[c])
        if a1[c]["off"]["init_sha"] != calibration[c]["init_sha"]:
            raise AssertionError("Calibration and timed A1 initialization identities differ")
        _write(args.out / "a1_progress.json", a1)

    a1_gate = {arm: _a1_gate(a1, arm) for arm in A1_MODES[1:]}
    eligible = [a for a in A1_MODES[1:] if a1_gate[a]["passed"]]
    selected = max(eligible, key=lambda a: a1_gate[a]["hv_delta"]) if eligible else "off"
    shared: SecondESTMode = "archive" if a1_gate["archive"]["passed"] else "off"
    print(f"{_now()} A1 gate {a1_gate}; starting A2 with {shared}", flush=True)

    a2: Run = {}
    for i, (c, p) in enumerate(inputs.items()):
        a2[c] = {}
        for j, seed in enumerate(SEEDS):
            trial: dict[str, Run] = {}
            a2[c][str(seed)] = trial
            order = (i + 3 * j) % len(MODES)
            for mode in MODES[order:] + MODES[:order]:
                trial[mode] = _run(
                    p, seed, A2_BUDGET[_size(c)], mode, _mode_for(mode, shared), frames[c]
                )
                print(f"{_now()} A2.1 {c} {seed} {mode} HV={trial[mode]['hv']:.6f}", flush=True)
            _annotate_panel(list(trial.values()), frames[c])
            if seed == SEEDS[0] and trial["M0_base"]["init_sha"] != calibration[c]["init_sha"]:
                raise AssertionError("A1 and discovery seed initializations differ")
            _write(args.out / "a2_progress.json", a2)
    features = {c: _features(p) for c, p in inputs.items()}
    gate = _first_gate(a2, features)
    _write(args.out / "ORDER_A_FIRST_GATE.json", gate)
    print(f"{_now()} A2.1 gate: {gate['pass_second']}", flush=True)
    stage2 = (
        _stage_two(inputs, frames, a2, gate["baseline"], shared, args.out)
        if gate["pass_second"]
        else dict(ran=False, go=False)
    )
    result = dict(
        **metadata,
        finished=_now(),
        calibration=calibration,
        a1=a1,
        a1_gate=a1_gate,
        a1_choice=selected,
        a2_shared=shared,
        a2=a2,
        gate=gate,
        stage2=stage2,
        features=features,
        feature_names=FEATURE_NAMES,
        verdict="GO" if stage2["go"] else "NO-GO",
        total_archive_audits=(
            sum(r["audit_exact"] for arms in a1.values() for r in arms.values())
            + sum(
                r["audit_exact"]
                for seeds in a2.values()
                for arms in seeds.values()
                for r in arms.values()
            )
            + sum(r["archive_audits"] for r in calibration.values())
        ),
    )
    _write(args.out / "ORDER_A_RESULTS.json", result)
    _atomic(args.out / "ORDER_A_REPORT.md", _report(result))
    _write(
        args.out / "ORDER_A_RECEIPT.json",
        dict(
            **metadata,
            finished=result["finished"],
            verdict=result["verdict"],
            A1_runs=24,
            A2_first_runs=96,
            A2_second_ran=stage2["ran"],
            A1_verdicts=a1_gate,
            first_gate=gate,
            verified_archive_rows=result["total_archive_audits"],
            fixed_replay_certified_second_rows=sum(r["rows"] for r in calibration.values()),
            online_second_skipped=0,
        ),
    )
    targets = [
        "ORDER_A_LAUNCH.json",
        "ORDER_A_FIRST_GATE.json",
        "ORDER_A_RECEIPT.json",
        "ORDER_A_RESULTS.json",
        "ORDER_A_REPORT.md",
    ]
    if (args.out / "VALIDATION_RECEIPT.json").is_file():
        targets.append("VALIDATION_RECEIPT.json")
    _atomic(args.out / "SHA256SUMS", "".join(f"{_sha(args.out / n)}  {n}\n" for n in targets))
    if any(
        _sha(args.out / name) != digest
        for digest, name in (
            line.split("  ") for line in (args.out / "SHA256SUMS").read_text().splitlines()
        )
    ):
        raise AssertionError("Final artifact checksum verification failed")
    print(f"{result['finished']} COMPLETE {result['verdict']}", flush=True)


def main() -> None:
    """Run the local public campaign and record an explicit failure on any engineering error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "ORDER_A_LAUNCH.json").exists():
        raise FileExistsError("Existing Order A launch receipt must be preserved")
    try:
        _execute(args)
    except Exception as exc:
        _write(args.out / "ORDER_A_FAILURE.json", dict(time=_now(), error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
