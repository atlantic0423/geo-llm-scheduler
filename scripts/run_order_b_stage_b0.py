"""Run the frozen local Order B Stage B0 protocol, with per-case resume."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import importlib.util
import json
import os
import random
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import Candidate, Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.order_b_metrics import Cell, summarize
from geo_llm_scheduler.neural_timing.order_b_os import (
    B0_EARLY,
    B0_FULL,
    L0,
    L1,
    OrderAudit,
    OrderEngine,
    Witness,
    a7_probe,
    a7_probe_efficient,
    best_at,
    bill4_reference,
    cutoff_bills,
    explore,
    machine_lb,
    rule_witnesses,
    static_balanced,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.utils.numeric import TOL

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
DEV = ROOT / "outputs/stress_bench_v2_dev_20261129/dev_30"
HISTORY = ROOT / "outputs/neural_timing_dev30_completion_20261202"
FORMAL = ROOT / "outputs/neural_timing_priority1_formal_20261202"
PANEL = (
    "F08_50",
    "F08_100",
    "F08_200",
    "F06_200",
    "F01_50",
    "F07_200",
    "F04_50",
    "F04_100",
    "F03_50",
)
RATIOS = (1.02, 1.05, 1.10)
F04 = ("F04_50", "F04_100")
SEED = 31002


def sha(path: Path) -> str:
    """Hash a file in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(path: Path, data: Any) -> None:
    """Publish a complete JSON artifact at one atomic path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def rng(*labels: object) -> random.Random:
    """Create an independent deterministic stream scoped to one experiment cell."""
    key = json.dumps((SEED, *labels), separators=(",", ":")).encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def caps() -> dict[tuple[str, str, float], dict[str, float | None]]:
    """Read the previously frozen Dev cap table without re-estimating it."""
    result = {}
    with (HISTORY / "DEV30_FLOW_CAPS.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["case"] in PANEL:
                key = row["case"], row["arm"], float(row["ratio"])
                result[key] = {
                    k: float(row[k]) if row[k] else None for k in ("flow", "bill", "cap_s")
                }
    return result


def path_for(case: str, arm: str) -> Path:
    """Find the recovered official campaign that contains the case."""
    path = HISTORY / "recovered" / case / arm / "result.json.gz"
    return path if path.is_file() else FORMAL / "recovered" / case / arm / "result.json.gz"


def archived(case: str, arm: str) -> list[dict[str, Any]]:
    """Verify the archived file and select only permitted fields from its front."""
    path = path_for(case, arm)
    proof = json.loads(path.with_name("audit.json").read_bytes())
    if sha(path) != proof["result_sha256"] or sha(DEV / f"{case}.json") != proof["input_sha256"]:
        raise AssertionError(f"Historical input or output hash mismatch: {path}")
    spec = importlib.util.spec_from_file_location(
        "order_b_front_reader", HISTORY / "bounded_json.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if arm == "v2":
        return list(module.fields(path, ("archive",), arrays={"archive": list})["archive"])
    allowed = {"ms", "flow", "bill"}
    result = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        reader = module.Reader(stream)
        reader.pop("{")
        while True:
            field = reader.value()
            reader.pop(":")
            if field == "archive":
                break
            reader.skip()
            reader.pop(",")
        reader.pop("[")
        while reader.peek() == "{":
            reader.pop("{")
            row = {}
            while reader.peek() != "}":
                name = reader.value()
                reader.pop(":")
                if name in allowed:
                    row[name] = reader.value()
                else:
                    reader.skip()
                if reader.peek() == "}":
                    break
                reader.pop(",")
            reader.pop("}")
            if set(row) != allowed:
                raise AssertionError("Default row is missing an allowed field")
            result.append(row)
            if reader.peek() != ",":
                break
            reader.pop(",")
        reader.pop("]")
    return result


def reference(rows: list[dict[str, Any]], cap: float) -> dict[str, Any] | None:
    """Use the frozen cap and select the historically recorded cost achiever."""
    eligible = [r for r in rows if r["flow"] <= cap + TOL.time]
    return min(eligible, key=lambda r: (r["bill"], r["flow"])) if eligible else None


def cost(row: Witness | None) -> float | None:
    """Extract a certified bill, preserving an empty hard-feasible set."""
    return None if row is None else row.bill


def candidate(ms: MS, row: Witness, engine: OrderEngine, audit: OrderAudit) -> Candidate:
    """Build an independently feasible candidate from an already certified native row."""
    g = Genotype(ms, tuple(o // 2 for o in row.order))
    schedule = Schedule(row.starts)
    exact = evaluate(engine.problem, g, schedule)
    audit.exact += 1
    if not exact.feasible:
        raise AssertionError("Certified order did not survive candidate conversion")
    return Candidate(g, schedule, exact, row.rule)


def timed_os(
    engine: OrderEngine,
    ms: MS,
    baseline: Witness,
    cap: float,
    stream: random.Random,
    audit: OrderAudit,
) -> dict[str, Any]:
    """Capture certified hard-cap bills on a common wall-clock axis."""
    start = perf_counter()
    events = [(0.0, baseline.bill)] if baseline.flow <= cap + TOL.time else []
    best = events[0][1] if events else float("inf")

    def record(row: Witness) -> None:
        nonlocal best
        if row.bill < best:
            checked = audit.certify(engine, ms, row)
            if checked.flow <= cap + TOL.time and checked.bill < best:
                best = checked.bill
                events.append((perf_counter() - start, best))

    rules, _ = rule_witnesses(engine, ms, audit)
    rows = [row for row in rules.values() if row is not None]
    rows.append(baseline)
    for row in rows:
        record(row)
    result = explore(
        engine, ms, rows, cap, stream, audit, early=B0_EARLY, full=B0_FULL, on_best=record
    )
    winner = None if result.full is None else audit.certify(engine, ms, result.full)
    return dict(
        evals=result.completed,
        events=events,
        cutoff=cutoff_bills(events),
        seconds=perf_counter() - start,
        winner=None if winner is None else asdict(winner),
    )


def f04_probe(
    case: str,
    engine: OrderEngine,
    archive: list[dict[str, Any]],
    table: dict[tuple[str, str, float], dict[str, float | None]],
    audit: OrderAudit,
    *,
    extended: bool = False,
) -> list[dict[str, Any]]:
    """Run the frozen F04 groups, optionally adding B0.1 starts and efficient A7."""
    result = []
    original = min(archive, key=lambda r: (r["bill"], r["flow"]))
    fastest: Witness | None = None
    fastest_ms: MS = ()
    if extended:
        fastest_row = min(archive, key=lambda r: (r["flow"], r["bill"]))
        fastest_ms = tuple(fastest_row["ms"])
        fast_rules, _ = rule_witnesses(engine, fastest_ms, audit)
        fastest = fast_rules["zero_target"]
        if (
            fastest is None
            or fastest.starts != tuple(fastest_row["starts"])
            or fastest.flow != fastest_row["flow"]
            or abs(fastest.bill - fastest_row["bill"]) > TOL.cost
        ):
            raise AssertionError(f"Fastest v2 point did not replay as native EST: {case}")
    for ratio in (1.05, 1.25):
        cap = table[case, "v2", ratio]["cap_s"]
        assert cap is not None
        r = reference(archive, cap)
        assert r is not None
        ms, starts = tuple(r["ms"]), tuple(r["starts"])
        os_recorded = "os" in r
        os_ = tuple(r.get("os", tuple(i // 2 for i in range(len(ms)))))
        g = Genotype(ms, os_)
        hist = evaluate(engine.problem, g, Schedule(starts))
        audit.exact += 1
        historical_error = max(abs(hist.flow - r["flow"]), abs(hist.bill - r["bill"]))
        if not hist.feasible or hist.flow > cap + TOL.time or historical_error > TOL.cost:
            raise AssertionError(f"Bad historical F04 source: {case}, {ratio}, {historical_error}")
        occurrence: dict[int, int] = {}
        order = []
        for j in os_:
            order.append(j * 2 + occurrence.get(j, 0))
            occurrence[j] = occurrence.get(j, 0) + 1
        (raw,) = engine.score(ms, (tuple(order),))
        recorded_os = None if raw is None else audit.certify(engine, ms, raw)
        witnesses, _ = rule_witnesses(engine, ms, audit)
        est = min(
            (w for w in (witnesses["zero_target"], witnesses["short_remaining"]) if w is not None),
            key=lambda w: (w.flow, w.bill),
            default=None,
        )

        def run_group(start: Candidate, zero: Witness | None) -> dict[str, Any]:
            group: dict[str, Any] = dict(
                start_bill=start.evaluation.bill,
                start_flow=start.evaluation.flow,
                zero_start_bill=cost(zero),
                a7_once=a7_probe(engine.problem, start, cap, rng(case, ratio, "a7"), chain=False),
                a7_chain=a7_probe(engine.problem, start, cap, rng(case, ratio, "a7"), chain=True),
            )
            arms = ["a7_once", "a7_chain"]
            if extended:
                group.update(
                    start_ms=start.genotype.ms,
                    hard_slack=cap - start.evaluation.flow,
                    a7_chain_eff=a7_probe_efficient(engine.problem, start, cap),
                )
                arms.append("a7_chain_eff")
            for arm in arms:
                row = group[arm]
                audit.exact += row["exact"]
                if row["status"] == "wall_deadline_exceeded":
                    raise AssertionError(
                        f"F04 A7 exceeded its real 3 s deadline: {case}, {ratio}, {arm}, {row['seconds']}"
                    )
                row["cutoff"] = cutoff_bills(row["events"])
            group["os"] = (
                {"status": "unavailable"}
                if zero is None
                else timed_os(engine, start.genotype.ms, zero, cap, rng(case, ratio, "os"), audit)
            )
            return group

        zero_group = (
            dict(status="est_infeasible_at_cap", est_flow=None if est is None else est.flow)
            if est is None or est.flow > cap + TOL.time
            else run_group(candidate(ms, est, engine, audit), est)
        )
        if not extended and est is not None and est.flow <= cap + TOL.time:
            audit.exact += 1
        hist_group = run_group(Candidate(g, Schedule(starts), hist, "historical_v2"), recorded_os)
        extras = {}
        if extended:
            assert fastest is not None and fastest.flow <= cap + TOL.time
            extras["fastest_v2_est"] = run_group(
                candidate(fastest_ms, fastest, engine, audit), fastest
            )
        result.append(
            dict(
                ratio=ratio,
                cap=cap,
                ms=ms,
                historical_bill=hist.bill,
                historical_os_identity="recorded"
                if os_recorded
                else "historical_audit_paired_fallback",
                historical_error=historical_error,
                global_min_bill_flow=original["flow"],
                min_bill_baseline_status=(
                    "start_infeasible_at_cap" if original["flow"] > cap + TOL.time else "feasible"
                ),
                zero_wait=zero_group,
                historical_v2=hist_group,
                **extras,
            )
        )
    return result


def run_case(
    case: str,
    table: dict[tuple[str, str, float], dict[str, float | None]],
    locked: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all declared sources and caps for a single public case."""
    start = perf_counter()
    problem = load_instance(DEV / f"{case}.json")
    engine = OrderEngine(problem)
    audit = OrderAudit()
    cap_105 = table[case, "v2", 1.05]["cap_s"]
    assert cap_105 is not None
    archive = archived(case, "v2")
    default = reference(archived(case, "default"), cap_105)
    v2_tight = reference(archive, cap_105)
    assert v2_tight is not None
    ordered = sorted(archive, key=lambda r: (r["flow"], r["bill"]))
    roles = [
        ("fastest", ordered[0]),
        ("tight1.05", v2_tight),
        ("min_bill", min(archive, key=lambda r: (r["bill"], r["flow"]))),
        (
            "lowest_max_lb",
            min(archive, key=lambda r: (machine_lb(problem, tuple(r["ms"])), r["flow"], r["bill"])),
        ),
        ("front_midpoint", ordered[len(ordered) // 2]),
    ]
    v2_rows: dict[MS, list[str]] = {}
    for name, row in roles:
        v2_rows.setdefault(tuple(row["ms"]), []).append(name)
    assignments: list[tuple[str, list[str], MS]] = [
        ("v2_frozen", names, ms) for ms, names in v2_rows.items()
    ]
    if default is not None:
        expected_bill = table[case, "default", 1.05]["bill"]
        assert expected_bill is not None and abs(default["bill"] - expected_bill) <= TOL.cost
        assignments.insert(0, ("default_champ", ["tight1.05_ms_only"], tuple(default["ms"])))
    assignments.extend(
        ("static_balanced", [str(row["seed_slot"])], tuple(row["ms"])) for row in locked
    )
    assignments.extend(
        ("bill4_ref", [str(slot)], bill4_reference(problem, engine, rng(case, "bill4", slot), slot))
        for slot in range(2)
    )

    results = []
    cached: dict[MS, tuple[dict[str, Witness | None], dict[str, float]]] = {}
    for source, names, ms in assignments:
        if ms not in cached:
            cached[ms] = rule_witnesses(engine, ms, audit)
        rules, times = cached[ms]
        rows = [row for row in rules.values() if row is not None]
        l0_rows = [row for row in rows if row.rule in L0]
        readings = []
        for ratio in RATIOS:
            cap = table[case, "v2", ratio]["cap_s"]
            assert cap is not None and abs(cap - cap_105 / 1.05 * ratio) <= TOL.time
            found = explore(
                engine,
                ms,
                rows,
                cap,
                rng(case, "l2", ms, ratio),
                audit,
                early=B0_EARLY,
                full=B0_FULL,
            )
            e1 = None if found.early is None else audit.certify(engine, ms, found.early)
            e2 = None if found.full is None else audit.certify(engine, ms, found.full)
            for winner in (e1, e2):
                if winner is not None and winner.flow > cap + TOL.time:
                    raise AssertionError("Certified winner exceeded the hard cap")
            readings.append(
                dict(
                    ratio=ratio,
                    cap=cap,
                    l0=cost(best_at(l0_rows, cap)),
                    l1={
                        name: cost(best_at([row for row in rows if row.rule == name], cap))
                        for name in L1
                    },
                    early=cost(e1),
                    full=cost(e2),
                    search=asdict(replace(found, early=e1, full=e2)),
                )
            )
        results.append(
            dict(
                source=source,
                roles=names,
                ms=ms,
                max_lb=machine_lb(problem, ms),
                milliseconds={name: 1000 * value for name, value in times.items()},
                rules={name: None if row is None else asdict(row) for name, row in rules.items()},
                caps=readings,
            )
        )
    probes = f04_probe(case, engine, archive, table, audit) if case in F04 else []
    return dict(
        case=case,
        input_sha256=sha(DEV / f"{case}.json"),
        default_champ_status="evaluated" if default is not None else "no_archived_hard_witness",
        rows=results,
        f04=probes,
        audit=asdict(audit),
        seconds=perf_counter() - start,
    )


def report(results: dict[str, Any]) -> str:
    """Render physical feasibility, rule coverage and the two independent verdicts."""
    gate = results["statistics"]
    lines = [
        "# 顺序 B Stage B0 本地实测",
        "",
        f"- OS_VERDICT **{gate['OS_VERDICT']}**",
        f"- SKELETON_SUPPLY_VERDICT **{gate['SKELETON_SUPPLY_VERDICT']}**",
        f"- 收敛 **{gate['convergence']}**。阳性 {gate['lofo']['n_pos']} 格，"
        f"可行性补齐 {gate['lofo']['n_rescue']} 格，覆盖 {gate['n_positive_families']} 个家族。",
        "",
        "仅 v2_frozen 与 static_balanced 进入主裁决。default_champ 只读取 MS 与匹配所需目标，"
        "bill4_ref 单列。可行性一律按历史共享固定硬 Flow 上限判断。",
        "",
        "| 规则读数 | 节费覆盖中位数 | 可行性补齐覆盖率 | 阳性格不可行数 |",
        "|---|---:|---:|---:|",
    ]

    def pct(v: float | None) -> str:
        return "NA" if v is None else f"{100 * v:.1f}%"

    def num(v: float | None) -> str:
        return "NA" if v is None else f"{v:.6f}"

    for key in ("lofo", "portfolio", "fallback", "global"):
        m = gate[key]
        lines.append(
            f"| {key} | {pct(m['saving_coverage'])} | {pct(m['feasibility_coverage'])} "
            f"| {m['l1_infeasible_on_P_count']} |"
        )
    lines.extend(
        [
            "",
            f"阳性早期召回 {pct(gate['positive_recall'])}，补齐早期召回 "
            f"{pct(gate['rescue_recall'])}，尾部节费占比中位数 {pct(gate['median_tail'])}。"
            f"全样本单规则 {gate['L1_single_global']}。",
            "",
            "| 例 | 来源 | MS 数 | 硬可行 L0/E1/E2 | 阳性格 | L2 原生评价数 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for case in results["cases"]:
        for source in ("default_champ", "v2_frozen", "static_balanced", "bill4_ref"):
            rows = [r for r in case["rows"] if r["source"] == source]
            cells = [c for row in rows for c in row["caps"]]
            counts = "/".join(
                str(sum(c[k] is not None for c in cells)) for k in ("l0", "early", "full")
            )
            pos = sum(
                c["l0"] is not None
                and c["full"] is not None
                and c["l0"] - c["full"] >= max(0.01, 0.002 * c["l0"])
                for c in cells
            )
            lines.append(
                f"| {case['case']} | {source} | {len(rows)} | {counts} | {pos} | "
                f"{sum(c['search']['completed'] for c in cells)} |"
            )
    lines.extend(
        [
            "",
            "## 骨架供给独立门",
            "",
            "| 例 | 历史缺口 | v2 零等待增益 | 静态 MS 增益 | 通过 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for case, row in gate["supply"].items():
        lines.append(
            f"| {case} | {num(row['gap'])} | {num(row['v2_gain'])} | "
            f"{num(row['static_gain'])} | {row['passed']} |"
        )
    lines.extend(
        [
            "",
            "## 动态规则单骨架耗时",
            "",
            "时间包含全量动态排序和一条原生评分，独立审计另计。",
            "",
            "| 任务数 | L1-a 中位 ms/MS | L1-b 中位 ms/MS |",
            "|---|---:|---:|",
        ]
    )
    for scale in (50, 100, 200):
        times = results["l1_runtime_ms"][str(scale)]
        lines.append(f"| {scale} | {times['urgent_median']:.3f} | {times['window_median']:.3f} |")
    lines.extend(
        [
            "",
            "## F04 时序伴随探针",
            "",
            "同源零等待组用于三臂因果比较。历史起点组的 OS 臂先按记录 OS 零等待重放，"
            "缺少显式 OS 时沿用历史审计的自然成对顺序；A7 两臂继承认证的冻结 starts。表中各值是在 3 秒内已独立认证的最优账单，单位为元。",
            "",
            "| 例 | cap | 起点组 | 起点账单 | L2 OS | 单次 A7 | A7 链 |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for case in results["cases"]:
        for probe in case["f04"]:
            for name in ("zero_wait", "historical_v2"):
                group = probe[name]
                values = [
                    group.get(arm, {}).get("cutoff", {}).get("3.00")
                    for arm in ("os", "a7_once", "a7_chain")
                ]
                lines.append(
                    f"| {case['case']} | {probe['ratio']:.2f} | {name} | "
                    f"{num(group.get('start_bill'))} | " + " | ".join(map(num, values)) + " |"
                )

    groups_a = [
        probe["zero_wait"]
        for case in results["cases"]
        for probe in case["f04"]
        if "start_bill" in probe["zero_wait"]
    ]
    groups_b = [probe["historical_v2"] for case in results["cases"] for probe in case["f04"]]
    lines.append("")
    for name, groups in (("共同零等待起点", groups_a), ("历史归档起点", groups_b)):
        arm_summary = {}
        for arm in ("os", "a7_once", "a7_chain"):
            improved = []
            for group in groups:
                final = group[arm].get("cutoff", {}).get("3.00")
                if final is not None and final < group["start_bill"] - TOL.cost:
                    improved.append(group["start_bill"] - final)
            arm_summary[arm] = (
                f"{len(improved)}/{len(groups)}（最大 {max(improved, default=0):.5f} 元）"
            )
        lines.append(
            f"- {name}，3 秒内相对共同参考账单有降费的格数为 "
            f"OS {arm_summary['os']}、单次 A7 {arm_summary['a7_once']}、A7 链 {arm_summary['a7_chain']}。"
        )
    lines.extend(
        [
            "",
            "共同 0.25/0.50/1.00/3.00 秒截面、探索上限、链步数、入档数与超限起点均见结构化结果。",
            "",
            "## 物理口径与独立核验",
            "",
            "- F08_200 的 214,221 s 是 Dev30 正式共享 1.05 倍上限。208,174 s 属于此前诊断的另一口径。",
            "- F06_200 的 270.6 s 是机台 2 的局部空洞。185.4 s 是全局 max_end 减 max_lb。",
            f"- 独立 exact 调用 {results['audit']['exact']:,} 次，SSGS 逐位重放 "
            f"{results['audit']['replay']:,} 次，原生与精确最大绝对差 {results['audit']['maximum']:.3g}。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run locally with an explicit CPU affinity and resumable immutable identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(4,), default=4)
    args = parser.parse_args()
    psutil = importlib.import_module("psutil")
    process = psutil.Process()
    process.cpu_affinity([args.cpu])
    assert process.cpu_affinity() == [args.cpu]
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    ):
        raise RuntimeError("Set all four numerical thread controls to 1 before launching")
    output = args.out.resolve()
    native_module = importlib.import_module("_neural_timing")
    native_path = native_module.__file__
    assert native_path is not None
    native = Path(native_path).resolve()
    if not native.is_relative_to(HERE / "build/order_b_native"):
        raise AssertionError(f"Loaded an unexpected extension: {native}")
    table = caps()
    manifest = DEV.parent / "manifest.json"
    public_sha = {
        Path(row["path"]).name: row["sha256"] for row in json.loads(manifest.read_bytes())["dev"]
    }
    inputs = {case: sha(DEV / f"{case}.json") for case in PANEL}
    if any(public_sha[f"{case}.json"] != digest for case, digest in inputs.items()):
        raise AssertionError("A public input no longer matches the frozen Dev manifest")
    identity = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
        native=str(native),
        native_sha256=sha(native),
        cpu=args.cpu,
        seed=SEED,
        cap_sha256=sha(HISTORY / "DEV30_FLOW_CAPS.csv"),
        runner_sha256=sha(Path(__file__)),
        public_manifest_sha256=sha(manifest),
        inputs=inputs,
    )
    if (output / "RUN_IDENTITY.json").is_file():
        if json.loads((output / "RUN_IDENTITY.json").read_bytes()) != identity:
            raise RuntimeError("Resume identity changed")
    else:
        publish(output / "RUN_IDENTITY.json", identity)
    static = {}
    for case in PANEL:
        p = load_instance(DEV / f"{case}.json")
        static[case] = [
            dict(
                seed_slot=i,
                ms=ms,
                sha256=hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest(),
            )
            for i in range(4)
            for ms in (static_balanced(p, rng(case, "static", i)),)
        ]
    if any(len({row["ms"] for row in rows}) != 4 for rows in static.values()):
        raise AssertionError("The frozen panel requires four distinct static assignments per case")
    static_path = output / "STATIC_BALANCED_MS.json"
    if static_path.is_file():
        if json.loads(static_path.read_bytes()) != json.loads(json.dumps(static)):
            raise RuntimeError("Static assignments changed when resuming")
        for rows in static.values():
            for row in rows:
                assert (
                    row["sha256"]
                    == hashlib.sha256(
                        json.dumps(row["ms"], separators=(",", ":")).encode()
                    ).hexdigest()
                )
    else:
        publish(static_path, static)
    cases = []
    for case in PANEL:
        destination = output / "cases" / f"{case}.json"
        if destination.is_file():
            made = json.loads(destination.read_bytes())
            assert made["input_sha256"] == identity["inputs"][case]
        else:
            print(f"START {case}", flush=True)
            made = run_case(case, table, static[case])
            publish(destination, made)
        cases.append(made)
        print(f"DONE {case} {made['seconds']:.2f}s {made['audit']}", flush=True)
    cells = [
        Cell(
            case["case"],
            row["source"],
            c["ratio"],
            c["l0"],
            c["l1"],
            row["milliseconds"],
            c["early"],
            c["full"],
        )
        for case in cases
        for row in case["rows"]
        for c in row["caps"]
    ]
    references = {}
    for case in ("F08_100", "F08_200"):
        v2, default = [table[case, arm, 1.05]["bill"] for arm in ("v2", "default")]
        assert v2 is not None and default is not None
        references[case] = v2, default
    groups = {}
    for scale in (50, 100, 200):
        times = [
            row["milliseconds"]
            for case in cases
            for row in case["rows"]
            if case["case"].endswith(f"_{scale}")
        ]
        groups[str(scale)] = {
            "urgent_median": median(
                row[name] for row in times for name in L1 if name.startswith("urgent")
            ),
            "window_median": median(
                row[name] for row in times for name in L1 if name.startswith("window")
            ),
            "per_config_median": {name: median(row[name] for row in times) for name in L1},
        }
    results = dict(
        identity=identity,
        static_sha256=sha(static_path),
        cases=cases,
        statistics=summarize(cells, references),
        l1_runtime_ms=groups,
        audit=dict(
            exact=sum(c["audit"]["exact"] for c in cases),
            replay=sum(c["audit"]["replay"] for c in cases),
            maximum=max(c["audit"]["maximum"] for c in cases),
        ),
    )
    publish(output / "STAGE_B0_RESULTS.json", results)
    draft = output / "STAGE_B0_REPORT.md.part"
    draft.write_text(report(results), encoding="utf-8")
    draft.replace(output / "STAGE_B0_REPORT.md")


if __name__ == "__main__":
    main()
