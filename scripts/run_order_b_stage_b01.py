"""Local Stage B0.1 diagnostic with frozen B0 sources and four certified prefixes."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from run_order_b_stage_b0 import (
    DEV,
    F04,
    HERE,
    HISTORY,
    PANEL,
    RATIOS,
    ROOT,
    SEED,
    archived,
    caps,
    cost,
    f04_probe,
    publish,
    rng,
    sha,
)

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.order_b_metrics import Cell, summarize
from geo_llm_scheduler.neural_timing.order_b_os import (
    B01_PREFIXES,
    COLOC_LOAD_LIMIT,
    EARLY,
    FULL,
    L0,
    L1,
    OrderAudit,
    OrderEngine,
    Witness,
    best_at,
    explore,
    machine_lb,
    rule_witnesses,
    static_balanced,
    static_coloc_balanced,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.utils.numeric import TOL

BASE = "5f181c5f401bc5f7ad0ce0073cf2eb90d9e04743"
PRIOR = ROOT / "outputs/order_b_os_oracle_20261204"
OUT = ROOT / "outputs/order_b_stage_b01_20261204"
THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TORCH_NUM_THREADS",
)
CASES = (*F04, *(case for case in PANEL if case not in F04))
ARMS = ("os", "a7_once", "a7_chain", "a7_chain_eff")
STARTS = ("zero_wait", "historical_v2", "fastest_v2_est")
TIMES = ("0.25", "0.50", "1.00", "3.00")
CapTable = dict[tuple[str, str, float], dict[str, float | None]]


def git(*args: str) -> str:
    """Read a local git identity or status without updating the index."""
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args], cwd=HERE, text=True
    ).strip()


def verified_prior() -> dict[str, str]:
    """Verify the read-only B0 evidence consumed by Stage B0.1."""
    manifest = {}
    for line in (PRIOR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        manifest[name] = digest
    names = (
        "RUN_IDENTITY.json",
        "STAGE_B0_RECEIPT.json",
        "STATIC_BALANCED_MS.json",
        *(f"cases/{case}.json" for case in PANEL),
    )
    verified = {name: sha(PRIOR / name) for name in names}
    assert all(manifest[name] == digest for name, digest in verified.items())
    return verified


def physical(problem: ProblemInstance, ms: MS) -> dict[str, float | int]:
    """Record assignment-only lower bound and latency of split jobs."""
    split = [j for j in range(len(problem.jobs)) if ms[2 * j] != ms[2 * j + 1]]
    return dict(
        max_lb=machine_lb(problem, ms),
        splits=len(split),
        n=len(problem.jobs),
        split_rate=len(split) / len(problem.jobs),
        kv_sum=sum(problem.jobs[j].kv_delay for j in split),
    )


def lock_assignments(
    old_static: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Freeze all seed fingerprints before scoring any OS witnesses."""
    result = {}
    for case in PANEL:
        problem = load_instance(DEV / f"{case}.json")
        rows = []
        for slot in range(4):
            reference = static_balanced(problem, rng(case, "static", slot))
            assert tuple(old_static[case][slot]["ms"]) == reference
            seed = static_coloc_balanced(problem, rng(case, "static", slot))
            assert seed.reference_lb == machine_lb(problem, reference)
            assert machine_lb(problem, seed.ms) <= COLOC_LOAD_LIMIT * seed.reference_lb
            fingerprint = hashlib.sha256(
                json.dumps(seed.ms, separators=(",", ":")).encode()
            ).hexdigest()
            rows.append(
                dict(
                    seed_slot=slot,
                    ms=seed.ms,
                    sha256=fingerprint,
                    l_ref=seed.reference_lb,
                    reference_sha256=old_static[case][slot]["sha256"],
                    fallback_to_static_v1=seed.fallback_to_static_v1,
                    **physical(problem, seed.ms),
                )
            )
        result[case] = rows
    return result


def run_probes(
    case: str, engine: OrderEngine, table: CapTable, audit: OrderAudit
) -> tuple[list[dict[str, Any]], list[str]]:
    """Only retry an F04 probe if a synchronous call actually crossed its deadline."""
    if case not in F04:
        return [], []
    archive = archived(case, "v2")
    retries: list[str] = []
    for _ in range(3):
        trial = OrderAudit()
        try:
            probes = f04_probe(case, engine, archive, table, trial, extended=True)
            audit.exact += trial.exact
            audit.replay += trial.replay
            audit.maximum = max(audit.maximum, trial.maximum)
            return probes, retries
        except AssertionError as error:
            if not str(error).startswith("F04 A7 exceeded its real 3 s deadline"):
                raise
            retries.append(str(error))
            print(f"DISCARD WALL OVERRUN {error}", flush=True)
    raise RuntimeError(f"F04 repeatedly exceeded the stop contract: {retries}")


def _prefix(
    engine: OrderEngine,
    ms: MS,
    cap: float,
    audit: OrderAudit,
    observed: tuple[int, Witness | None, str],
) -> dict[str, Any]:
    n, row, digest = observed
    witness = None if row is None else audit.certify(engine, ms, row)
    assert witness is None or witness.flow <= cap + TOL.time
    return dict(
        n=n, digest=digest, bill=cost(witness), winner=None if witness is None else asdict(witness)
    )


def run_case(case: str, locked: list[dict[str, Any]], table: CapTable) -> dict[str, Any]:
    """Re-observe unchanged assignments and evaluate each distinct static assignment once."""
    begin = perf_counter()
    problem = load_instance(DEV / f"{case}.json")
    engine = OrderEngine(problem)
    audit = OrderAudit()
    probes, retries = run_probes(case, engine, table, audit)
    prior = json.loads((PRIOR / "cases" / f"{case}.json").read_bytes())
    assert prior["input_sha256"] == sha(DEV / f"{case}.json")
    frozen = [row for row in prior["rows"] if row["source"] != "static_balanced"]
    old_static = [row for row in prior["rows"] if row["source"] == "static_balanced"]
    unique: dict[MS, list[str]] = {}
    for row in locked:
        unique.setdefault(tuple(row["ms"]), []).append(str(row["seed_slot"]))
    static = [dict(source="static_balanced", roles=slots, ms=ms) for ms, slots in unique.items()]
    readings = []
    parity = 0
    measured: dict[MS, tuple[dict[str, Witness | None], dict[str, float]]] = {}
    for item in [*frozen, *static]:
        ms = tuple(item["ms"])
        old = item if item["source"] != "static_balanced" else None
        if ms not in measured:
            measured[ms] = rule_witnesses(engine, ms, audit)
        rules, timing = measured[ms]
        legal = [row for row in rules.values() if row is not None]
        by_cap = []
        for ratio in RATIOS:
            cap = table[case, "v2", ratio]["cap_s"]
            assert cap is not None
            saved: dict[int, tuple[int, Witness | None, str]] = {}

            def observe(requested: int, used: int, best: Witness | None, digest: str) -> None:
                saved[requested] = (used, best, digest)

            l2 = explore(
                engine,
                ms,
                legal,
                cap,
                rng(case, "l2", ms, ratio),
                audit,
                extra_prefixes=B01_PREFIXES,
                on_prefix=observe,
            )
            prefixes = {str(n): _prefix(engine, ms, cap, audit, saved[n]) for n in B01_PREFIXES}
            l0 = cost(best_at([row for row in legal if row.rule in L0], cap))
            l1 = {
                name: cost(best_at([row for row in legal if row.rule == name], cap)) for name in L1
            }
            if old is not None:
                ref = next(c for c in old["caps"] if c["ratio"] == ratio)
                assert (cap, l0, l1) == (ref["cap"], ref["l0"], ref["l1"])
                for n, win, key, used in (
                    (1024, "early", "early_digest", "early_n"),
                    (2048, "full", "full_digest", "completed"),
                ):
                    entry = prefixes[str(n)]
                    assert entry["n"] == ref["search"][used]
                    assert entry["digest"] == ref["search"][key]
                    assert json.loads(json.dumps(entry["winner"])) == ref["search"][win]
                parity += 1
            ledger = asdict(l2)
            del ledger["early"], ledger["full"]
            by_cap.append(
                dict(
                    ratio=ratio,
                    cap=cap,
                    l0=l0,
                    l1=l1,
                    prefixes=prefixes,
                    search=ledger,
                    early=prefixes[str(EARLY)]["bill"],
                    full=prefixes[str(FULL)]["bill"],
                )
            )
        readings.append(
            dict(
                source=item["source"],
                ms=ms,
                roles=item["roles"],
                **physical(problem, ms),
                caps=by_cap,
                milliseconds={name: 1000 * t for name, t in timing.items()},
                rules={name: None if row is None else asdict(row) for name, row in rules.items()},
            )
        )
    return dict(
        case=case,
        input_sha256=prior["input_sha256"],
        rows=readings,
        f04=probes,
        prior_static=[
            dict(
                **physical(problem, tuple(row["ms"])),
                caps={str(c["ratio"]): c["full"] for c in row["caps"]},
            )
            for row in old_static
        ],
        static_unique=len(unique),
        b0_prefix_parity=parity,
        deadline_retries=retries,
        audit=asdict(audit),
        seconds=perf_counter() - begin,
    )


def min_bill(values: Iterable[float | None]) -> float | None:
    """Keep infeasible sets distinct from bills."""
    return min((value for value in values if value is not None), default=None)


def fmt(number: float | None, *, percentage: bool = False) -> str:
    """Format physical costs and optional coverage without substituting for missing values."""
    return "NA" if number is None else (f"{100 * number:.1f}%" if percentage else f"{number:.6f}")


def collect(cases: list[dict[str, Any]], table: CapTable) -> dict[str, Any]:
    """Apply the unchanged decision engine and retain four-cut convergence curves."""
    rows = [(case["case"], row) for case in cases for row in case["rows"]]
    cells = [
        Cell(
            name,
            row["source"],
            c["ratio"],
            c["l0"],
            c["l1"],
            row["milliseconds"],
            c["early"],
            c["full"],
        )
        for name, row in rows
        for c in row["caps"]
    ]
    refs = {}
    for name in ("F08_100", "F08_200"):
        v, d = (table[name, arm, 1.05]["bill"] for arm in ("v2", "default"))
        assert v is not None and d is not None
        refs[name] = (v, d)
    curves = {}
    for label, sources in (
        ("primary", ("v2_frozen", "static_balanced")),
        ("same_v2_ms", ("v2_frozen",)),
        ("new_static_ms", ("static_balanced",)),
    ):
        subset = [c for _, r in rows if r["source"] in sources for c in r["caps"]]
        by_prefix = {}
        for n in B01_PREFIXES:
            pair = [(c["l0"], c["prefixes"][str(n)]["bill"]) for c in subset]
            by_prefix[str(n)] = dict(
                positive=sum(
                    a is not None and b is not None and a - b >= max(0.01, 0.002 * a)
                    for a, b in pair
                ),
                rescued=sum(a is None and b is not None for a, b in pair),
                feasible=sum(b is not None for _, b in pair),
            )
        curves[label] = by_prefix
    return dict(statistics=summarize(cells, refs), convergence_curve=curves)


def report(result: dict[str, Any], table: CapTable) -> str:
    """Report measured gates, paired construction and all timed F04 comparisons."""
    stat, audit = result["statistics"], result["audit"]
    lines = [
        "# 顺序 B Stage B0.1 闭环补测",
        "",
        f"- OS_VERDICT **{stat['OS_VERDICT']}**",
        f"- SKELETON_SUPPLY_VERDICT **{stat['SKELETON_SUPPLY_VERDICT']}**",
        f"- 收敛 **{stat['convergence']}**，早期阳性召回 "
        f"{fmt(stat['positive_recall'], percentage=True)}，尾部增益中位 "
        f"{fmt(stat['median_tail'], percentage=True)}，补齐早期召回 "
        f"{fmt(stat['rescue_recall'], percentage=True)}。",
        f"- LOFO 单规则节费覆盖 {fmt(stat['lofo']['saving_coverage'], percentage=True)}，"
        f"可行性补齐覆盖 {fmt(stat['lofo']['feasibility_coverage'], percentage=True)}。"
        f"规则组合的节费覆盖上界 {fmt(stat['portfolio']['saving_coverage'], percentage=True)}。",
        "",
        "## 四档收敛曲线",
        "",
        "固定同一条 L2 轨迹与历史硬 Flow 上限。主裁决采用 4,096 与 8,192。"
        "同一批冻结 v2 骨架的独立行用于区分预算与构造器变化。",
        "",
        "| 来源与指标 | 1024 | 2048 | 4096 | 8192 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, curve in result["convergence_curve"].items():
        for field in ("positive", "rescued", "feasible"):
            cut_values = " | ".join(str(curve[str(n)][field]) for n in B01_PREFIXES)
            lines.append(f"| {name} {field} | {cut_values} |")
    lines.extend(
        [
            "",
            "| 1.05 倍 Flow 档 | 来源 | L0 | 1024 | 2048 | 4096 | 8192 | 默认账单 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case in result["cases"]:
        name = case["case"]
        if name not in ("F08_100", "F08_200", "F06_200", "F04_50", "F04_100"):
            continue
        for source in ("default_champ", "v2_frozen", "static_balanced"):
            cells = [
                c
                for row in case["rows"]
                if row["source"] == source
                for c in row["caps"]
                if c["ratio"] == 1.05
            ]
            vals = [fmt(min_bill(c["l0"] for c in cells))]
            vals += [
                fmt(min_bill(c["prefixes"][str(n)]["bill"] for c in cells)) for n in B01_PREFIXES
            ]
            vals.append(fmt(table[name, "default", 1.05]["bill"]))
            lines.append(f"| {name} | {source} | " + " | ".join(vals) + " |")
    lines.extend(
        [
            "",
            "## 静态构造与供给裁决",
            "",
            "按同种子原静态构造的最终全局下界设 1.10 倍硬护栏，作业顺序保持一致。"
            "物理列按四个种子统计，可行数按不同 MS 统计。新旧可行率采用共同的 2,048 次截面。",
            "",
            "| 例 | 新独立 MS | 回退种子 | 拆单率 旧 → 新 | KV 秒/骨架 旧 → 新 | 1.05 档共同预算可行率 旧 → 新 | 新 8192 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case in result["cases"]:
        old, seed = case["prior_static"], result["locked"][case["case"]]
        new = [row for row in case["rows"] if row["source"] == "static_balanced"]
        cells = [c for row in new for c in row["caps"] if c["ratio"] == 1.05]
        rates = [
            f"{100 * sum(r['split_rate'] for r in rows) / len(rows):.1f}%" for rows in (old, seed)
        ]
        kv = [f"{sum(r['kv_sum'] for r in rows) / len(rows):.1f}" for rows in (old, seed)]
        old_n = sum(r["caps"]["1.05"] is not None for r in old)
        counts = [
            sum(c["prefixes"][k]["bill"] is not None for c in cells) for k in ("2048", "8192")
        ]
        fallback = sum(r["fallback_to_static_v1"] for r in seed)
        lines.append(
            f"| {case['case']} | {len(new)} | {fallback} | {' → '.join(rates)} "
            f"| {' → '.join(kv)} | {old_n}/{len(old)} → {counts[0]}/{len(new)} "
            f"| {counts[1]}/{len(new)} |"
        )
    lines.extend(
        ["", "| 供给门 | 历史缺口 | v2 节费 | 新静态节费 | 通过 |", "|---|---:|---:|---:|---|"]
    )
    for name, row in stat["supply"].items():
        lines.append(
            f"| {name} | {fmt(row['gap'])} | {fmt(row['v2_gain'])} | "
            f"{fmt(row['static_gain'])} | {row['passed']} |"
        )
    lines.extend(
        [
            "",
            "## F04 共同墙钟截面",
            "",
            "每格为截止时已独立认证的最低账单，链接受结果另存。OS 参考臂保留 B0 的 2,048 次上限。"
            "历史时序组的 A7 使用归档起点，OS 沿用 B0 的零等待重建。"
            "最快 v2 EST 组的 zero_target 与归档开始时刻逐位相等。",
            "",
            "| 例 | Flow 档 | 起点组 | Flow 余量 | 臂 | 0.25 s | 0.50 s | 1.00 s | 3.00 s | 默认账单 |",
            "|---|---:|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    tight = []
    for case in result["cases"]:
        for probe in case["f04"]:
            name, ratio = case["case"], probe["ratio"]
            default = table[name, "default", ratio]["bill"]
            for origin in STARTS:
                g = probe[origin]
                for arm in ARMS:
                    cut = g.get(arm, {}).get("cutoff", {})
                    cut_values = " | ".join(fmt(cut.get(t)) for t in TIMES)
                    lines.append(
                        f"| {name} | {ratio:.2f} | {origin} | {fmt(g.get('hard_slack'))} "
                        f"| {arm} | {cut_values} | {fmt(default)} |"
                    )
                if ratio == 1.05:
                    value = g["a7_chain_eff"]["cutoff"]["3.00"]
                    if value is not None and default is not None:
                        tight.append((name, origin, value, value - default))
    lines.extend(["", "### 1.05 倍档高效链", ""])
    for name, origin, value, delta in tight:
        lines.append(f"- {name} {origin} 得到 {value:.6f} 元，相对历史默认账单差 {delta:+.6f} 元。")
    lines.extend(
        [
            "",
            "## 审计",
            "",
            f"- 同 B0 非静态骨架 {audit['b0_prefix_parity']} 格，1,024 和 2,048 次截点的"
            "访问序列哈希、赢家和计数均逐格一致。",
            f"- 独立 exact {audit['exact']:,} 次，SSGS 逐位重放 {audit['replay']:,} 次，"
            f"最大绝对差 {audit['maximum']:.3g}。所有正式 A7 臂在 3 秒内结束，"
            f"最长 {audit['max_a7_seconds']:.4f} 秒。",
            f"- 逻辑核 4 串行完成 {audit['cells']} 格和 {audit['native_evaluations']:,} 次原生评分，"
            f"九例合计 {audit['case_seconds']:.2f} 秒。",
            "- F08_200 正式档为 214,221 s，208,174 s 属于另一诊断口径。"
            "F06_200 的 270.6 s 是机台 2 局部空洞，185.4 s 是全局 max_end 减 max_lb。",
            "",
        ]
    )
    return "\n".join(lines)


def verify(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify budgets, monotone certified readings, all A7 bounds and panel completeness."""
    native = boundary = count = arms = 0
    a7_max = 0.0
    for case in cases:
        for row in case["rows"]:
            for c in row["caps"]:
                search = c["search"]
                used = search["completed"]
                assert used == search["lane_a"] + search["lane_b"] <= FULL
                assert search["early_exhausted"] == (used < FULL)
                previous = float("inf")
                for n in B01_PREFIXES:
                    p = c["prefixes"][str(n)]
                    assert p["n"] == min(n, used)
                    if p["bill"] is None:
                        assert previous == float("inf")
                    else:
                        assert p["bill"] <= previous
                        assert p["winner"]["flow"] <= c["cap"] + TOL.time
                        previous = p["bill"]
                assert search["early_digest"] == c["prefixes"][str(EARLY)]["digest"]
                assert search["full_digest"] == c["prefixes"][str(FULL)]["digest"]
                native += used
                boundary += search["boundary_checks"]
                count += 1
        for probe in case["f04"]:
            for origin in STARTS:
                for arm in ARMS:
                    row = probe[origin][arm]
                    assert set(row["cutoff"]) == set(TIMES)
                    arms += 1
                    if arm == "os":
                        continue
                    maximum = (3, 1) if arm == "a7_once" else (240, 40)
                    assert row["exact"] <= maximum[0] and row["accepted"] <= maximum[1]
                    assert row["seconds"] <= 3 and row["status"] == "complete"
                    assert max(t for t, _ in row["events"]) <= 3
                    a7_max = max(a7_max, row["seconds"])
    error = max(c["audit"]["maximum"] for c in cases)
    assert error == 0 and arms == 48 and len(cases) == 9
    return dict(
        cells=count,
        native_evaluations=native,
        boundary_checks=boundary,
        b0_prefix_parity=sum(c["b0_prefix_parity"] for c in cases),
        exact=sum(c["audit"]["exact"] for c in cases),
        replay=sum(c["audit"]["replay"] for c in cases),
        maximum=error,
        max_a7_seconds=a7_max,
        f04_arms=arms,
        case_seconds=sum(c["seconds"] for c in cases),
    )


def main() -> None:
    """Verify local provenance, run on core 4 and publish a SHA-checked receipt."""
    process = importlib.import_module("psutil").Process()
    process.cpu_affinity([4])
    assert process.cpu_affinity() == [4] and all(os.environ.get(t) == "1" for t in THREADS)
    assert not git("status", "--porcelain")
    baseline = verified_prior()
    old = json.loads((PRIOR / "RUN_IDENTITY.json").read_bytes())
    assert old["commit"] == BASE
    ext = importlib.import_module("_neural_timing").__file__
    assert ext is not None
    native = Path(ext).resolve()
    assert (
        native.is_relative_to(HERE / "build/order_b_native") and sha(native) == old["native_sha256"]
    )
    assert all(sha(DEV / f"{case}.json") == old["inputs"][case] for case in PANEL)
    assert sha(HISTORY / "DEV30_FLOW_CAPS.csv") == old["cap_sha256"]
    head = git("rev-parse", "HEAD")
    assert git("merge-base", head, BASE) == BASE
    assert not git(
        "diff", "--name-only", BASE, head, "--", "src/geo_llm_scheduler/neural_timing/native.cpp"
    )
    qa_path = OUT / "QUALITY_GATES.json"
    qa = json.loads(qa_path.read_bytes())
    assert qa["commit"] == head and qa["pytest_exit"] == 0
    assert all(qa[key] == "pass" for key in ("ruff", "ruff_format", "mypy", "python_3_10_grammar"))
    ident = dict(
        commit=head,
        base=BASE,
        native=str(native),
        native_sha256=sha(native),
        cpu=[4],
        threads=dict.fromkeys(THREADS, 1),
        seed=SEED,
        prefixes=B01_PREFIXES,
        inputs=old["inputs"],
        cap_sha256=old["cap_sha256"],
        b0_artifacts=baseline,
        quality_sha256=sha(qa_path),
        runner_sha256=sha(Path(__file__)),
    )
    locked = lock_assignments(json.loads((PRIOR / "STATIC_BALANCED_MS.json").read_bytes()))
    lockfile = OUT / "STATIC_BALANCED_V2_MS.json"
    for path, data in ((OUT / "RUN_IDENTITY.json", ident), (lockfile, locked)):
        if path.exists():
            assert json.loads(path.read_bytes()) == json.loads(json.dumps(data))
        else:
            publish(path, data)
    table = caps()
    cases = []
    for name in CASES:
        path = OUT / "cases" / f"{name}.json"
        if path.exists():
            c = json.loads(path.read_bytes())
            assert c["input_sha256"] == ident["inputs"][name]
        else:
            print(f"START {name}", flush=True)
            c = run_case(name, locked[name], table)
            publish(path, c)
        cases.append(c)
        print(f"DONE {name} {c['seconds']:.2f}s {c['audit']}", flush=True)
    audit = verify(cases)
    result = dict(identity=ident, cases=cases, audit=audit, locked=locked, **collect(cases, table))
    content = report(result, table)
    assert not re.search(r"\\[()[\]]", content) and content.count("$$") % 2 == 0
    publish(OUT / "STAGE_B01_RESULTS.json", result)
    (OUT / "STAGE_B01_REPORT.md").write_text(content, encoding="utf-8")
    assert verified_prior() == baseline and not git("status", "--porcelain")
    receipt = dict(
        identity=ident,
        audit=audit,
        quality=qa,
        python=sys.version.split()[0],
        worktree_clean=True,
        native_reused=True,
        static_sha256=sha(lockfile),
        static_load_limit=COLOC_LOAD_LIMIT,
        static_unique={c["case"]: c["static_unique"] for c in cases},
        fallback_seeds={
            case: sum(row["fallback_to_static_v1"] for row in rows) for case, rows in locked.items()
        },
        f04_deadline_retries={
            c["case"]: c["deadline_retries"] for c in cases if c["deadline_retries"]
        },
        f04_os_limit=2048,
        b0_baseline_read_only=True,
        os_verdict=result["statistics"]["OS_VERDICT"],
        supply_verdict=result["statistics"]["SKELETON_SUPPLY_VERDICT"],
    )
    publish(OUT / "STAGE_B01_RECEIPT.json", receipt)
    sums = OUT / "SHA256SUMS"
    artifacts = [p for p in sorted(OUT.rglob("*")) if p.is_file() and p != sums]
    assert not any(p.suffix == ".part" for p in artifacts)
    sums.write_text(
        "".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in artifacts), encoding="utf-8"
    )
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert sha(OUT / name) == digest
    print(
        json.dumps(dict(audit=audit, os=receipt["os_verdict"], supply=receipt["supply_verdict"])),
        flush=True,
    )


if __name__ == "__main__":
    main()
