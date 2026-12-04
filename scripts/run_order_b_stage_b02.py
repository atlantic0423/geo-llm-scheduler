"""Run just the frozen public Dev Stage B0.2 V2.1 experiment."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any, cast

import numpy as np
from run_order_b_stage_b0 import DEV, HERE, HISTORY, RATIOS, ROOT, SEED, caps, publish, rng, sha
from run_order_b_stage_b01 import OUT as B01
from run_order_b_stage_b01 import PRIOR as B0
from run_order_b_stage_b01 import THREADS, git

from geo_llm_scheduler.domain.models import Genotype
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.order_b_conflict import ConflictRepair
from geo_llm_scheduler.neural_timing.order_b_metrics import Cell, _choose
from geo_llm_scheduler.neural_timing.order_b_os import (
    B01_PREFIXES,
    L0,
    L1,
    OrderAudit,
    OrderEngine,
    Witness,
    best_at,
    explore,
    rule_witnesses,
)
from geo_llm_scheduler.neural_timing.order_b_parity_decision import (
    CONTROLS,
    MAIN_CASES,
    Bills,
    decide,
    paired_gain,
    progress,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.numeric import TOL

BASE = "1d455ed548f1eb5d4e4143a9e3778a63f10b7803"
OUT = ROOT / "outputs/order_b_stage_b02_20261204"
RECEIPT = OUT / "STAGE_B02_RECEIPT.json"
CASES = ("F08_50", "F08_100", "F08_200", "F06_200", "F07_200", "F01_50")
DISCOVERY = ("F06_200", "F07_200", "F01_50")
NEGATIVE = ("F04_50", "F04_100", "F03_50")
MODES = {
    "static_balanced": (("static_a_only", True, False), ("static_ab", True, True)),
    "v2_frozen": (("v2_intra_b", False, True), ("v2_a_only", True, False), ("v2_ab", True, True)),
}
REFS = ("v2_frozen", "default_champ", "static_balanced")
REPEATS = 60

IMPLEMENTATION = (
    "机台与区域加和使用精确二进制整数台账，每次读取时换算为秒。排序键以 1 ns 量化"
    "作确定性比较。Phase A 每骨架统一至多接受 min(12, n_jobs) 步，目标同分按作业与目标机索引排序。",
    "择优扫描在 Numba 单线程编译路径执行。按每实例公共预计算和编译预热后计时，"
    "每个输入与模式重复 60 次，保留全部原始耗时并核对与 Python 参考返回完全一致。",
    "两次每骨架 15 次的计时试测已保留。短样本受个别长尾值影响，"
    "正式复测统一提高为每骨架 60 次，仍用每骨架 p95 小于 10 ms 作为验收门。",
    "3 池的资格按机台阶段定义，混用机只在各自池按实际 P 或 D 负载累计。"
    "5 轴诊断以 V2.1 有效容量计。",
    "同一实例和 MS 已存在冻结结果时复用冻结 L2 轨迹、规则、前缀与计数，"
    "对落入本轮的已保存规则及前缀赢家独立重放。冻结的边界认证沿用 B0.1 回执。",
    "主裁决按来源取硬档最小账单。拆单归因绑定该来源 L2 最优骨架及同种子或同角色的对照，"
    "同账单按起点 ID 破同分。另保留全体起点的配对。对照已能达到同账单或更低账单的见证视作同等或更好。",
    "非正历史缺口和非正净节费的比率记 NA。未找到可行见证时账单记 NA；"
    "0.02 元及相对门比较保留原始全精度，以成本容差吸收钱数相减的最后一位误差。",
)


def read(path: Path) -> Any:
    """Load a frozen or generated JSON artifact."""
    return json.loads(path.read_bytes())


def assign_core() -> None:
    """Bind and read back logical core 4 and require one thread per backend."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = ctypes.c_void_p
    api.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    api.GetProcessAffinityMask.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    )
    process = api.GetCurrentProcess()
    chosen, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not api.SetProcessAffinityMask(process, 16) or not api.GetProcessAffinityMask(
        process, ctypes.byref(chosen), ctypes.byref(system)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    assert chosen.value == 16
    assert all(os.environ.get(t) == "1" for t in THREADS)


def manifest(directory: Path) -> dict[str, str]:
    """Read an existing SHA256 manifest without changing the source directory."""
    return {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        )
    }


def verify(directory: Path, expected: dict[str, str], names: Iterable[str]) -> dict[str, str]:
    """Verify listed files without reading other campaign inputs."""
    actual = {name: sha(directory / name) for name in names}
    assert all(expected[name].lower() == digest.lower() for name, digest in actual.items())
    return actual


def key_ms(ms: MS) -> str:
    """Return a portable stable ID independent of source labels."""
    import hashlib

    return hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest()


def at_cap(item: dict[str, Any], ratio: float) -> dict[str, Any]:
    """Return the unique frozen hard-cap row at a given ratio."""
    return next(c for c in item["caps"] if c["ratio"] == ratio)


def rank_discovery(cells: list[Cell]) -> dict[str, Any]:
    """Keep the exact frozen selection evidence and its selected rule."""
    scores: list[dict[str, Any]] = []
    for name in L1:
        feasible = sum(c.l1[name] is not None for c in cells)
        savings = [
            c.l0 - cast(float, c.l1[name]) if c.l0 is not None and c.l1[name] is not None else 0.0
            for c in cells
        ]
        scores.append(
            dict(
                rule=name,
                feasible=feasible,
                median_saving=median(savings),
                median_ms=median(c.milliseconds[name] for c in cells),
            )
        )
    scores.sort(
        key=lambda x: (-x["feasible"], -x["median_saving"], x["median_ms"], L1.index(x["rule"]))
    )
    selected = _choose(cells)
    assert selected == scores[0]["rule"]
    return dict(rule=selected, rank=scores, unique=len(cells))


def freeze_rule(expected: dict[str, str]) -> dict[str, Any]:
    """Read only the three discovery cases and persist the rule before F08 reads."""
    files = verify(B01, expected, (f"cases/{case}.json" for case in DISCOVERY))
    discovery: dict[tuple[str, MS, float], tuple[Cell, dict[str, Any]]] = {}
    per_source: dict[str, list[Cell]] = {s: [] for s in MODES}
    for case in DISCOVERY:
        for row in read(B01 / "cases" / f"{case}.json")["rows"]:
            source = row["source"]
            if source not in MODES:
                continue
            item = at_cap(row, 1.05)
            c = Cell(
                case,
                source,
                1.05,
                item["l0"],
                item["l1"],
                row["milliseconds"],
                item["early"],
                item["full"],
            )
            per_source[source].append(c)
            ms = tuple(row["ms"])
            key = (case, ms, item["cap"])
            if key in discovery:
                prior, listed = discovery[key]
                assert c.l0 == prior.l0 and c.l1 == prior.l1
                listed["sources"].append(dict(source=source, roles=row["roles"]))
            else:
                discovery[key] = (
                    c,
                    dict(
                        case=case,
                        ms_sha256=key_ms(ms),
                        cap=item["cap"],
                        sources=[dict(source=source, roles=row["roles"])],
                        frozen_times_from=source,
                    ),
                )
    frozen = rank_discovery([value[0] for value in discovery.values()])
    frozen.update(
        cases=DISCOVERY,
        files=files,
        rows=[value[1] for value in discovery.values()],
        by_source={s: rank_discovery(v) for s, v in per_source.items()},
    )
    if RECEIPT.exists():
        assert read(RECEIPT)["lofo"] == json.loads(json.dumps(frozen))
    else:
        publish(RECEIPT, dict(status="rule_frozen_before_f08_scoring", lofo=frozen))
    return frozen


def physical(problem: ConflictRepair, ms: MS) -> dict[str, Any]:
    """Summarize assignments with the independent full axis calculation."""
    split = [j for j in range(problem.jobs) if ms[2 * j] != ms[2 * j + 1]]
    axes = problem.recompute(ms)
    return dict(
        splits=len(split),
        split_rate=len(split) / problem.jobs,
        kv_seconds=sum(float(problem.kv[j]) for j in split),
        peak_7=axes.peak,
        peak_5=axes.original_peak,
        machine_axes=axes.machine.tolist(),
        regional_pools=axes.pools.tolist(),
    )


def plan(case: str, old: dict[str, Any], negative: bool = False) -> dict[str, Any]:
    """Measure each repair mode and cross-check Python and compiled outputs."""
    problem = load_instance(DEV / f"{case}.json")
    compiled = ConflictRepair(problem, compiled=True)
    reference = ConflictRepair(problem)
    origins = [row for row in old["rows"] if row["source"] in MODES]
    first = tuple(origins[0]["ms"])
    compiled.repair(first, allow_a=True, allow_b=True)  # Exclude JIT and first-call loading.
    sources: list[dict[str, Any]] = []
    for row in origins:
        ms = tuple(row["ms"])
        origin = f"{row['source']}:{'+'.join(row['roles'])}"
        original = physical(reference, ms)
        for source, a, b in MODES[row["source"]]:
            ref = reference.repair(ms, allow_a=a, allow_b=b)
            values = []
            for _ in range(REPEATS):
                start = perf_counter_ns()
                result = compiled.repair(ms, allow_a=a, allow_b=b)
                values.append((perf_counter_ns() - start) / 1e6)
                assert result == ref, (case, origin, source, result, ref)
            after = physical(reference, result.ms)
            assert result.b_moves == after["splits"] - original["splits"]
            if b and not a:
                regions = compiled.regions
                assert all(regions[x] == regions[y] for x, y in zip(ms, result.ms, strict=True))
            if negative:
                assert after["splits"] == original["splits"] and result.b_moves == 0
            sources.append(
                dict(
                    source=source,
                    origin=origin,
                    roles=row["roles"],
                    input_ms_sha256=key_ms(ms),
                    ms_sha256=key_ms(result.ms),
                    ms=result.ms,
                    before=original,
                    after=after,
                    extra_splits=result.b_moves,
                    rolled_back_splits=result.b_rolled_back,
                    a_moves=result.a_moves,
                    a_limit_reached=result.a_limit_reached,
                    peak_drop_7=original["peak_7"] - after["peak_7"],
                    peak_drop_5=original["peak_5"] - after["peak_5"],
                    ms_samples=values,
                    median_ms=median(values),
                    p95_ms=float(np.percentile(values, 95)),
                    max_ms=max(values),
                )
            )
    values = [v for row in sources for v in row["ms_samples"]]
    output = dict(
        case=case,
        negative_control=negative,
        unique_origins=len(origins),
        sources=sources,
        repair_timing=dict(
            n=len(values),
            median_ms=median(values),
            p95_ms=float(np.percentile(values, 95)),
            max_ms=max(values),
            a_limit_reached=sum(row["a_limit_reached"] for row in sources),
            accepted=all(row["p95_ms"] < 10 for row in sources),
        ),
    )
    return output


def minimum(values: Iterable[float | None]) -> float | None:
    """Return the best witnessed bill, ignoring missing witnesses."""
    return min((v for v in values if v is not None), default=None)


def _witness_bill(w: Witness | None) -> float | None:
    return w.bill if w is not None else None


def _replay_frozen(
    engine: OrderEngine, ms: MS, row: dict[str, Any], counter: dict[str, int]
) -> None:
    genotype = Genotype(ms, tuple(o // 2 for o in row["order"]))
    schedule = decode(engine.problem, genotype)
    assert schedule.starts == tuple(row["starts"])
    result = evaluate(engine.problem, genotype, schedule)
    assert result.feasible and (
        result.flow,
        result.bill,
        result.tou,
        tuple(result.demand),
        schedule.horizon(engine.problem),
    ) == (row["flow"], row["bill"], row["tou"], tuple(row["demand"]), row["horizon"])
    counter["frozen_replays"] += 1


def evaluate_case(
    case: str, old: dict[str, Any], setup: dict[str, Any], table: dict, selected: str
) -> dict[str, Any]:
    """Score each produced (MS, cap) once and certify all retained witnesses."""
    engine = OrderEngine(load_instance(DEV / f"{case}.json"))
    audit = OrderAudit()
    reads = dict(frozen_replays=0, frozen_cells=0, new_cells=0, native_scores=0)
    old_by_ms = {tuple(r["ms"]): r for r in reversed(old["rows"])}
    sources: dict[MS, list[dict[str, str]]] = {}
    for row in setup["sources"]:
        sources.setdefault(tuple(row["ms"]), []).append(
            dict(source=row["source"], origin=row["origin"])
        )
    output: dict[str, dict[float, dict[str, Any]]] = {}
    for ms, mapping in sources.items():
        identity = key_ms(ms)
        previous = old_by_ms.get(ms)
        if previous is None:
            rules, costs = rule_witnesses(engine, ms, audit)
            legal = [r for r in rules.values() if r is not None]
            rules_json = {
                name: asdict(row) if row is not None else None for name, row in rules.items()
            }
        else:
            rules_json, costs = previous["rules"], previous["milliseconds"]
            for w in rules_json.values():
                if w is not None:
                    _replay_frozen(engine, ms, w, reads)
        output[identity] = {}
        for ratio in RATIOS:
            hard = table[(case, "v2", ratio)]["cap_s"]
            assert hard is not None and table[(case, "default", ratio)]["cap_s"] == hard
            if previous is not None:
                cell = at_cap(previous, ratio).copy()
                assert cell["cap"] == hard
                for info in cell["prefixes"].values():
                    win = info["winner"]
                    if win is not None:
                        _replay_frozen(engine, ms, win, reads)
                        assert win["flow"] <= hard + TOL.time
                reads["frozen_cells"] += 1
                cell["provenance"] = "B01_frozen"
            else:
                prefixes = {}

                def prefix(requested: int, used: int, w: Witness | None, digest: str) -> None:
                    certified = None if w is None else audit.certify(engine, ms, w)
                    assert certified is None or certified.flow <= hard + TOL.time
                    prefixes[str(requested)] = dict(
                        n=used,
                        digest=digest,
                        bill=_witness_bill(certified),
                        winner=asdict(certified) if certified is not None else None,
                    )

                run = explore(
                    engine,
                    ms,
                    legal,
                    hard,
                    rng(case, "l2", ms, ratio),
                    audit,
                    extra_prefixes=B01_PREFIXES,
                    on_prefix=prefix,
                )
                assert tuple(map(int, prefixes)) == B01_PREFIXES
                ledger = asdict(run)
                del ledger["early"], ledger["full"]
                l0 = _witness_bill(best_at([w for w in legal if w.rule in L0], hard))
                l1 = {
                    name: _witness_bill(best_at([w for w in legal if w.rule == name], hard))
                    for name in L1
                }
                cell = dict(
                    ratio=ratio,
                    cap=hard,
                    l0=l0,
                    l1=l1,
                    prefixes=prefixes,
                    search=ledger,
                    early=prefixes["4096"]["bill"],
                    full=prefixes["8192"]["bill"],
                    provenance="B02_new",
                )
                reads["new_cells"] += 1
                reads["native_scores"] += run.completed
            cell.update(
                case=case,
                ms=ms,
                ms_sha256=identity,
                sources=mapping,
                rules=rules_json,
                rule_ms=costs,
                lofo=minimum((cell["l0"], cell["l1"][selected])),
                portfolio=minimum((cell["l0"], *cell["l1"].values())),
                status="no_feasible_witness" if cell["full"] is None else "feasible_witness",
            )
            cell["prefix_complete"] = {
                k: data["n"] == int(k) for k, data in cell["prefixes"].items()
            }
            for q in cell["prefixes"].values():
                assert q["bill"] is None or q["winner"]["flow"] <= hard + TOL.time
            publish(OUT / "cells" / case / f"{identity}_{ratio:g}.json", cell)
            output[identity][ratio] = cell
    assert audit.maximum == 0.0 and audit.exact == audit.replay
    return dict(
        data=output,
        audit={**asdict(audit), **reads},
        per_case_unique=len(output),
        per_case_before=len(setup["sources"]),
    )


def _bills(row: dict[str, Any], selected: str) -> Bills:
    return Bills(
        row["early"],
        row["full"],
        minimum((row["l0"], row["l1"][selected])),
        minimum((row["l0"], *row["l1"].values())),
    )


def _snapshot(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("l0", "l1", "early", "full", "cap")} | {
        "prefixes": {n: v["bill"] for n, v in row["prefixes"].items()},
        "actual": {n: v["n"] for n, v in row["prefixes"].items()},
    }


def summarize_case(
    case: str,
    old: dict[str, Any],
    plan_data: dict[str, Any],
    measured: dict[str, Any],
    table: dict,
    lofo: dict[str, Any],
) -> dict[str, Any]:
    """Pair each seed or frozen role and aggregate bills per source and cap."""
    old_roles = {
        f"{x['source']}:{'+'.join(x['roles'])}": x for x in old["rows"] if x["source"] in REFS
    }
    by_source: dict[str, list[dict[str, Any]]] = {}
    origin_index = {}
    for entry in plan_data["sources"]:
        by_source.setdefault(entry["source"], []).append(entry)
        origin_index[entry["source"], entry["origin"]] = entry
    selected = lofo["rule"]
    data = measured["data"]
    sources = {}
    for ratio in RATIOS:
        h = table[case, "v2", ratio]["bill"]
        default = table[case, "default", ratio]["bill"]
        gap = None if h is None or default is None else h - default
        ref_rows: dict[str, list[dict[str, Any]]] = {
            source: [
                _snapshot(at_cap(r, ratio)) for r in old_roles.values() if r["source"] == source
            ]
            for source in REFS
        }
        refs: dict[str, dict[str, Any]] = {
            source: dict(
                full=minimum(r["full"] for r in rows),
                feasible=sum(r["full"] is not None for r in rows),
                cells=rows,
            )
            for source, rows in ref_rows.items()
        }
        hb = refs["v2_frozen"]["full"]
        comparisons = {}
        for source, members in by_source.items():
            distinct = {r["ms_sha256"] for r in members}
            rows = [data[k][ratio] for k in sorted(distinct)]
            best_lofo = minimum(r["lofo"] for r in rows)
            port = minimum(r["portfolio"] for r in rows)
            prefixes = {
                str(n): minimum(r["prefixes"][str(n)]["bill"] for r in rows) for n in B01_PREFIXES
            }
            o = prefixes["8192"]
            bills = Bills(prefixes["4096"], o, best_lofo, port)
            metrics = progress(bills, h, default)
            sens_source = "static_balanced" if source.startswith("static") else "v2_frozen"
            alternative = lofo["by_source"][sens_source]["rule"]
            sens = minimum(minimum((r["l0"], r["l1"][alternative])) for r in rows)
            physical_keys = ("splits", "split_rate", "kv_seconds")
            physical_stats = {
                key: median(r["after"][key] for r in members) for key in physical_keys
            } | {key: median(r[key] for r in members) for key in ("peak_drop_7", "peak_drop_5")}
            member_pairs = []
            pair = None
            best_origin = None
            if source in CONTROLS:
                control_source = CONTROLS[source]
                for entry in members:
                    origin = entry["origin"]
                    candidate = data[entry["ms_sha256"]][ratio]
                    if control_source == "v2_frozen":
                        control = at_cap(old_roles[origin], ratio)
                    else:
                        control_entry = origin_index[control_source, origin]
                        control = data[control_entry["ms_sha256"]][ratio]
                    signed = (_bills(candidate, selected), _bills(control, selected))
                    member_pairs.append(
                        dict(
                            origin=origin,
                            candidate=asdict(signed[0]),
                            control=asdict(signed[1]),
                            paired=asdict(paired_gain(*signed, gap))
                            if gap is not None and gap > 0
                            else None,
                        )
                    )
                feasible_pairs = [p for p in member_pairs if p["candidate"]["full"] is not None]
                if feasible_pairs:
                    best = min(feasible_pairs, key=lambda p: (p["candidate"]["full"], p["origin"]))
                    best_origin = best["origin"]
                    pair = best["paired"]
                    assert best["candidate"]["full"] == o
            comparisons[source] = dict(
                case=case,
                cap=rows[0]["cap"],
                n_before=len(members),
                n_unique=len(rows),
                feasible=sum(r["full"] is not None for r in rows),
                feasible_fraction=sum(r["full"] is not None for r in rows) / len(rows),
                l0=minimum(r["l0"] for r in rows),
                lofo=best_lofo,
                portfolio=port,
                selected_l1=minimum(r["l1"][selected] for r in rows),
                l1_portfolio=minimum(minimum(r["l1"].values()) for r in rows),
                sensitivity_rule=alternative,
                sensitivity_bill=sens,
                sensitivity_capture=progress(
                    Bills(bills.early, o, sens, port), h, default
                ).capture_lofo,
                prefixes=prefixes,
                **asdict(metrics),
                **physical_stats,
                l2_feasibility_rescue=o is not None and best_lofo is None,
                portfolio_feasibility_rescue=bills.portfolio_rescue,
                saving_vs_b01=None if o is None or hb is None else hb - o,
                l2_winner_paired_origin=best_origin,
                pair=pair,
                member_pairs=member_pairs,
            )
        sources[str(ratio)] = dict(
            archive_v2=h, archive_default=default, gap=gap, references=refs, sources=comparisons
        )
    return dict(
        case=case,
        input_sha256=old["input_sha256"],
        ratios=sources,
        audit=measured["audit"],
        per_case_unique=measured["per_case_unique"],
        per_case_before=measured["per_case_before"],
    )


def verdict(result: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the primary decision from just the two registered formal cases."""
    from geo_llm_scheduler.neural_timing.order_b_parity_decision import ClosedGap, PairedGain

    metrics: dict[str, dict[str, ClosedGap]] = {}
    paired: dict[str, dict[str, PairedGain]] = {}
    for entry in result:
        case = entry["case"]
        if case not in MAIN_CASES:
            continue
        for source, row in entry["ratios"]["1.05"]["sources"].items():
            metrics.setdefault(source, {})[case] = ClosedGap(
                **{key: row[key] for key in ClosedGap.__dataclass_fields__}
            )
            if row["pair"] is not None:
                paired.setdefault(source, {})[case] = PairedGain(**row["pair"])
    paired = {name: cases for name, cases in paired.items() if len(cases) == len(MAIN_CASES)}
    return asdict(decide(metrics, paired))


def main() -> None:
    """Freeze discovery first, verify provenance, then run the single-core campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    frozen_index = manifest(B01)
    lofo = freeze_rule(frozen_index)
    print(f"LOFO {lofo['rule']}  n={lofo['unique']}", flush=True)
    if args.freeze_only:
        return
    assign_core()
    assert not git("status", "--porcelain")
    head = git("rev-parse", "HEAD")
    assert git("merge-base", head, BASE) == BASE
    changes = git("diff", "--name-only", BASE, head).splitlines()
    assert changes and not any(path.endswith("native.cpp") for path in changes)
    expected = [f"cases/{name}.json" for name in CASES + NEGATIVE]
    hashes = verify(
        B01,
        frozen_index,
        ["RUN_IDENTITY.json", "STAGE_B01_RECEIPT.json", "STATIC_BALANCED_V2_MS.json", *expected],
    )
    prior = read(B01 / "RUN_IDENTITY.json")
    assert prior["commit"] == BASE
    b0_hashes = verify(
        B0,
        manifest(B0),
        ["RUN_IDENTITY.json", "STAGE_B0_RECEIPT.json", "STATIC_BALANCED_MS.json", *expected],
    )
    first = read(B0 / "RUN_IDENTITY.json")
    cap_hash = sha(HISTORY / "DEV30_FLOW_CAPS.csv")
    assert cap_hash == prior["cap_sha256"] == first["cap_sha256"]
    native = HERE / "build/order_b_native/_neural_timing.cp312-win_amd64.pyd"
    import _neural_timing  # type: ignore[import-not-found]

    assert Path(_neural_timing.__file__).resolve() == native.resolve()
    assert sha(native) == prior["native_sha256"] == first["native_sha256"]
    old = {name: read(B01 / "cases" / f"{name}.json") for name in CASES + NEGATIVE}
    inputs = {name: sha(DEV / f"{name}.json") for name in old}
    static = read(B01 / "STATIC_BALANCED_V2_MS.json")
    for name, summary in old.items():
        b0_case = read(B0 / "cases" / f"{name}.json")
        assert inputs[name] == summary["input_sha256"] == b0_case["input_sha256"]
        assert inputs[name] == prior["inputs"][name] == first["inputs"][name]
        b0_v2 = {tuple(r["roles"]): r["ms"] for r in b0_case["rows"] if r["source"] == "v2_frozen"}
        b01_v2 = {tuple(r["roles"]): r["ms"] for r in summary["rows"] if r["source"] == "v2_frozen"}
        assert b0_v2 == b01_v2
        seeds = {str(v["seed_slot"]): v["ms"] for v in static[name]}
        assert seeds == {
            seed: r["ms"]
            for r in summary["rows"]
            if r["source"] == "static_balanced"
            for seed in r["roles"]
        }
    identity = dict(
        commit=head,
        base=BASE,
        native_sha256=sha(native),
        cap_sha256=cap_hash,
        inputs=inputs,
        b0_files=b0_hashes,
        b01_files=hashes,
        b0_manifest=sha(B0 / "SHA256SUMS"),
        b01_manifest=sha(B01 / "SHA256SUMS"),
        cpu=[4],
        threads={t: os.environ[t] for t in THREADS},
        numba_threads=os.environ.get("NUMBA_NUM_THREADS"),
        python=sys.version.split()[0],
        numpy=np.__version__,
        numba=version("numba"),
        seed=SEED,
        prefixes=B01_PREFIXES,
        ratios=RATIOS,
        runner_sha256=sha(Path(__file__)),
    )
    run_id = OUT / "RUN_IDENTITY.json"
    if run_id.exists():
        assert read(run_id) == json.loads(json.dumps(identity))
    else:
        publish(run_id, identity)
    table: dict = caps()
    assert table["F08_100", "v2", 1.05]["cap_s"] == 107667.0
    assert table["F08_200", "v2", 1.05]["cap_s"] == 214221.0
    for name, entry in old.items():
        for row in entry["rows"]:
            for ratio in RATIOS:
                assert at_cap(row, ratio)["cap"] == table[name, "v2", ratio]["cap_s"]
    prepared = {}
    for case in (*NEGATIVE, *CASES):
        path = OUT / "repair" / f"{case}.json"
        item = read(path) if path.exists() else plan(case, old[case], negative=case in NEGATIVE)
        if not path.exists():
            publish(path, item)
        prepared[case] = item
        print(f"REPAIR {case} {item['repair_timing']}", flush=True)
    pilot_timings = {
        folder.name: {f.stem: read(f)["repair_timing"] for f in sorted(folder.glob("*.json"))}
        for folder in sorted(OUT.glob("repair_*_attempt"))
    }
    negative = sum(prepared[case]["unique_origins"] for case in NEGATIVE)
    assert negative == 26
    timing = {case: entry["repair_timing"] for case, entry in prepared.items()}
    performance_pass = all(t["accepted"] for t in timing.values())
    required_p95 = max(row["p95_ms"] for entry in prepared.values() for row in entry["sources"])
    if args.prepare_only:
        assert performance_pass, f"10 ms repair p95 not met: {required_p95:.3f}"
        return
    results = []
    for case in CASES:
        path = OUT / "cases" / f"{case}.json"
        if path.exists():
            result = read(path)
        else:
            print(f"SCORE {case}", flush=True)
            observed = evaluate_case(case, old[case], prepared[case], table, lofo["rule"])
            result = summarize_case(case, old[case], prepared[case], observed, table, lofo)
            publish(path, result)
        results.append(result)
        print(f"DONE {case} {result['audit']}", flush=True)
    decision = verdict(results)
    audit = {key: sum(c["audit"][key] for c in results) for key in results[0]["audit"]}
    audit["frozen_plus_new"] = audit["frozen_cells"] + audit["new_cells"]
    assert audit["maximum"] == 0 and audit["exact"] == audit["replay"]
    assert audit["frozen_plus_new"] == len(RATIOS) * sum(c["per_case_unique"] for c in results)
    for directory, filehashes, saved in (
        (B0, b0_hashes, identity["b0_manifest"]),
        (B01, hashes, identity["b01_manifest"]),
    ):
        assert sha(directory / "SHA256SUMS") == saved
        assert verify(directory, filehashes, filehashes) == filehashes
    qa = read(OUT / "QUALITY_GATES.json")
    assert qa["commit"] == head and qa["accepted"]
    assert not git("status", "--porcelain")
    receipt = dict(
        status="complete" if performance_pass else "performance_gate_failed",
        identity=identity,
        lofo=lofo,
        quality=qa,
        timing=timing,
        timing_pilots=pilot_timings,
        lead_p95_ms=required_p95,
        performance_pass=performance_pass,
        negative_origins=negative,
        audit=audit,
        decision=decision,
        adjustments=IMPLEMENTATION,
        frozen_outputs_verified=True,
    )
    from order_b02_reporting import report

    text = report(receipt, results)
    assert not re.search(r"\\[()[\]]", text)
    (OUT / "STAGE_B02_REPORT.md").write_text(text, encoding="utf-8")
    publish(OUT / "STAGE_B02_RESULTS.json", dict(receipt=receipt, cases=results))
    publish(RECEIPT, receipt)
    sums = OUT / "SHA256SUMS"
    units = [p for p in sorted(OUT.rglob("*")) if p.is_file() and p != sums]
    assert not any(f.suffix == ".part" for f in units)
    sums.write_text(
        "".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in units), encoding="utf-8"
    )
    assert len(verify(OUT, manifest(OUT), manifest(OUT))) == len(units)
    print(f"{receipt['status']} {decision['verdict']} {audit}", flush=True)


if __name__ == "__main__":
    main()
