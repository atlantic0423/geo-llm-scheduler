"""Reduce the frozen Gate 2 evidence to its paired, family-wise stop decision."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import mean, median
from typing import Any

from run_order_b_gate2 import ALPHA, BASE, MATERIAL, OUT, SEEDS
from run_order_b_stage_b0 import HERE, publish, sha
from run_order_b_stage_b02 import git, read

from geo_llm_scheduler.utils.numeric import TOL

COMPARISONS = ("l2_128", "l2_256", "l2_512", "portfolio_128", "portfolio_256", "portfolio_clock")
PRIMARY = ("portfolio_128", "portfolio_clock")
GO = "GATE2_GO_LOCAL_OS_LEARNING"
STOP = "GATE2_USE_SHORT_L2_AND_UPGRADE_T1"


def _bill(row: dict[str, Any] | None) -> float | None:
    return None if row is None else float(row["bill"])


def _smallest(*values: float | None) -> float | None:
    return min((v for v in values if v is not None), default=None)


def _effect(teacher: float | None, base: float | None) -> dict[str, Any]:
    if base is None or teacher is None:
        return {
            "saving": None,
            "outcome": "both_no_solution"
            if base is teacher
            else ("recovery" if base is None else "lost_feasibility"),
        }
    saving = base - teacher
    side = (
        "win"
        if saving >= MATERIAL - TOL.cost
        else ("loss" if saving <= -MATERIAL + TOL.cost else "tie")
    )
    return {"saving": saving, "outcome": side}


def _pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    outcomes = [a["outcome"], b["outcome"]]
    savings = [a["saving"], b["saving"]]
    return {
        "saving": min(savings) if all(s is not None for s in savings) else None,
        "win_both": outcomes == ["win", "win"],
        "recovery_both": outcomes == ["recovery", "recovery"],
        "nonnegative_both": all(x in {"win", "tie", "recovery"} for x in outcomes),
        "outcomes": outcomes,
    }


def _family_effect(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    data = list(rows)
    n = sum(row["outcome"] in ("win", "loss") for row in data)
    wins = sum(row["outcome"] == "win" for row in data)
    p = None if not n else sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
    v = [x["saving"] for x in data if x["saving"] is not None]
    return {
        "outcomes": dict(Counter(row["outcome"] for row in data)),
        "n_sign": n,
        "wins": wins,
        "sign_test_p": p,
        "stable_wins": sum(row["stable"] and row["outcome"] == "win" for row in data),
        "positive_sum": sum(max(0.0, x) for x in v),
        "mean": mean(v) if v else None,
        "median": median(v) if v else None,
        "passes": p is not None
        and p <= ALPHA
        and sum(row["stable"] and row["outcome"] == "win" for row in data) >= 3,
    }


def _category(edit: str) -> str:
    if edit.startswith("move_block_"):
        return "move_block_2_6" if edit != "move_block_1" else "insert"
    return edit


def _edits(trace: list[dict[str, Any]], base: float | None) -> dict[str, Any]:
    def small(row: dict[str, Any]) -> dict[str, Any]:
        winner = float(row["winner"]["bill"])
        previous = _bill(row["previous"])
        return {
            "step": row["step"],
            "wall_ms": row["wall_ms"],
            "lane": row["lane"],
            "kind": _category(row["edit"]),
            "actual_edit": row["edit"],
            "winner_bill": winner,
            "parent_bill": row["parent"]["bill"],
            "parent_flow": row["parent"]["flow"],
            "previous_incumbent_bill": previous,
            "incumbent_drop": None if previous is None else previous - winner,
        }

    drop = [
        row
        for row in trace
        if row["previous"] is not None
        and row["previous"]["bill"] - row["winner"]["bill"] > TOL.cost
        and (base is None or row["winner"]["bill"] < base - TOL.cost)
    ]
    first = next(
        (
            row
            for row in trace
            if base is None or base - row["winner"]["bill"] >= MATERIAL - TOL.cost
        ),
        None,
    )
    major = max(
        drop,
        key=lambda row: (row["previous"]["bill"] - row["winner"]["bill"], -row["step"]),
        default=None,
    )
    return {
        "first_material": None if first is None else small(first),
        "largest_drop": None if major is None else small(major),
    }


def _cell(result: dict[str, Any], role: dict[str, Any]) -> dict[str, Any]:
    raw = result["cells"][role["ms_sha256"]]
    by_seed: dict[str, dict[str, Any]] = {}
    for seed in SEEDS:
        item = raw["seeds"][str(seed)]
        rules = _bill(raw["rules_winner"])
        k16 = [_bill(group["winner"]) for group in item["noise"]]
        noise = _smallest(*k16)
        l2 = {
            f"l2_{n}": _bill(item["l2"]["prefixes"][str(n)]["winner"])
            for n in (128, 256, 512, 1024)
        }
        teacher = l2["l2_1024"]
        clock = _bill(item["matched"]["winner"])
        refs = {
            **{k: l2[k] for k in ("l2_128", "l2_256", "l2_512")},
            "portfolio_128": _smallest(rules, noise, l2["l2_128"]),
            "portfolio_256": _smallest(rules, noise, l2["l2_256"]),
            "portfolio_clock": _smallest(rules, noise, clock),
        }
        by_seed[str(seed)] = {
            "teacher": teacher,
            "rules": rules,
            "k16_groups": k16,
            "l2": l2,
            "matched": clock,
            "refs": refs,
            "effects": {name: _effect(teacher, base) for name, base in refs.items()},
            "edits": {name: _edits(item["l2"]["trace"], base) for name, base in refs.items()},
        }
    paired = {}
    for tag in COMPARISONS:
        seed_rows = [by_seed[str(seed)] for seed in SEEDS]
        effects = _pair(seed_rows[0]["effects"][tag], seed_rows[1]["effects"][tag])
        edit_hits = [row["edits"][tag]["first_material"] for row in seed_rows]
        effects["stable_edit"] = bool(effects["win_both"] and all(x is not None for x in edit_hits))
        effects["same_edit_kind"] = effects["stable_edit"] and (
            edit_hits[0]["kind"] == edit_hits[1]["kind"]
        )
        paired[tag] = effects
    return {**role, "by_seed": by_seed, "paired": paired}


def _instance_effect(cells: list[dict[str, Any]], comparison: str, depth: int) -> dict[str, Any]:
    # A pair belongs to a single MS, even if the other online MS has better absolute cost.
    paired = [row["paired"][comparison] for row in cells if row["online_rank"] <= depth]
    wins = [r for r in paired if r["win_both"]]
    costs = [r for r in paired if r["saving"] is not None]
    if wins:
        win = max(wins, key=lambda row: row["saving"])
        return {"outcome": "win", "saving": win["saving"], "stable": win["stable_edit"]}
    if costs:
        worst = min(costs, key=lambda row: row["saving"])
        return {
            "outcome": "loss" if worst["saving"] <= -MATERIAL + TOL.cost else "tie",
            "saving": min(worst["saving"], MATERIAL),
            "stable": False,
        }
    return {
        "outcome": "recovery" if any(r["recovery_both"] for r in paired) else "unpriced",
        "saving": None,
        "stable": False,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use one paired unit per instance, with fixed online depth and no post hoc sample filters."""
    instances = []
    for row in rows:
        roles: dict[str, dict[str, Any]] = {}
        for role in row["roles"]:
            roles.setdefault(role["ms_sha256"], _cell(row, role))
        instances.append(
            {
                "family": row["sample"]["family"],
                "opaque": row["sample"]["opaque"],
                "jobs": row["sample"]["jobs"],
                "cap": row["online_cap"],
                "roles": row["roles"],
                "cells": list(roles.values()),
                "same_ms": row["same_ms"],
                "repair_moves": row["repair"]["b_moves"],
            }
        )
    panels = {}
    for depth in (1, 2, 7):
        panel: dict[int, Any] = {}
        for family in sorted({r["family"] for r in instances}):
            selected = [r for r in instances if r["family"] == family]
            panel[family] = {
                tag: _family_effect(_instance_effect(r["cells"], tag, depth) for r in selected)
                for tag in COMPARISONS
            }
        panels[depth] = panel
    families = panels[2]
    leave = max(
        families, key=lambda family: (families[family][PRIMARY[0]]["positive_sum"], -family)
    )
    pass_families = [
        f for f, values in families.items() if all(values[tag]["passes"] for tag in PRIMARY)
    ]
    remaining = [f for f in pass_families if f != leave]
    return {
        "instances": instances,
        "family_depth_1_2_all": panels,
        "largest_positive_contributor": leave,
        "passing_families": pass_families,
        "passing_without_largest": remaining,
        "verdict": GO if len(remaining) >= 2 else STOP,
    }


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def aggregate(data: list[dict[str, Any]], analysis: dict[str, Any]) -> dict[str, Any]:
    """Describe standalone K16 groups, actual clocks and audit coverage."""
    per_family = {}
    for family in sorted({r["sample"]["family"] for r in data}):
        rows = [r for r in data if r["sample"]["family"] == family]
        online = [
            row["cells"][key]
            for row in rows
            for key in {role["ms_sha256"] for role in row["roles"] if role["online"]}
        ]
        per_family[family] = per_family_rows(
            online,
            [r for r in analysis["instances"] if r["family"] == family],
        )
    online = [
        row["cells"][key]
        for row in data
        for key in {role["ms_sha256"] for role in row["roles"] if role["online"]}
    ]
    overall = per_family_rows(online, analysis["instances"])
    records = [r["pool_audit"] for r in data] + [
        c["audit"] for r in data for c in r["cells"].values()
    ]
    return {
        "overall": overall,
        "families": per_family,
        "audit": {
            "exact": sum(r["exact"] for r in records),
            "replay": sum(r["replay"] for r in records),
            "native_abs_max": max(r["maximum"] for r in records),
        },
        "same_ms_count": sum(r["same_ms"] for r in data),
        "repair_moved_count": sum(r["repair"]["b_moves"] > 0 for r in data),
        "repair_hot_ms": _stats([r["repair"]["hot_call_ms"] for r in data]),
        "repaired_online": sum(r["roles"][1]["online"] for r in data),
        "new_repaired_online": sum(r["roles"][1]["online"] and not r["same_ms"] for r in data),
        "unique_skeleton_runs": sum(len(r["cells"]) for r in data),
    }


def per_family_rows(
    online: list[dict[str, Any]], instances: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize real standalone proposal groups and paired online comparisons."""
    seeds = [seed for row in online for seed in row["seeds"].values()]
    groups = [g for seed in seeds for g in seed["noise"]]
    bills = [g["winner"]["bill"] for g in groups if g["winner"] is not None]
    group_slots = {}
    for seed_name in SEEDS:
        for j in range(2):
            slot = [row["seeds"][str(seed_name)]["noise"][j] for row in online]
            slot_bills = [row["winner"]["bill"] for row in slot if row["winner"] is not None]
            group_slots[f"{seed_name}/{j + 1}"] = {
                "groups": len(slot),
                "no_solution": len(slot) - len(slot_bills),
                "bill": _stats(slot_bills),
            }
    roles = [row for instance in instances for row in instance["cells"] if row["online"]]
    paired_counts = {}
    edit_types = {}
    all_roles = [row for instance in instances for row in instance["cells"]]
    for tag in COMPARISONS:
        paired_counts[tag] = {
            "online_win_both": sum(r["paired"][tag]["win_both"] for r in roles),
            "all_win_both": sum(r["paired"][tag]["win_both"] for r in all_roles),
            "online_recovery_both": sum(r["paired"][tag]["recovery_both"] for r in roles),
            "all_recovery_both": sum(r["paired"][tag]["recovery_both"] for r in all_roles),
        }
        moves = [
            seed["edits"][tag]
            for row in all_roles
            if row["paired"][tag]["win_both"]
            for seed in row["by_seed"].values()
        ]
        edit_types[tag] = {
            method: dict(Counter(m[method]["kind"] for m in moves if m[method] is not None))
            for method in ("first_material", "largest_drop")
        }
        edit_types[tag]["largest_drop_steps"] = _stats(
            [m["largest_drop"]["step"] for m in moves if m["largest_drop"] is not None]
        )
        edit_types[tag]["first_material_steps"] = _stats(
            [m["first_material"]["step"] for m in moves if m["first_material"] is not None]
        )
        edit_types[tag]["same_first_kind_pairs"] = sum(
            row["paired"][tag]["same_edit_kind"] for row in all_roles
        )
    savings = {}
    for tag in (*PRIMARY, "portfolio_256"):
        covered = [
            (seed["rules"], seed["refs"][tag], seed["teacher"])
            for row in roles
            for seed in row["by_seed"].values()
            if seed["rules"] is not None
            and seed["teacher"] is not None
            and seed["rules"] - seed["teacher"] > TOL.cost
        ]
        available = [
            (rules, short, teacher) for rules, short, teacher in covered if short is not None
        ]
        total = sum(rules - teacher for rules, _, teacher in available)
        savings[tag] = {
            "paired_n": len(available),
            "portfolio_capture": None
            if not total
            else sum(min(rules - short, rules - teacher) for rules, short, teacher in available)
            / total,
        }
    return {
        "online_skeletons": len(online),
        "group_n": len(groups),
        "k16_no_solution": len(groups) - len(bills),
        "k16_bill": _stats(bills),
        "k16_by_seed_group": group_slots,
        "k16_ms": _stats([g["ms"] for g in groups]),
        "neural_proxy_ms": _stats([g["neural_k16_proxy_ms"] for g in groups]),
        "fixed_ms": {
            str(cut): _stats([x["l2"]["prefixes"][str(cut)]["ms"] for x in seeds])
            for cut in (128, 256, 512, 1024)
        },
        "matched_ms": _stats([x["matched"]["wall_ms"] for x in seeds]),
        "matched_scores": _stats([x["matched"]["completed_on_time"] for x in seeds]),
        "matched_deadline_ms": _stats([x["matched"]["deadline_ms"] for x in seeds]),
        "paired": paired_counts,
        "edits": edit_types,
        "rule_gain_capture": savings,
    }


def _fmt(v: float | None, places: int = 3) -> str:
    return "无" if v is None else f"{v:.{places}f}"


def _report(receipt: dict[str, Any]) -> str:
    a, g, t = (receipt[key] for key in ("analysis", "aggregate", "handoff"))
    overall = g["overall"]
    families = a["family_depth_1_2_all"][2]
    left = ", ".join(f"F{f:02}" for f in a["passing_without_largest"]) or "无"
    lines = [
        "# 门禁 2｜OS 可学性、短 L2 成本与 T1 交接",
        "",
        f"**{a['verdict']}**",
        "",
        f"主判据剔除最大贡献家族 F{a['largest_positive_contributor']:02} 后，通过家族为 {left}。",
        f"24 例均为 200 任务。两角色共 48 格，去重后实际运行 {g['unique_skeleton_runs']} 个 MS，"
        f"在线队列前两名覆盖 {overall['online_skeletons']} 个不同的实例–MS 对。",
        f"修复改变 {g['repair_moved_count']}/24 个 MS，其中 {g['new_repaired_online']}/24 "
        f"是进入前两名的新 MS。{g['same_ms_count']}/24 为同一 MS。",
        "",
        "## OS 可学性与短 L2 替代成本",
        "",
        "各家族按 opaque ID 排序，排除前一轮抽查使用的前四个 200 任务实例，再取随后六个。"
        "候选 MS 来自该实例冻结训练骨架。在线精英队列只按原候选和插入的破墙 MS 的 EST 前沿层、"
        "最快 EST Flow、账单及 MS 元组排序。原骨架从 rule_mid 第五步与 BILL4 组中选。"
        "共同上限取六个冻结原候选中的最快 EST Flow 的 1.05 倍。前一轮的 cap 和本轮任何对照结果均不参与选队。",
        "",
        "十四规则与原见证为共同起点。同一 MS 用 41001、41002 两条独立提议流。固定 L2 预算从同一条"
        "冻结轨迹读取前缀。每种子跑两组独立 K16，每组包含零偏置的 window_8。下面的 K16 分布每组贡献"
        "一个紧档最优账单，空组另计。组合对照逐种子取十四规则、该种子两组 K16 和对应 L2 的较低账单，"
        "因此比单次部署 K16 更强。单组数据和逐种子结果在回执与原始格文件中。",
        "",
        "| 家族 | 在线 MS | K16 无解/组 | 可行组均值/中位账单 元 | K16 中位 ms | 编码＋K16 中位 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family, group in g["families"].items():
        bill = group["k16_bill"]
        lines.append(
            f"| F{family:02} | {group['online_skeletons']} | {group['k16_no_solution']}/{group['group_n']} | "
            f"{_fmt(bill['mean'])} / {_fmt(bill['median'])} | {_fmt(group['k16_ms']['median'], 2)} | "
            f"{_fmt(group['neural_proxy_ms']['median'], 2)} |"
        )
    lines.extend(
        [
            "",
            "| K16 种子/组号 | 无解/组 | 有解组账单均值/中位 元 |",
            "|---|---:|---:|",
            *(
                f"| {key} | {slot['no_solution']}/{slot['groups']} | "
                f"{_fmt(slot['bill']['mean'])} / {_fmt(slot['bill']['median'])} |"
                for key, slot in overall["k16_by_seed_group"].items()
            ),
            "",
            "| 搜索 | 热态墙钟中位 ms | 墙钟范围 ms |",
            "|---|---:|---:|",
        ]
    )
    for n, stat in overall["fixed_ms"].items():
        lines.append(
            f"| 固定 L2-{n} | {_fmt(stat['median'], 2)} | {_fmt(stat['min'], 2)}–{_fmt(stat['max'], 2)} |"
        )
    ms = overall["matched_ms"]
    rounds = overall["matched_scores"]
    lines.extend(
        [
            f"| 等墙钟 L2 | {_fmt(ms['median'], 2)} | {_fmt(ms['min'], 2)}–{_fmt(ms['max'], 2)} |",
            "",
            f"等墙钟 L2 的限时内完成评分数中位为 {_fmt(rounds['median'], 1)}，"
            f"范围 {rounds['min']}–{rounds['max']}。"
            "每种子的实际截止取其两次 K16 热评分与真实冻结编码器加标量投影代理的合计延迟中位数。"
            "EST 特征构造、候选池评分、独立认证和报告不计入搜索热态；近硬 cap 的即时认证计入。"
            "最后一批评分允许返回，预算外的赢家不计入等墙钟成果。固定 L2-128 实测和等时组均用于门禁。",
            "",
            "| 家族 | 组合 L2-128 双种子实质赢例 / p | 等墙钟组合 赢例 / p | 组合 L2-256 赢例 / p | "
            "L2-128 / 256 单独对照的在线双种子赢格 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for family, items in families.items():
        pair = g["families"][family]["paired"]
        cells = "/".join(str(pair[k]["online_win_both"]) for k in ("l2_128", "l2_256"))
        val = " | ".join(
            f"{items[k]['wins']}/6 · {_fmt(items[k]['sign_test_p'], 4)}"
            for k in ("portfolio_128", "portfolio_clock", "portfolio_256")
        )
        lines.append(f"| F{family:02} | {val} | {cells} |")
    lines.extend(
        [
            "",
            "同一 MS 两种子均至少节省 0.02 元才计实质账单赢格。实例是统计单位，"
            "在线格出现赢格时取其中较保守的双种子差，其余实例保留最不利的有效差。"
            "可行性恢复单列，货币差缺失时不填零。家族使用单侧精确符号检验，"
            "实质打平和不可定价配对不进检验，p 值为门禁用未校正结果。"
            "两个主对照都需 p ≤ 0.05 且至少三例双种子找到有限局部编辑。单家族仅六例，"
            "此门用于决定训练投资，跨分布泛化仍需独立验证。",
            f"最大贡献家族 F{a['largest_positive_contributor']:02} 的实质余额集中度、"
            "去掉该家族后的过线家族数以及前一名和全队列的敏感性结果均在回执。",
            "",
            "| 对照 | 两种子实质余额格 在线/全部 | 两种子可行性恢复 在线/全部 | "
            "最大单步降费类型 插入/同机交换/短块 | 最大降费步骤中位 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in COMPARISONS:
        pair = overall["paired"][key]
        ed = overall["edits"][key]
        kind = ed["largest_drop"]
        counts = "/".join(
            str(kind.get(x, 0)) for x in ("insert", "swap_same_machine", "move_block_2_6")
        )
        lines.append(
            f"| {key} | {pair['online_win_both']}/{pair['all_win_both']} | "
            f"{pair['online_recovery_both']}/{pair['all_recovery_both']} | {counts} | "
            f"{_fmt(ed['largest_drop_steps']['median'], 1)} |"
        )
    capture = overall["rule_gain_capture"]
    cap_rates = "、".join(
        f"{k} {_fmt(None if v['portfolio_capture'] is None else 100 * v['portfolio_capture'], 1)}%"
        for k, v in capture.items()
    )
    audit = g["audit"]
    lines.extend(
        [
            "",
            f"在规则和教师均有紧档解且教师获得正节费的在线种子格，短组合吃掉的教师节费比例为 {cap_rates}。"
            "各组原始缺失保留在回执。"
            f"独立 SSGS 重放 {audit['replay']} 次，exact 评价 {audit['exact']} 次，"
            f"原生与 exact 最大绝对误差 {audit['native_abs_max']:.3g}。"
            "回执保留每个硬 incumbent 的父见证、编辑类型、评分序号、通道，"
            "以及首次跨过实质线和最大降费的相应序号。尾部截成一项的短块按插入统计。",
            "",
            "## OS → T1 槽 0 交接",
            "",
            "两个 B0.2 1.05× 见证的 MS、顺序和 starts 逐位重放。特征与锚点从该合法 OS 排程重建。"
            "裸零动作复现 starts，但可能重新排 commit order，"
            "研究原型使用既有固定端点在槽 0 保留完整 OS 顺序。",
            "错误重置臂仅加入 EST 锚定的 K20，直接并联额外加入同一 OS 见证，真串联使用 OS 锚定的 K20。"
            "三臂共用同 MS 的 EST 前沿和同一归一化框。历史 v2 冻结档案与其共同参考框是第二个背景，"
            "两个探针都沿用各自 B0.2 冻结 1.05× cap。",
            "",
            "| 实例 | OS 槽 0 逐比特 | 错误重置 元 / HV | 直接并联 元 / HV | 真串联 元 / HV | 串联对并联 ΔHV | "
            "历史共用档案 ΔHV 串联对并联 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for case in t["rows"]:
        arms = case["local_comparison"]["arms"]
        values = " | ".join(
            f"{_fmt(arms[k]['bill_1_05'], 6)} / {_fmt(arms[k]['hv'], 6)}"
            for k in ("wrong_reset", "parallel", "serial")
        )
        delta = case["historical_comparison"]["arms"]["serial"]["delta_hv_vs_parallel"]
        lines.append(
            f"| {case['case']} | 通过、目标差 0 | {values} | "
            f"{_fmt(arms['serial']['delta_hv_vs_parallel'], 6)} | {_fmt(delta, 6)} |"
        )
    lines.extend(
        [
            "",
            "| 实例 | OS/EST 特征 ms | OS/EST 本次 K20 ms | OS/EST 独立 exact ms | "
            "裸零动作 starts/顺序 / 固定端点额外 ms |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for case in t["rows"]:
        a1, a0 = case["serial_k20"], case["reset_k20"]
        lines.append(
            f"| {case['case']} | {case['serial_feature_ms']:.2f} / {case['reset_feature_ms']:.2f} | "
            f"{a1['policy_ms']:.2f} / {a0['policy_ms']:.2f} | {a1['exact_ms']:.2f} / {a0['exact_ms']:.2f} | "
            f"{a1['raw_zero_starts_bitwise']}/{a1['raw_zero_order_matches']} / "
            f"{a1['endpoint_pin_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "T1 的非零动作是 timing-only，按保存的 starts 独立 exact 评价。"
            "槽 0 和两个 B0.2 原始见证另外用 SSGS 重放。历史框外无法形成正面积的点不进入 HV 积分。",
            "",
            "## 交付验收",
            "",
            f"基线 `{BASE[:7]}`，研究提交 `{receipt['commit']}`。"
            "固定逻辑核 4，OpenMP、BLAS、NumExpr、Numba、Torch 均配置单线程。"
            "训练、验证、盲测与真实轨迹的访问边界以回执的样本清单为准。",
            "",
            "逐例/逐种子对照见回执的 analysis.instances，"
            "全量见证和邻域账本见 cases，T1 全部候选见 OS_T1_HANDOFF.json。",
            f"质量门回执状态为 {receipt['quality']['status'] if receipt['quality'] else '待装订'}。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Publish a report plus a receipt linking the sealed inputs and complete results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path)
    args = parser.parse_args()
    protocol = read(OUT / "PROTOCOL.json")
    paths = [OUT / "cases" / (sample["opaque"] + ".json") for sample in protocol["samples"]]
    data = [read(path) for path in paths]
    assert len(data) == 24 and all(
        row["sample"] == sample for row, sample in zip(data, protocol["samples"], strict=True)
    )
    decision = summarize(data)
    handoff = read(OUT / "OS_T1_HANDOFF.json")
    assert handoff["status"] == "complete" and len(handoff["rows"]) == 2
    receipt = {
        "status": "complete",
        "commit": git("rev-parse", "HEAD"),
        "base": BASE,
        "branch": git("branch", "--show-current"),
        "native_cpp_changed": bool(
            git(
                "diff",
                "--name-only",
                BASE,
                "HEAD",
                "--",
                "src/geo_llm_scheduler/neural_timing/native.cpp",
            )
        ),
        "protocol": protocol,
        "analysis": decision,
        "aggregate": aggregate(data, decision),
        "handoff": handoff,
        "quality": None if args.quality is None else read(args.quality),
        "evidence": {
            path.relative_to(OUT).as_posix(): sha(path)
            for path in [OUT / "PROTOCOL.json", OUT / "OS_T1_HANDOFF.json", *paths]
        },
        "reporting_source_sha256": sha(HERE / "scripts/order_b_gate2_summary.py"),
    }
    publish(OUT / "OS_LEARNABILITY_GATE_RECEIPT.json", receipt)
    report = _report(receipt)
    markers = tuple(chr(92) + token for token in "()[]")
    assert not any(marker in report for marker in markers)
    (OUT / "OS_LEARNABILITY_GATE_REPORT.md").write_text(report, encoding="utf-8")
    print(receipt["analysis"]["verdict"], flush=True)


if __name__ == "__main__":
    main()
