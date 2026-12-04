"""Render the completed Stage B0.2 V2.1 evidence from certified result tables."""

from typing import Any


def _bill(value: float | None) -> str:
    return "NA" if value is None else f"{value:.6f}"


def _ratio(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2%}"


def _results(rows: list[dict[str, Any]], ratio: str) -> list[str]:
    lines = [
        "| 实例 | 来源 | 可行骨架 | L0 | LOFO L1 | L0+LOFO | 九规则 | 十四规则 | "
        "L2@1024 | @2048 | @4096 | @8192 | 历史闭合 | 较 B0.1 v2 节费 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in rows:
        r = case["ratios"][ratio]
        for source, m in r["sources"].items():
            bill = [_bill(m[k]) for k in ("l0", "selected_l1", "lofo", "l1_portfolio", "portfolio")]
            prefix = [_bill(v) for v in m["prefixes"].values()]
            fields = [
                case["case"],
                source,
                f"{m['feasible']}/{m['n_unique']}",
                *bill,
                *prefix,
                _ratio(m["closure"]),
                _bill(m["saving_vs_b01"]),
            ]
            lines.append("| " + " | ".join(fields) + " |")
    return lines


def report(receipt: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    """Build Markdown with the frozen control, timing, score and attribution evidence."""
    decision = receipt["decision"]
    audit = receipt["audit"]
    lofo = receipt["lofo"]
    ident = receipt["identity"]
    core = [r for r in cases if r["case"] in ("F08_100", "F08_200")]
    diagnostics = [r for r in cases if r not in core]
    lines = [
        "# 顺序 B Stage B0.2 V2.1",
        "",
        f"- 正式裁决 **{decision['verdict']}**。触发来源 {', '.join(decision['sources']) or '无'}。",
        f"- 单例达标 {decision['single_case'] or '无'}。",
        f"- 双例达标来源的未通过条件 {decision['reasons'] or '无'}。",
        "- 裁决仅覆盖本地公开开发例、指定修复邻域及 8,192 次评分上限。",
        f"- 研究提交 {ident['commit']}。逻辑核 4，单线程，Python {ident['python']}。",
        "",
        "## 正式 1.05× 硬档",
        "",
        "账单单位为元。表内每列均为该来源下的最低可行账单。可行率按唯一 MS 计，"
        "缺口闭合使用冻结归档，较 B0.1 节费使用同档 L2@8192。",
        "",
        *_results(core, "1.05"),
        "",
        "| 实例 | cap 秒 | 归档 v2 | 归档默认 | 历史缺口 | B0.1 v2 | B0.1 默认骨架 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in core:
        r = entry["ratios"]["1.05"]
        cap = next(iter(r["sources"].values()))["cap"]
        ref = r["references"]
        vals = [_bill(r[k]) for k in ("archive_v2", "archive_default", "gap")]
        vals += [_bill(ref[key]["full"]) for key in ("v2_frozen", "default_champ")]
        lines.append(f"| {entry['case']} | {cap:g} | " + " | ".join(vals) + " |")
    lines += [
        "",
        "| 实例 | 来源 | 捕获率 LOFO／十四规则 | 残余 LOFO／十四规则 | 4096→8192 尾占比 | "
        "收敛 | 配对起点 | 拆单净节费 | 净搜索增益 | 规则敏感性 |",
        "|---|---|---|---|---:|---|---|---:|---:|---|",
    ]
    for entry in core:
        for source, m in entry["ratios"]["1.05"]["sources"].items():
            pair = m["pair"] or {}
            rescue = "，L2 补齐" if m["portfolio_feasibility_rescue"] else ""
            control_bill = "补齐" if pair.get("bill_rescue") else _bill(pair.get("bill_delta"))
            unlock = (
                "独有补齐" if pair.get("unique_unlock_rescue") else _bill(pair.get("delta_unlock"))
            )
            lines.append(
                f"| {entry['case']} | {source} | {_ratio(m['capture_lofo'])}／"
                f"{_ratio(m['capture_port'])} | {_bill(m['resid_lofo'])}／{_bill(m['resid_port'])}"
                f"{rescue} | {_ratio(m['tail_fraction'])} | {'通过' if m['converged'] else '未过'} | "
                f"{m['l2_winner_paired_origin'] or 'NA'} | {control_bill} | {unlock} | "
                f"{m['sensitivity_rule']} {_bill(m['sensitivity_bill'])} |"
            )
    lines += [
        "",
        "## 物理特征及去重",
        "",
        "物理量按冻结起点统计中位数。下界降幅为输入减输出，单位为秒。"
        "同实例跨来源重合的骨架只计一次实际轨迹。",
        "",
        "| 实例 | 来源 | 来源内去重前→后 | 跨来源去重前→后 | 拆单数／率 | 总 KV 秒 | 7 轴降幅 | 5 轴降幅 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in cases:
        for source, m in entry["ratios"]["1.05"]["sources"].items():
            lines.append(
                f"| {entry['case']} | {source} | {m['n_before']}→{m['n_unique']} | "
                f"{entry['per_case_before']}→{entry['per_case_unique']} | {m['splits']:g}／"
                f"{_ratio(m['split_rate'])} | {m['kv_seconds']:g} | "
                f"{m['peak_drop_7']:.3f} | {m['peak_drop_5']:.3f} |"
            )
    for ratio, panel in (("1.05", diagnostics), ("1.02", cases), ("1.1", cases)):
        lines += ["", f"## {ratio}× 诊断档", "", *_results(panel, ratio)]
    lines += [
        "",
        "## 单核修复及独立认证",
        "",
        f"- F04_50、F04_100、F03_50 共 {receipt['negative_origins']} 个冻结起点零新增拆单。",
        f"- 单骨架最慢 p95 为 {receipt['lead_p95_ms']:.3f} ms。"
        f"10 ms 门{'通过' if receipt['performance_pass'] else '未通过'}。",
        f"- {audit['frozen_plus_new']} 个唯一 (MS, cap) 格，其中 {audit['new_cells']} 格新评估，"
        f"{audit['frozen_cells']} 格引用 B0.1。新增原生评分 {audit['native_scores']} 次。",
        f"- 新格独立 exact 与原生开始时刻逐位回放各 {audit['exact']} 次，"
        f"目标最大绝对误差 {audit['maximum']:g}。另以独立 Python 回放冻结见证 "
        f"{audit['frozen_replays']} 次，时刻和目标逐值相同。",
        f"- Pytest {receipt['quality']['pytest_summary']}。Ruff、格式检查、mypy 与 Python 3.10 语法门通过。",
        "",
        "| 实例 | 样本数 | 修复中位 ms | p95 ms | 最大 ms | Phase A 触顶模式数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case, t in receipt["timing"].items():
        lines.append(
            f"| {case} | {t['n']} | {t['median_ms']:.3f} | {t['p95_ms']:.3f} | "
            f"{t['max_ms']:.3f} | {t['a_limit_reached']} |"
        )
    lines += [
        "",
        "## 规则冻结与执行细节",
        "",
        f"读取 F08 评分前冻结 **{lofo['rule']}**，发现格 {lofo['unique']} 个。"
        "表内耗时为 B0.1 冻结中位数。",
        "",
        "| 规则 | 可行格 | 中位节费 | 中位 ms |",
        "|---|---:|---:|---:|",
    ]
    for r in lofo["rank"]:
        lines.append(
            f"| {r['rule']} | {r['feasible']} | {r['median_saving']:.6f} | {r['median_ms']:.6f} |"
        )
    lines += [
        "",
        *(f"- {reason}" for reason in receipt["adjustments"]),
        "",
        "每格 JSON 保存四档实际评分数、前缀是否完整及认证见证。"
        "回执包含发现格身份证据、工具版本、源工件哈希和裁决输入。",
        "",
    ]
    return "\n".join(lines)
