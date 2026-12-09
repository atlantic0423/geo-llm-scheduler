"""Human-readable rendering of signed Stage 1 and the physically audited Dev grid."""

from __future__ import annotations


def render(manifest: dict, report: dict) -> list[str]:
    """Render one input-audit row per Dev instance, followed by measured engineering gates."""
    gate = report["G4_ANTI_TOY"]
    g3 = report["G3"]
    passed = sum(x["passed"] for x in g3["groups"])
    lines = [
        "# Math Model v8 · Stage 2 修订验收",
        "",
        f"源码 `{manifest['source_commit']}`。G4 {gate['status']}，逐例 {gate['passed']}/30。G3 {g3['status']}，初始化回执 {passed}/900。",
        "",
        "Stage 1 已签收。28 个输入及验证账本的联合 SHA256 为 `"
        + manifest["accepted_stage1"]
        + "`。K3_3 按已批准口径保留 exact 计费真值和 A8 绝对容差。K6 的异构工程小例单独保留。",
        "",
        "## 30 个原始输入的 G4 复核",
        "",
        "工时为两阶段处理时间之和，单位秒。价格段按物理观察期内适用的段数逐区列出；峰谷比取这些段的跨区最大价与最小价之比。KV 中位数含零值。互补两列依次为不重复静态匹配与主见证真实并发秒数，各除以阶段总工时。需量占比使用同一主见证。紧度列为全池双资源最大值和家族瓶颈值。F9 最后一列为三套见证之间最小逐任务签名距离，F10 为排除的单迁任务比例。",
        "",
        "|例|R/M|每区机数|中位/p10 秒|idle kW|每区价格段/峰谷比|KV 正比例/中位秒|互补潜力/实际|需量占比|全池/瓶颈紧度|平均路径|切换或受阻|",
        "|---|---|---|---:|---:|---|---|---|---:|---|---:|---:|",
    ]
    for r in gate["rows"]:
        label = f"F{r['family']:02d}_{r['n']}"
        regions = "/".join(map(str, r["per_region"]))
        segments = "/".join(map(str, r["tou_segments"]))
        changed = r["changed_fraction"]
        lines.append(
            f"|{label}|{r['R']}/{r['M']}|{regions}|{r['median_work']:g}/{r['p10_work']:g}|{r['idle_kw']:g}|{segments} · {r['price_ratio']:.2f}×|{r['kv_positive']:.0%}/{r['kv_median']:g}|{r['complement']:.1%}/{r['actual_complement']:.1%}|{r['demand_share']:.1%}|{r['rho_all']:.3f}/{r['bottleneck']:.3f}|{r['mean_paths']:g}|"
            + ("—" if changed is None else f"{changed:.0%}")
            + "|"
        )
    lines += [
        "",
        "## 跨规模检查",
        "",
        "|家族|固定观察期（秒）|三档机器数|中位工时最大/最小|结论|",
        "|---|---:|---|---:|---|",
    ]
    for key, group in gate["scale_checks"].items():
        row = next(r for r in gate["rows"] if r["family"] == int(key))
        counts = " / ".join(map(str, group["machines"]))
        lines.append(
            f"|F{int(key):02d} {manifest['families'][f'F{int(key):02d}']['name']}|{row['observation_s']:g}|{counts}|{group['median_max_over_min']:.3f}|{'PASS' if group['pass_all'] else 'FAIL'}|"
        )
    lines += [
        "",
        "## F9/F10 全尺度排除证书",
        "",
        "每档有 5 个到达块，每块包含两次 900 秒源区低价窗。正交作业对按 1/2/4 组并行通道扩容。40% 的任务组成联合迁移块，其余 60% 同样计入能量、Flow 和排除约束。以下证明允许任意连续重排。同区换机照常付 KV，A 共置时可免 KV，B 的角色配置强制分机。",
        "",
        "令 $L_i=p_{iP}+p_{iD}$，$U=\\sum_i L_i$，$x$ 为迁入 B 的工时占比。每操作的算力与归一化显存需求之和为 1，故任意机器布局的忙秒数至少等于其分配工时的一半。设动态功率差为 $d$。A 的 10 个低价窗均在最早可能批末之前，已完整计入 idle。每将一个忙秒移至窗外所多付的能量费，至少补偿由此可能下降的需量费。这给出每个必需忙秒在 A 的账单下界 $a=d(\\pi_{A,\\min}/3600+\\lambda_A/(10W))$。全在 A 的配对时序等号可达。",
        "",
        "F9 的 Flow 下界为 $U+0.4 Ux$。它允许 B 的排队等待取零，这对该下界最有利，三套见证均给出完整时序。令 $B_0$ 为源区见证账单，任意时序的账单下界为 $B_0-(a-d\\pi_{B,\\min}/3600)Ux/2$。各见证的两个目标上界与这两条下界相交，得到如下必需的工时比例区间。区间包围该矩形中的全部可达结构，包括背景作业自由改派。",
        "",
        "|规模|Flow 端区间|折中区间|电费端区间|相邻排除间隙|见证最小任务距离|",
        "|---:|---|---|---|---|---:|",
    ]
    for rec in report["strict_certificates"]:
        if rec["bounds"]:
            spans = "|".join(f"[{a:.4f}, {b:.4f}]" for a, b in rec["bounds"])
            lines.append(
                f"|{rec['key']}|{spans}|"
                + ", ".join(f"{x:.4f}" for x in rec["gaps"])
                + f"|{min(rec['distances']):.0%}|"
            )
    lines += [
        "",
        "F10 对每一项单迁先取两维资源所能释放的较小积分，得出最乐观节省上界 $q_i$。B 的 P、D 顺序执行；位于最早批末以前的活动段至多占四个完整窗。若批末前尚未执行完 P，剩余执行时间、完整 KV 等待和全区延长的 idle 电费一并计入。这样得到统一下界 $D$，即使单任务被推入最后一个部分窗也成立。各档同时检验 $\\max_i q_i < D < \\sum_{i\\in S}q_i$，并用完整账本复核40% 块和独立 12 任务块的实际省费。12 个任务在同一对 B 专用机上按窗排 Prefill 和 Decode，批末相同。",
        "",
        "|规模|真实任务/合法单迁路径|最大单项节省上界|统一进入代价下界|12 任务节省上界之和|最小排除余量|40% 块省费|12 任务块省费|",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in report["strict_certificates"]:
        if rec["paths"]:
            lines.append(
                f"|{rec['key']}|{rec['jobs']}/{rec['paths']}|{rec['max_q']:.4f}|{rec['D']:.4f}|{rec['sum_q']:.4f}|{rec['min_bill_margin']:.4f}|{rec['joint_gain']:.4f}|{rec['compact_gain']:.4f}|"
            )
    lines += [
        "",
        "## G3 初始化与增量对账",
        "",
        "采用三个预注册种子。BILL4 和 EXTH 对最终 MS/OS 去重。移植入口按原生表示另记唯一成员，PSLGP 的初态为策略树对。所有通过回执均与输入和初始化器哈希匹配。",
        "",
        "|入口|规模|通过/应有|中位预算占比|P90|最差|重试总数|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in g3["groups"]:
        pct = ["—" if group[k] is None else f"{group[k]:.3%}" for k in ("median", "p90", "worst")]
        lines.append(
            f"|{group['algorithm']}|{group['n']}|{group['passed']}/30|"
            + "|".join(pct)
            + f"|{group['retries']}|"
        )
    lines += ["", "G3 对 K6、Dev 成对时序以及每个通过的初始化样本分别做增量对账。", ""]
    for k, v in g3["maximum_incremental_errors"].items():
        lines.append(f"- {k} 最大绝对误差 {v:.5g}")
    lines += [
        "",
        "## 修订记录",
        "",
        *["- " + s for s in manifest["revisions"]],
        "",
        "## 工程质量门",
        "",
    ]
    lines.extend(f"- `{cmd}` — {value}" for cmd, value in report["quality"].items())
    lines += ["", "本次提交范围为 30 个 Dev 的重建和验证。Stage 3 等待单独签收与授权。"]
    return lines
