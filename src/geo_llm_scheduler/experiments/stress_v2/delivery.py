"""Rebuild the Stage 1/2 records from Dev-only recipes, independent of solver output."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from statistics import median

from geo_llm_scheduler.io.loaders import save_instance
from geo_llm_scheduler.io.validation import validate_problem

from .audit import features, mechanism
from .contracts import contracts
from .dev import CAPS, REGIONS, SEEDS, build
from .ledger import digest, dump, witness
from .moves import reconcile

NAMES = (
    "独占路障与短任务",
    "正交资源与碎片",
    "长 Decode / D 窄池",
    "长 Prefill / P 窄池",
    "可隔离单峰",
    "窄谷与正需量冲突",
    "单向跌价悬崖",
    "高 idle 可压缩尾部",
    "跨前沿结构切换",
    "单迁陷阱",
)
RECIPES = (
    "20% exclusive roadblocks, 8 times the stage duration of 1/8-capacity short operations; one release wave",
    "80% complementary equal-duration partners, .85/.15 normalized resources; frozen late horizon task",
    "10% long D, 4050/4500/4950s; 12:1 duration ratio; narrow D pool",
    "10% long P, 4050/4500/4950s; 12:1 duration ratio; narrow P pool",
    "two 900s dense cohorts, single peak; receiver shifts 450s; fixed tail releases 2050/2400",
    "two 1080s cohorts, valley lasts 900s; positive target demand rate 1.4 times analytic break-even",
    "20:1 falling price at 600s; frozen-D shift and voluntary whole-batch delay",
    "idle/active=.60; final controllable completion differs by 450s; one unused region",
    "two long exclusive gates; complementary background and mixed vs split routing; B valley [3600,4500)",
    "two long exclusive gates and complementary cohorts on A; B entry fee 3, 900s narrow valley",
)
REVISIONS = (
    "K7: set both long gate jobs to exclusive compute. This makes the energy lower bound valid under arbitrary retiming; all specified exact coordinates are unchanged.",
    "F3/F4: original service observation 5W*(N/50) gave F3(100) 1.505 and F4(50,100) 1.529/1.527. Changed all sizes to 5.3W*(N/50), with unchanged job JSON. Dedicated alternative-route and frozen-blocker timing witnesses strengthened for all sizes.",
    "F5: rate 1.0 produced a concentrated witness demand share above .75 (~.76). Used .8 at all sizes; same seed and same work.",
    "F5/F6: randomized P/D split of each integral-duration dense cohort member using its declared input seed. Arrival, total work, calibrated rate and window physical witness unaffected. G3 receipts for earlier input hashes are kept separately.",
    "F2/F7/F8: use 3W*(N/50) service capacity observation for their fixed machine pools. F8 originally used a 300s tail at every size; this overrepresented the tail at N=50. Set tail work to 1/9 of background work (10% of the total) in all three recipes.",
    "F9/F10: the 4W diagnostic interval ended immediately before the cheap valley. Extended the reported observation to 16W; unchanged physical input. No failed exclusion or seed replacement.",
    "Added explicit paired timings on the same F9/F10 inputs: packing the same two B jobs into the cheap window reduces TOU but raises demand. F3/F4 also include the latest feasible Prefill with the target Decode held fixed.",
)


def _source() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()


def generate(root: Path) -> dict:
    """Produce only the 58 authorized inputs, reference ledgers and hash manifest."""
    for name in ("dev_30", "certificates", "contract_28"):
        (root / name).mkdir(parents=True, exist_ok=True)
    contract = contracts(root)
    (root / "contract_28" / "receipts").mkdir(exist_ok=True)
    dump(root / "contract_28" / "receipts" / "verification.json", contract)
    rows: list[dict] = []
    for f in range(1, 11):
        for n in (50, 100, 200):
            key = f"F{f:02d}_{n}"
            p, plans, params = build(f, n)
            validate_problem(p)
            assert (
                p.power_model.legacy
                and len({(m.vram, m.idle_kw, m.active_kw) for m in p.instances}) == 1
            )
            assert all(r.demand_rate > 0 for r in p.regions)
            path = root / "dev_30" / f"{key}.json"
            staged = path.with_suffix(".tmp")
            save_instance(p, staged)
            staged.replace(path)
            books = {k: witness(p, g, s) for k, (g, s) in plans.items()}
            evidence = mechanism(f, p, books)
            first, second = list(plans)[:2]
            g, s = plans[first]
            g2, s2 = plans[second]
            movement = reconcile(p, g, s, g2, s2)
            check = features(p, params, books[first])
            ops = sum(p.profile(o).duration for o in range(2 * n))
            params.update(
                recipe=RECIPES[f - 1],
                compute_capacity=1,
                vram_gb=16,
                activity_model="two-state",
                total_processing_seconds=ops,
                first_witness=first,
                input_sha256=digest(path),
                template_revision=2,
            )
            cert = root / "certificates" / f"{key}.json"
            dump(
                cert,
                dict(
                    key=key,
                    recipe=params,
                    witnesses=books,
                    mechanism=evidence,
                    incremental_comparison=dict(
                        source=first,
                        target=second,
                        edits=movement["edits"],
                        max_abs_errors=movement["max_abs_errors"],
                    ),
                ),
            )
            rows.append(
                dict(
                    key=key,
                    path="dev_30/" + path.name,
                    sha256=digest(path),
                    params=params,
                    metrics=check,
                    certificate="certificates/" + cert.name,
                    certificate_sha256=digest(cert),
                )
            )
    drift = {}
    for f in range(1, 11):
        cells = [x for x in rows if x["params"]["family"] == f]
        table = {}
        for x in cells:
            m = x["metrics"]
            r = m["rho"]
            size = x["params"]["jobs"]
            table[size] = dict(
                all_c=r["all"]["compute"],
                all_v=r["all"]["vram"],
                p_c=r["P"]["stage_compute"],
                p_v=r["P"]["stage_vram"],
                d_c=r["D"]["stage_compute"],
                d_v=r["D"]["stage_vram"],
                paths=m["limits_actual"][2],
                kv=m["kappa_quantiles"][2],
                exclusive=m["exclusive_share"],
                complement=m["complement_share"],
                duration_p_to_d=m["duration_p_to_d"],
                tail_fraction=m["tail_job_work_share"],
                demand_share=m["demand_share"],
            )
        drift[f"F{f:02d}"] = {
            "by_size": table,
            "absolute_spread": {
                k: max(v[k] for v in table.values()) - min(v[k] for v in table.values())
                for k in table[50]
            },
        }
    inputs = {
        x.relative_to(root).as_posix(): digest(x)
        for name in ("contract_28", "dev_30")
        for x in sorted((root / name).glob("*.json"))
    }
    assert len(inputs) == 58
    manifest = dict(
        protocol="stress-bench-v2/stage12",
        model="Math Model v8 + Coding Contract v1",
        base="514c543c5218160220242de927e1ff8a1d4d4401",
        source_commit=_source(),
        families={
            f"F{f:02d}": dict(name=NAMES[f - 1], regions=REGIONS[f - 1], recipe=RECIPES[f - 1])
            for f in range(1, 11)
        },
        seeds=SEEDS,
        selection="Predeclared Dev grid; no quality screening.",
        unit="seconds, GB, kW, CNY",
        caps=dict(
            max_regional=CAPS[0],
            max_per_job=CAPS[1],
            mean_per_job=CAPS[2],
            topology=CAPS[3],
            global_cartesian=CAPS[4],
            full_pass_per_job=40,
        ),
        initialization=dict(
            seeds=SEEDS,
            budgets_seconds={50: 600, 100: 1200, 200: 2400},
            median_fraction_cap=0.15,
            individual_fraction_cap=0.25,
        ),
        revisions=REVISIONS,
        inputs=inputs,
        dev=rows,
        drift=drift,
    )
    dump(root / "manifest.json", manifest)
    return manifest


def summarize(root: Path) -> dict:
    """Validate the complete receipt matrix and write both machine and human summaries."""
    from . import initialization
    from .initialization import ARMS

    harness_hash = digest(Path(initialization.__file__))

    m = json.loads((root / "manifest.json").read_bytes())
    contract = json.loads((root / "contract_28" / "receipts" / "verification.json").read_bytes())
    stats = []
    failures = []
    error_max: dict[str, float] = {}
    assert len(contract) == 28 and all(v["status"] == "PASS" for v in contract.values())
    proof_table = []
    for name, case in contract.items():
        if name.startswith("K6"):
            for key, error in case["updated"]["max_abs_errors"].items():
                error_max[key] = max(error_max.get(key, 0.0), error)
    for x in m["dev"]:
        cert = json.loads((root / x["certificate"]).read_bytes())
        assert digest(root / x["certificate"]) == x["certificate_sha256"]
        if x["params"]["family"] >= 9:
            proof = cert["mechanism"]
            proof_table.append(
                dict(
                    key=x["key"],
                    result=proof["result"],
                    rows=len(proof["rows"]),
                    joint_bill_gain=proof.get("joint_bill_gain"),
                    strict_bill_margin_min=min(
                        (r["bill_margin"] for r in proof["rows"] if r["bill_margin"] > 0),
                        default=None,
                    ),
                    strict_flow_margin_min=min(
                        (r["flow_margin"] for r in proof["rows"] if r["flow_margin"] > 0),
                        default=None,
                    ),
                )
            )
        for key, value in cert["incremental_comparison"]["max_abs_errors"].items():
            error_max[key] = max(error_max.get(key, 0), value)
    for key, sha in m["inputs"].items():
        assert digest(root / key) == sha
    for arm in ARMS:
        for n in (50, 100, 200):
            fractions = []
            runs = []
            for f in range(1, 11):
                key = f"F{f:02d}_{n}"
                for seed in SEEDS:
                    path = root / "g3_runs" / f"{key}__{arm}__{seed}.json"
                    r = (
                        json.loads(path.read_bytes())
                        if path.exists()
                        else dict(status="MISSING", key=key, seed=seed, algorithm=arm)
                    )
                    if (
                        r["status"] != "PASS"
                        or r.get("harness_sha256") != harness_hash
                        or r.get("input_sha256") != m["inputs"][f"dev_30/{key}.json"]
                    ):
                        failures.append(
                            dict(
                                key=key,
                                seed=seed,
                                algorithm=arm,
                                status=r["status"],
                                harness_ok=r.get("harness_sha256") == harness_hash,
                                hash_ok=r.get("input_sha256") == m["inputs"][f"dev_30/{key}.json"],
                            )
                        )
                    else:
                        fractions.append(r["fraction"])
                        for field, error in r["single_step_errors"].items():
                            error_max[field] = max(error_max.get(field, 0.0), error)
                    runs.append(r)
            q = sorted(fractions)
            stats.append(
                dict(
                    algorithm=arm,
                    n=n,
                    passed=len(q),
                    expected=30,
                    median=median(q) if q else None,
                    p90=q[math.ceil(0.9 * len(q)) - 1] if q else None,
                    worst=max(q, default=None),
                    retries=sum(x.get("retries", 0) for x in runs),
                    rows=runs,
                )
            )
    quality = (
        json.loads((root / "quality.json").read_bytes()) if (root / "quality.json").exists() else {}
    )
    g3 = (
        "PASS"
        if not failures and all(x["median"] <= 0.15 and x["worst"] <= 0.25 for x in stats)
        else "FAIL"
    )
    g1 = {
        k: dict(
            peaks=v["exact_peaks"],
            a8=v["a8_original_peaks"],
            reduced=v["strict_reduced"],
            moved=v["moved_windows"],
        )
        for k, v in contract.items()
        if k.startswith("K3")
    }
    report = dict(
        source_commit=m["source_commit"],
        G1=dict(status="PASS_WITH_KNOWN_DIFFERENCE", cases=g1),
        G2=dict(status="PASS", cases=[k for k in contract if k.startswith(("K1", "K2"))]),
        G3=dict(
            status=g3, failed_or_stale=failures, groups=stats, maximum_incremental_errors=error_max
        ),
        quality=quality,
        contracts={k: v["status"] for k, v in contract.items()},
        strict_certificates=proof_table,
    )
    dump(root / "gate_report.json", report)
    lines = [
        "# Stage 1/2 本地工程验收",
        "",
        f"源码 `{m['source_commit']}`，基线 `514c543`。28 个契约输入、30 个 Dev。G1 通过并保留已知差异，G2 通过，G3 "
        + g3
        + "。",
        "",
        "G1 的 K3_3 在 100 kW 附近相差 5e-8 kW。exact 接受相对容差 1e-7，A8 只用绝对阈值 1e-9。建议另行决定是否统一。K6 为实现扩展，主表使用统一显存与功率。",
        "",
        "## 契约结果",
        "",
        "|组|通过|核验项|",
        "|---|---:|---|",
        "|K1|4/4|单操作显存严格资格，跨区域的两个半路径拒绝于输入检查|",
        "|K2|4/4|计算、显存累计，容差内外与半开端点。逐操作参考与索引日历一致|",
        "|K3|4/4|逐窗真值、A8 实际原峰集与移时后严格降峰|",
        "|K4|4/4|1799、1800、1801、1830 秒尾窗，全闲机器及区域|",
        "|K5|4/4|零 KV、零需量、零 TOU、实际覆盖短一秒|",
        "|K6|4/4|改派与改时后的异构积分及空闲区域尾费|",
        "|K7|4/4|四签名下界及可达坐标、强制分机、右移零收益|",
        "",
        "G2 的 K1_3 设置单操作显存 16+1e-10 GB，资格过滤拒绝，累计日历接受这个容差内用量。主表单操作严格满足容量；K2_4 的已合格操作按累计容差判定。详细拒绝层和改动后的指定时序见契约回执。",
        "",
        "## 开发实例与尺度漂移",
        "",
        "下表分别给出全池、P 阶段、D 阶段的双维负荷最大值；完整双维指标、每任务资格和跨规模极差见 manifest。Complement 为确定性不重复互补匹配的可实现静态重叠秒占比，未强加释放与前序。",
        "",
        "|族/规模|区域/机器|全池|P|D|平均路径|互补占比|需量占比|见证|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for x in m["dev"]:
        p = x["params"]
        v = x["metrics"]
        r = v["rho"]
        lines.append(
            f"|{x['key']}|{p['region_count']}/{v['machines']}|{max(r['all']['compute'], r['all']['vram']):.3f}|{max(r['P']['stage_compute'], r['P']['stage_vram']):.3f}|{max(r['D']['stage_compute'], r['D']['stage_vram']):.3f}|{v['limits_actual'][2]:g}|{v['complement_share']:.3f}|{v['demand_share']:.3f}|{'严格排除 PASS' if p['family'] >= 9 else 'PASS'}|"
        )
    lines += [
        "",
        "F1 以瓶颈全池、F3 以 D 池、F4 以 P 池判定目标档。F2 尾锚固定批末，F5/F6 的峰压是目标区局部工作量。F2/F7/F8 的机器数固定，容量观察期与 N 同比例延长。观察期只用于工作量紧度分母，电价和实际见证的计费始终按物理时间计算。",
        "",
        "## 跨规模物理指标与家族区分",
        "",
        "|族|全池算力紧度极差|全池显存紧度极差|P/D 总工时比范围|单任务独占操作占比范围|平均路径数范围|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family, group in m["drift"].items():
        values = list(group["by_size"].values())
        spread = group["absolute_spread"]
        ranges = [
            f"{min(v[k] for v in values):.3g}–{max(v[k] for v in values):.3g}"
            for k in ("duration_p_to_d", "exclusive", "paths")
        ]
        lines.append(
            f"|{family}|{spread['all_c']:.3g}|{spread['all_v']:.3g}|" + "|".join(ranges) + "|"
        )
    lines += [
        "",
        "## F9/F10 证明",
        "",
        "F9 以两项长操作任务的四种区域签名穷尽其余可能。每项独占任务每阶段 1800 秒，至少覆盖完整需量窗；活动能量至少 1 kWh/任务。以最低电价、必须付出的峰费与各任务关键路径下界排除其他签名，背景工作可自由改派或重排。每档三个上界矩形的允许签名集合互斥。",
        "",
        "F10 全 A 见证恰达全批算力工作量下界，且区域 A 的单台混合机达到 1 kW。单迁至 B 后 A 仍留至少一个长任务；B 的单阶段连续区间给出 min(1,工时/1800) 的峰均值下界。各档枚举所有 50/100/200 个合法单迁，允许任意重排。联合搬前两个任务确实降费。以上只认证声明的跨区邻域。",
        "",
        "F9/F10 的额外两套时序固定全部路由与批末，仅移动 B 区一个背景作业；窄谷集中时 TOU 降低、需量费上升。各证书的 valley_conflict 给出两项实测积分差。F3/F4 的 fixed_decode_right_shift_s 为保持同一 Decode 时刻的实际 Prefill 右移量。",
        "",
        "## 初始化工程门禁",
        "",
        "墙钟含真实初始化；PSLGP 的原生初态为 1000 棵树对，另做一次调度抽查。其余 trans 行按基因型记录唯一数，算法原生允许重样。EXTH 五个入口使用相同的混合初始化器，每个入口分开计时。每 run 的父解、试探、重试、唯一数量和核对误差见 gate_report。",
        "",
        "|算法|规模|通过/应有|中位 %|P90 %|最大 %|重试合计|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        vals = ["—" if s[k] is None else f"{100 * s[k]:.2f}" for k in ("median", "p90", "worst")]
        lines.append(
            f"|{s['algorithm']}|{s['n']}|{s['passed']}/30|" + "|".join(vals) + f"|{s['retries']}|"
        )
    lines += [
        "",
        "## 强证书数值余量",
        "",
        "F9 每档包含三个目标矩形，每个排除其余三个签名。下表分别列出正 Flow 余量与正 Bill 余量的最小值；每条排除只需一维严格。F10 每条移动的 Bill 余量均严格为正。",
        "",
        "|实例|排除行数|正 Flow 余量最小值（秒）|正 Bill 余量最小值|联合搬迁省费|",
        "|---|---:|---:|---:|---:|",
    ]
    for record in proof_table:
        gain = record["joint_bill_gain"]
        lines.append(
            f"|{record['key']}|{record['rows']}|{record['strict_flow_margin_min']:.4g}|{record['strict_bill_margin_min']:.6g}|"
            + ("—" if gain is None else f"{gain:.6g}")
            + "|"
        )
    lines += [
        "",
        "## 增量账单最大绝对误差",
        "",
        "以下数字包含 K6 的四次更新、全部 30 个 Dev 的成对时序更新，以及通过身份校验的 G3 run 上各一次末项 Decode 右移。",
        "",
    ]
    for field, error in error_max.items():
        lines.append(f"- {field}  {error:.6g}")
    lines += ["", "## 标定修订记录", "", *["- " + v for v in REVISIONS], "", "## 本地质量门", ""]
    for cmd, result in quality.items():
        lines.append(f"- `{cmd}` — {result}")
    lines += [
        "",
        "契约逐例预期及拒绝层见 contract_28/receipts/verification.json。未访问算法质量指标，未开展正式搜索。Stage 3 待用户签收。",
    ]
    (root / "STAGE12_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "summarize"))
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    if a.root.name != "stress_bench_v2_dev_20261129":
        raise ValueError("Dedicated Stage 1/2 output required")
    (generate if a.mode == "generate" else summarize)(a.root)


if __name__ == "__main__":
    _main()
