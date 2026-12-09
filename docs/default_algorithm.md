# 当前默认算法

2026-12-09，按用户决定将 **完整前默认 `B2 + P1 + N7 + GS4` + `I05`（含 `gshare` 护栏）+ 完整双段影子 `1B LP`（`early_lp_only`）** 设为后续正式默认算法。内部实现标识为 `GS4_I05_shadow_lp`，配置 profile 为 `working-default/v2`。原默认 `B2 + P1 + N7 + GS4`（`GS4_GUIDED_RAND_SWITCH_D4` / `working-default/v1`）完整保存在归档分支 `legacy/default-gs4-20261116`（基线提交 `514c543`），并在 `trans_runner` 与 `run_default_config` 中继续保留可复现入口。

## 默认行为

沿用现有 `BILL_PERMUTED` 初始化、MOEA/D、MS/OS 编码、事件驱动 SSGS、exact evaluator 和 Pareto Archive，总预算统一划分为 **95% 结构搜索主段 + 5% 尾窗（P1 右移协同精修 + 8 档 `1B LP` 末段求精）**：

1. **前默认主骨架（`B2 + P1 + N7 + GS4`）**：
   - `N7` 按单位时间收益自适应分配 Q-learning 局部搜索时间额度（5%–50%，基准 0.2，衰减 120 秒，预热 5 秒），搜索期维持 Q1/NET/G9/B3L3，P1 仅在末段激活不进入种群；
   - `GS4` 在普通交叉变异与引导槽位之间按单位时间 HV 增量动态路由（固定每次最多重建 4 个 Job，中性权重，基准 0.2，探测 0.02，衰减 300 秒，指数 2，预热 5 秒）。
2. **`I05` 残量电路与 `gshare` 防锁死共存机制**：
   - 当槽位走入引导分支时，与原破坏重构 `TDR` 共存并用自适应分流比例 `gshare` 在两者间分配：`I05` 采用物理 `RootIndex` 缓存、固定 `AB_tightB` 双路径路由与先头再二档括号配对，失败时平滑回退至 `TDR`；
   - 最新 `gshare` 护栏（对应研究分支提交 `a4249cc`）：`group_min_share = 0.20`、`group_max_share = 0.65`（从 `0.85` 收紧，确保 `TDR` 始终保底 35% 探索份额）；采用参考速率 `max(rho_o, 0.5 * rho_ord)` 与连续平滑比值 `rho_g / (rho_g + rho_ref)` 消除空窗锁死；当 `I05` 累计提案耗时占 `raw` 预算超过 `0.08` 软上限时线性回撤上界至 `0.14` 硬上限处收敛到 `0.20`。
3. **双段影子 `1B LP`（`ShadowPulse("early_lp_only")` + 末段 8 档 LP）**：
   - 早段影子脉冲（总预算 `600/1200/2400 s` 时在 95% raw 窗内均匀触发 `8/12/16` 次，短时间测验在 `0.35 / 0.70` 触发）在独立影子档案馆中求解 1B 零间隙固定次序 LP，**刻意不开启**对偶诱导 `CoalitionSearch` 跨机搬块；脉冲期间结构搜索采用 `ActiveClock` 暂停计时但不放宽实际墙钟截止；
   - 95% raw 截止后先执行 `P1` 档案协同精修，再在尾窗保留时间内执行 8 档末段 `1B LP`（`CAPS = (1.0, 1.02, 1.05, 1.10, 1.25, 1.50, 2.0) * lo` 与 `hi`），最后与 `raw / P1 / lp_archive` 合并去重形成最终前沿。

## 运行入口

`python -m geo_llm_scheduler.cli.run` 不指定 `--config` 时选择当前默认 `working-default/v2`（`GS4_I05_shadow_lp`）。也可显式使用 `--config configs/default.yaml`。

```powershell
python -m geo_llm_scheduler.cli.run --instance path/to/instance.json --calibration path/to/frozen_calibration.json --output outputs/new_run --seed 1
```

校准文件若是按 fold 索引的字典，需要增加 `--calibration-key n100_f0`（使用对应实例实际所属 fold）。默认总墙钟包含初始化：50/100/200 任务分别 600/1200/2400 秒；其他规模必须显式提供 `--seconds`。

输出通过 `experiments/trans_runner.py` 写出完整配置、`algorithm_config.json`、`shadow_lp.json`（含 `ledger` 与 `raw/p1/lp/tail` 四桶 witnesses）、`local_search.json`、`archive.json`、独立 exact 复核状态与 `manifest.json`（SHA256）；输出目录已经存在时拒绝覆盖。

## 历史复现

- 旧默认 `B2 + P1 + N7 + GS4` 保存在 Git 分支 `legacy/default-gs4-20261116`（提交 `514c543`）；当前代码仍可通过 `trans_runner.run_case("GS4_GUIDED_RAND_SWITCH_D4", ...)` 或传 `profile: working-default/v1` 直接复现。
- 原核心默认保存为 `configs/legacy_core.yaml`。

规格依据：[当前完整算法框架](https://app.notion.com/p/3e08878b80198191b9e8cb69c1b4ea91)。实现映射：`default_algorithm.py` → `experiments/trans_runner.py` → `experiments/gs4_i05_shadow_lp.py` → `lsv2/guided_variation.py` + `lsv2/residual_circuit.py` + `lsv2/shadow_lp/`。
