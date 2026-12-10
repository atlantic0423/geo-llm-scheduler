# 当前默认算法（暂定）

2026-12-11，按用户决定暂定将默认算法的局部搜索阶段切换为无 Q-learning、无破坏重建、无离线训练的 **MOEAD-B-DIFF × 无偏纯原子 N-PGLS**（`NPGLS_B11_NOVEL_PHYS_LP`，配置 profile 为 `working-default/v3`），同时保留外层 `GS4 + I05（含 gshare 护栏）+ ShadowPulse(early_lp_only) + 8 档末段 1B LP` 完整框架，并从默认路径中彻底移除 `QLearningSearch`、`QTable` 与 S4 `calibration` 依赖。

上一版默认 `GS4_I05_shadow_lp`（`working-default/v2`）完整保存在归档分支 `legacy/default-gs4-i05-shadow-lp-20261209`（提交 `5e60a6c`），更早默认 `B2 + P1 + N7 + GS4`（`GS4_GUIDED_RAND_SWITCH_D4` / `working-default/v1`）完整保存在 `legacy/default-gs4-20261116`（提交 `514c543`）；两者在 `trans_runner` 与 `run_default_config` 中继续保留可复现入口。

状态说明：`NPGLS_B11_NOVEL_PHYS_LP` 已通过 `Dev30` 与零样本 `OOD24` 3090 全预算开发筛选（相比上一版默认在 `Dev30` 显著占优、`OOD24` 7/7 指标全显著，并通过防伪 `SHUF` 门禁）；组件消融与冻结留出盲测集（`blind_90 / trace_12 / paired_36`）复核尚待后续执行，因此当前仍标为**暂定默认**。

## 默认行为

沿用 `BILL_PERMUTED` 初始化、MOEA/D、MS/OS 编码、事件驱动 SSGS、exact evaluator 和 Pareto Archive，总预算统一划分为 **95% 结构搜索主段 + 5% 尾窗（P1 右移协同精修 + 8 档 `1B LP` 末段求精）**：

1. **进化引导与 `I05` 残量电路共存（`GS4 + I05(AB_tightB, gshare 护栏)`）**：
   - `GS4` 在普通交叉变异与引导槽位之间按单位时间 HV 增量动态路由（固定每次最多重建 4 个 Job，中性权重，基准 0.2，探测 0.02，衰减 300 秒，指数 2，预热 5 秒）；
   - 引导分支与原破坏重构 `TDR` 共存，并通过 `gshare` 护栏自适应分流（`group_min_share = 0.20`、`group_max_share = 0.65`、`max(rho_o, 0.5 * rho_ord)` 平滑反锁死，以及 `I05` 累计占比在 `0.08–0.14` 线性回撤）。
2. **`N7` 三桶隔离下的 `MOEAD-B-DIFF × 无偏纯原子 N-PGLS` 局部搜索（已移除 Q-learning）**：
   - `N7` 按演化（`evo`）、局部搜索（`ls`）与隔离分账的 `I05` 收益比例自适应调节 LS 时间份额（5%–50%，基准 0.2，衰减 120 秒，预热 5 秒）；
   - **选解（`MOEAD-B-DIFF`）**：以结构-目标失配与增量缓存签名选定焦点根，搭配端点供体保护（前沿点数 `>= 3` 时保护两端极点）与根饱和访问冷却（`record_root_visit`）选出导向供体；
   - **纯原子搜索（`N-PGLS`，零破坏重建、零 Q-learning、零离线权重）**：仅使用合法纯原子邻域（`M1_OS`、`M2_INTRA`、`M3_DONOR`、`M3_REGION`），结合跨轨迹去重（只读 `has_cached` + LRU `visited`）、物理势能场 + 在线 GLS 逃坑、Gumbel-Top-k 温度化采样（`focus_temperature = 0.35`、`move_temperature = 0.20`）、`1:1` 分层 `OS/MS` 配额、连续横移护栏（`max_consec_plateau = 1`），以及 `O(log A)` `IncrementalFrontHV` 增量入档追踪。
3. **双段影子 `1B LP`（`ShadowPulse("early_lp_only")` + 末段 8 档 LP）**：
   - 早段影子脉冲（总预算 `600/1200/2400 s` 时在 95% raw 窗内均匀触发 `8/12/16` 次，短测试在 `0.35 / 0.70` 触发）在独立影子档案馆中求解 1B 零间隙固定次序 LP，不开启对偶诱导 `CoalitionSearch` 搬块，脉冲期间通过 `ActiveClock` 暂停结构搜索反馈时钟而不放宽墙钟截止；
   - 95% raw 截止后先执行 `P1` 档案协同精修（右移 + `A7/A8`，只进档案），再在尾窗保留时间内执行 8 档末段 `1B LP`（`CAPS = (1.0, 1.02, 1.05, 1.10, 1.25, 1.50, 2.0) * lo` 与 `hi`），最后与 `raw / P1 / lp_archive` 合并去重形成最终前沿。

## 运行入口

`python -m geo_llm_scheduler.cli.run` 不指定 `--config` 时选择当前默认 `working-default/v3`（`NPGLS_B11_NOVEL_PHYS_LP`），不需要 `--calibration`。也可显式使用 `--config configs/default.yaml`。

```powershell
python -m geo_llm_scheduler.cli.run --instance path/to/instance.json --output outputs/new_run --seed 1
```

默认总墙钟包含初始化：50/100/200 任务分别 600/1200/2400 秒；其他规模必须显式提供 `--seconds`。

输出通过 `experiments/trans_runner.py` 写出完整配置、`algorithm_config.json`（含 `local_search.engine = "npgls"` 且 `q_learning = false`）、`shadow_lp.json`（含 `ledger`、`npgls` 遥测与 `raw/p1/lp/tail` 四桶 witnesses）、`local_search.json`、`archive.json`、独立 exact 复核状态与 `manifest.json`（SHA256）；默认 `v3` 不再写出 `q_table.json`，输出目录已存在时拒绝覆盖。

## 历史复现

- 上一版默认 `GS4_I05_shadow_lp`（含 Q-learning）保存在 Git 分支 `legacy/default-gs4-i05-shadow-lp-20261209`（提交 `5e60a6c`）；当前代码仍可通过 `trans_runner.run_case("GS4_I05_shadow_lp", ..., calibration=...)` 或传 `profile: working-default/v2` 与 `--calibration` 直接复现。
- 更早核心默认 `B2 + P1 + N7 + GS4` 保存在 Git 分支 `legacy/default-gs4-20261116`（提交 `514c543`），可通过 `trans_runner.run_case("GS4_GUIDED_RAND_SWITCH_D4", ..., calibration=...)` 或 `profile: working-default/v1` 复现。
- 原早期 Q-learning 核心默认配置保留为 `configs/legacy_core.yaml`。

规格依据：[当前完整算法框架](https://app.notion.com/p/3e08878b80198191b9e8cb69c1b4ea91)。实现映射：`default_algorithm.py` → `experiments/trans_runner.py` → `experiments/gs4_i05_shadow_lp.py` → `lsv2/guided_variation.py` + `lsv2/residual_circuit.py` + `lsv2/b_diff_selector.py` + `lsv2/npgls.py` + `lsv2/shadow_lp/`。
