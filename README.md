# Geo-distributed LLM Prefill–Decode Scheduling

## 当前默认算法（2026-12-11，暂定）

当前默认暂定采用 **GS4 + I05 残量电路（含 `gshare` 防锁死护栏）+ `N7` 三桶隔离 `MOEAD-B-DIFF × 无偏纯原子 N-PGLS`（已移除 Q-learning、破坏重建与校准依赖）+ 双段影子 `1B LP`（`early_lp_only` + 8 档末段 LP）**，内部标识 `NPGLS_B11_NOVEL_PHYS_LP`（profile `working-default/v3`）；上一版默认 `GS4_I05_shadow_lp`（`working-default/v2`）完整保存在 `legacy/default-gs4-i05-shadow-lp-20261209` 分支，更早默认 `GS4_GUIDED_RAND_SWITCH_D4`（`working-default/v1`）完整保存在 `legacy/default-gs4-20261116` 分支，两者均保留历史复现入口。不指定 `--config` 的主 CLI 直接运行 `working-default/v3`；`configs/default.yaml` 指向同一配置。完整行为、历史校准复现要求和默认时间预算见 [默认算法规格](docs/default_algorithm.md)。

```powershell
python -m geo_llm_scheduler.cli.run --instance path/to/instance.json --output outputs/new_run --seed 1
```

默认 `working-default/v3` 无需 `--calibration`；50/100/200 任务分别使用含初始化的 600/1200/2400 秒，输出目录不得已存在。当前仍待后续组件消融与冻结盲测集确认。

## 历史核心与实验入口

下列旧 `full_method.yaml`、42×8 Q-table、十类初始化和早期实验说明保留用于复现；不表示当前默认组合。原核心默认 YAML 保存为 `configs/legacy_core.yaml`。

E15 待验证实验的矩阵、预算策略、配对实例和恢复协议见 [E15 实验协议](docs/reports/e15_experimental_protocol.md)。

E16 Jev/System-One 15×100-job×8 arms×20 分钟的设计、已实现 API 基础模块与尚未完成的启动条件见 [E16 工作记录](docs/experiments/e16_jev_systemone_wallclock.md)。正式实验尚未启动。

静态离线、多区域 LLM 两阶段调度研究实现。每个 Job 先 Prefill 后 Decode，同 Region，可跨实例传输 KV；实例允许满足 Compute/VRAM 累计容量的并发。双目标为总 Flow Time 与连续 TOU + 固定 900 秒 Demand 费用。

已提供 exact evaluator、事件驱动 SSGS、十类初始化、plain MOEA/D、A1–A8、RightShiftPolish、共享 42×8 Q-table、五种预算策略及实验入口。示例配置只验证运行，不能用 smoke 结果推断研究有效性。当前验收状态见 [验收矩阵](docs/acceptance_matrix.md)。

60 小时冻结批次的设计、运行边界和结果读取见 [无人值守实验手册](docs/experiments/60h_freeze_campaign.md)。在代码合并到干净的 `main` 并通过门禁后，正式启动只需 `python scripts/run_60h_campaign.py start --detach`；`status`、`resume --detach` 和 `stop` 提供只读状态、断点恢复和安全停止。

## 安装与运行

Python ≥3.11，在仓库根目录执行：

```powershell
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python scripts/validate_all.py
.venv/Scripts/python -m geo_llm_scheduler.cli.validate_instance --instance examples/smoke.json
.venv/Scripts/python -m geo_llm_scheduler.cli.run --config configs/smoke.yaml --seed 1
.venv/Scripts/python -m geo_llm_scheduler.cli.run --config configs/experiments/plain_moead.yaml --seed 1
.venv/Scripts/python -m geo_llm_scheduler.cli.run --config configs/experiments/full_method.yaml --seed 1
.venv/Scripts/python scripts/reproduce.py
.venv/Scripts/python scripts/run_experiment.py --configs configs/experiments/plain_moead.yaml configs/experiments/full_method.yaml --seeds 1 2 3
```

Linux/macOS 用 python3 创建环境，把 .venv/Scripts/python 替换为 .venv/bin/python。requirements-lock.txt 记录本次 Python 3.13 环境；跨版本优先按 pyproject.toml 解析依赖。

结果默认写入 outputs：config、summary、population、Archive、Q-table、逐步 trace 和 objectives.csv。summary 同时记录 Git commit/branch/dirty、内容hash、soft-stop overshoot、Archive insertions/peak/final来源；重复输出路径会覆盖同次运行，正式实验用 --output 指定独立目录。HV/IGD+ 需提供统一参考点/前沿，默认留空。

## 研究文档

- [问题模型与输入](docs/problem_model.md)、[实现契约](docs/coding_contract.md)
- [架构](docs/architecture.md)、[算法](docs/algorithm.md)、[算子](docs/operator_reference.md)
- [配置](docs/configuration.md)、[实验协议](docs/experiment_protocol.md)、[复现](docs/reproducibility.md)
- [规格映射](docs/traceability_matrix.md)、[开发指南](docs/developer_guide.md)
- [规格理解报告](docs/specifications/understanding.md)、[severity 公式](docs/specifications/state_severity.md)
- [D01 规模校准](docs/reports/diagnostic_scale_calibration.md)、[D01 行为诊断](docs/reports/diagnostic_round1.md)
- [D02 Mixed-instance protocol](docs/reports/d02_mixed_validation_protocol.md)

## D01 行为诊断

诊断实例由独立 instance seed 生成，算法随机流使用独立 algorithm seed。正式矩阵采用 50 Jobs、7 个场景、3 个实例 seed、3 个算法 seed和每条 30 代：

```powershell
.venv/Scripts/python scripts/run_diagnostics.py --stage generate --jobs 50 --instance-seeds 1 2 3 --generations 30
.venv/Scripts/python scripts/run_diagnostics.py --stage main --config configs/diagnostics/main/base.yaml --jobs 50 --instance-seeds 1 2 3 --algorithm-seeds 101 202 303 --generations 30 --resume
.venv/Scripts/python scripts/run_diagnostics.py --stage aggregate --instances instances/diagnostic --output outputs/diagnostics
```

每条 run 使用独立目录，已有完整 `summary.json` 时 `--resume` 会跳过该 run，非空的不完整目录会明确报错。Raw outputs 位于 gitignored 的 `outputs/diagnostics/`；聚合 CSV 可直接用于 state-action heatmap 和 profiling。

## D01 → D02 夜间流水线

D02 是独立 mixed random validation set，不是 D01 的第八个场景。它使用 50 Jobs、5 个 instance seeds 与 3 个 algorithm seeds，共 15 条 30 代 run。生成器在观察 DominantCondition 前冻结，运行后不得按状态分布反复校准。参数范围和解释边界见 [D02 协议](docs/reports/d02_mixed_validation_protocol.md)。

完整流水线会先验证并续跑 D01 63 条，再独立运行 D02 15 条，分别聚合和制图，最后生成并列对比；两套 count 从不合并：

```powershell
.venv/Scripts/python -u scripts/run_diagnostic_night_pipeline.py
```

状态与断点分别写入 `outputs/diagnostics/pipeline/night_pipeline_state.json` 和 `night_resume_checkpoint.json`。完整 run 保持原目录不变；不完整或失败目录先移入 `outputs/diagnostic_incomplete_archive/` 留存，然后只重跑对应 identity。最终报告为 `docs/reports/qlearning_diagnostic_heatmaps.md` 与 `docs/reports/qlearning_mixed_validation.md`，每组图同时输出 300 dpi PNG 和 PDF。

权威源为 Notion 当前数学模型、算法框架、Coding Contract 与用户确认的补充。按 [AGENTS.md](AGENTS.md) 同步 [Notion 09](https://app.notion.com/p/3e28878b80198186a626f3cf77b4a8dd)。A8 为有界启发式，未找到改善不等于证明不存在。第一版采用全量精确计算；诊断矩阵提供 run 粒度断点续跑，不提供单条 run 内部 checkpoint。

权威链接：[当前算法](https://app.notion.com/p/3e08878b80198191b9e8cb69c1b4ea91)、[数学模型 v8](https://app.notion.com/p/3e08878b801981dea577c81a3ef73eb0)、[Coding Contract](https://app.notion.com/p/3e28878b801981dd804ec9517608986d)。参数状态见配置文档；working / experimental 尚未做研究有效性验证。

源码在 src/geo_llm_scheduler 下按 domain → scheduling/evaluation → moead/operators/macrosearch/rl → engine → experiments/cli 分层，archive 独立。配置、测试、文档、结果分别在 configs、tests、docs、outputs。主流程：十类初始化 → SSGS/exact → MOEA/D 子代 → Trigger → 共享 Q-learning 与同源 MacroSearch → 一次 Polish → 邻域替换；每个可行 exact 结果独立尝试 Archive。

## Development Workflow

200代的三算法对比、状态动作屏蔽及严重度预算实验见[20小时实验协议](docs/experiments/20h_generation_mask_budget.md)。服务器使用 `scripts/run_20h_campaign.py` 将开发集和独立验证集分开，自动冻结共同初始种群、逐条校验并跳过已完成任务。该协议为当前实验配置；核心算法默认行为保持不变。

GitHub [`atlantic0423/geo-llm-scheduler`](https://github.com/atlantic0423/geo-llm-scheduler) 的 `main` 是代码、测试、配置、文档和 CI 的权威版本。首次 baseline 后，常规修改从 `main` 创建 `codex/<topic>` 或 `research/<topic>` 分支，经 Pull Request、CI 和 review 后合并。不要直接在 `main` 上长期开发。

每个重要批次依次完成：读取 Notion 当前规格、修改与测试、commit/push、等待 GitHub Actions 通过、将 commit SHA/PR/CI 与规格映射同步到 Notion 09。详细约束见 [AGENTS.md](AGENTS.md)。

## Testing and CI

S4 的完整法/三项模块消融及四篇近期 Trans 算法的 Python 问题适配入口见
[实现与来源说明](docs/experiments/trans_python.md)。这些是独立研究候选；完整效果比较尚未完成。

本地统一门禁：

```powershell
.venv/Scripts/python scripts/validate_all.py
.venv/Scripts/python scripts/reproduce.py
.venv/Scripts/python -m pip wheel . --no-deps --wheel-dir dist
```

`validate_all.py` 执行 ruff lint/format、mypy、全部 unit/golden/integration/regression tests，并强制整体覆盖率不低于 80%、核心模块不低于 90%。GitHub Actions 在 Python 3.11 和 3.13 上执行相同门禁、确定性回放、wheel 构建和最小 CLI smoke，不依赖 Notion token、私有数据或本地路径。

## Reproducibility

固定实例、展开后的配置、master seed、源码 commit SHA 和 Python 环境共同标识一次运行。固定代数用于精确路径回放；wall-clock 停止会受机器负载影响。正式实验应保存 `summary.json`、trace、Archive、Q-table、输入和配置，并在方法间使用统一 HV/IGD+ 参考。

## Research Specification and Versioning

Notion 继续维护数学模型、当前算法框架、Coding Contract、研究决策、实验和任务；GitHub `main` 维护这些规格的当前代码实现。研究语义变化应先同步当前算法框架和决策，再修改实现与测试。Notion 09 日常记录 commit SHA、PR、CI 与测试结果；完整 ZIP 仅用于 milestone、release、论文 checkpoint 或可复现包。历史 Phase 0–9 ZIP 保留。

仓库未附开源许可证；公开可见不等于授予使用、修改或再分发许可，许可证由项目负责人另行决定。
