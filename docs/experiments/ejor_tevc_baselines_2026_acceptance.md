# 18 臂本地验收回执

研究分支 `research/v3-baselines12-ablation2-20261211`，起始提交 `4fdbcafcec94c3e92af711c16d0595cad87ea959`。

解释器为 `D:/Anaconda3/python.exe`，Python 3.13.5，NumPy 2.2.6，SciPy 1.15.3。验收只使用公开 Dev30 与合约输入，以及既有单元测试的内置夹具。

## 静态检查与回归

- `ruff check` 通过，`ruff format --check` 检查 17 个 Python 文件，均已格式化。
- `mypy --explicit-package-bases --follow-imports=silent` 检查 17 个 Python 文件，零错误。
- 本机绝对路径扫描零匹配，Markdown 旧式数学分隔符扫描零匹配。
- `pytest -q -rs tests/test_ejor_tevc_baselines_2026.py tests/test_v3_ablation6.py tests/test_default_algorithm.py tests/test_npgls_phase0.py tests/test_trans_runner.py` 实测 `97 passed in 33.95s`。其中新基线逐一测试固定工作量同种子、截止拒绝、7 类合约反例和独立 Exact，旧用例覆盖完整 28 例。

## 真实 Dev30 冒烟

预检 1,620 场及 30 个独立 Exact 起始指纹。正式门禁规模映射为 600/1200/2400 秒，实际只执行 18 臂 × 2 例，预算 12 秒，种子 29301。两例输入 SHA、结果顶层字段及前沿字段全部与旧六臂批次的对应 V3_FULL 记录吻合。

36/36 单场生成非空合法前沿。共 718 个终态见证，含各阶段重复存储共 1518 次独立 Exact 对账，误差为 0。36 场的截止后提交均为 0，最长墙钟 12.005508 秒。

12 个新增基线的结束 RSS 为 96.1–172.6 MiB，工作进程历史 RSS 峰值上界为 190.0 MiB。各臂步速见单场评估数和墙钟。Linux Python 3.12 与目标高并发资源表现待实测。

| 臂 | 50 任务墙钟 / Exact / 前沿 / RSS | 100 任务墙钟 / Exact / 前沿 / RSS |
|---|---:|---:|
| `EJOR_MASKED_PPO` | 12.0035 s / 160 / 4 / 97.8 MiB | 12.0038 s / 96 / 2 / 127.1 MiB |
| `EJOR_Q_ALNS` | 12.0034 s / 3139 / 8 / 96.1 MiB | 12.0027 s / 2294 / 6 / 130.3 MiB |
| `EJOR_DRL_LSH` | 12.0033 s / 3031 / 9 / 96.4 MiB | 12.0032 s / 2177 / 26 / 128.4 MiB |
| `EJOR_MLSM` | 12.0025 s / 2595 / 10 / 97.9 MiB | 12.0008 s / 1650 / 26 / 109.6 MiB |
| `EJOR_BB_SPACES` | 12.0000 s / 1755 / 6 / 96.5 MiB | 12.0008 s / 1514 / 21 / 152.4 MiB |
| `EJOR_BCMS` | 12.0017 s / 3242 / 32 / 96.4 MiB | 12.0007 s / 2343 / 19 / 132.3 MiB |
| `TEVC_R2D_EGO` | 12.0003 s / 229 / 9 / 127.0 MiB | 12.0021 s / 253 / 4 / 170.0 MiB |
| `TEVC_CMOEA_TS` | 12.0040 s / 2540 / 13 / 101.5 MiB | 12.0032 s / 1932 / 5 / 114.2 MiB |
| `TEVC_SAS_RELATION` | 12.0022 s / 2194 / 16 / 126.8 MiB | 12.0028 s / 1649 / 5 / 170.2 MiB |
| `TEVC_TIEA` | 12.0038 s / 3045 / 16 / 125.8 MiB | 12.0055 s / 2128 / 52 / 144.0 MiB |
| `TEVC_TMOEA` | 12.0016 s / 3309 / 9 / 103.1 MiB | 12.0048 s / 2532 / 40 / 172.6 MiB |
| `TEVC_AGOEA` | 12.0004 s / 2456 / 5 / 101.0 MiB | 12.0008 s / 2019 / 5 / 137.9 MiB |
| `V3_WO_INIT_RAND` | 11.7859 s / 2483 / 19 / 148.0 MiB | 11.8427 s / 1981 / 28 / 155.2 MiB |
| `V3_WO_P1_POLISH` | 11.7789 s / 2532 / 99 / 125.6 MiB | 11.8660 s / 1621 / 123 / 140.2 MiB |
| `EXT_MOEAD` | 12.0034 s / 3386 / 6 / 119.1 MiB | 12.0025 s / 2387 / 31 / 165.5 MiB |
| `EXT_NSGAII` | 12.0005 s / 2812 / 9 / 120.5 MiB | 12.0001 s / 2152 / 4 / 163.7 MiB |
| `EXT_SPEA2` | 12.0011 s / 2852 / 11 / 122.6 MiB | 12.0003 s / 2173 / 14 / 167.4 MiB |
| `EXT_EPS_IBEA` | 12.0017 s / 2930 / 17 / 123.1 MiB | 12.0008 s / 2198 / 9 / 162.9 MiB |

## 两个 v3 消融的实际账本

| 臂与实例 | raw / P1 / LP 分配秒 | P1 exact / P1 新档案成员 | LP 认证 | Pulse | GLS / B-DIFF / I05 / TDR |
|---|---:|---:|---:|---:|---:|
| `V3_WO_INIT_RAND` · F02_50 | 11.400 / 0.270 / 0.330 | 14 / 0 | 8/8 | 2 | 122 / 57 / 30 / 25 |
| `V3_WO_INIT_RAND` · F10_100 | 11.400 / 0.270 / 0.330 | 12 / 6 | 8/8 | 2 | 47 / 31 / 24 / 12 |
| `V3_WO_P1_POLISH` · F02_50 | 11.670 / 0.000 / 0.330 | 0 / 0 | 8/8 | 2 | 173 / 80 / 30 / 29 |
| `V3_WO_P1_POLISH` · F10_100 | 11.670 / 0.000 / 0.330 | 0 / 0 | 8/8 | 2 | 90 / 40 / 15 / 10 |

随机初始化两场各 100 位合法随机成员，BILL 与启发式成员均为 0。去 P1 两场均验证终态仍保留 1B 的 `stage0_zero_gap`。所有槽位、早段脉冲和主段机制有真实触发记录。

Q-ALNS 和 CMOEA-TS 的两场 12 秒 Dev30 冒烟均在论文预热期内。另在 K7_1 跑默认学习参数的固定工作量前缀，Q-ALNS 完成 12 次 TD 更新，Q 范数为 0.167080。CMOEA-TS 完成 50 次梯度更新，末层位移范数为 0.052201。两者的合约档案均独立 Exact 验真。

TMOEA 的核心结构实现以可获得摘要为依据，原文参数及各算子细节尚待全文核对。各论文其余适配与证据层级见 [选文与适配表](ejor_tevc_baselines_2026.md)。

## 文件与证据

新增 `docs/experiments/baselines_sources.json`、`docs/experiments/ejor_tevc_baselines_2026.md`、本回执、`tests/test_ejor_tevc_baselines_2026.py`，以及 `research/baselines2026/` 下的以下模块。

- `research/baselines2026/__init__.py`
- `research/baselines2026/_agoea.py`
- `research/baselines2026/_baseline_common.py`
- `research/baselines2026/_bb_spaces.py`
- `research/baselines2026/_cmoea_ts.py`
- `research/baselines2026/_drl_lsh.py`
- `research/baselines2026/_masked_ppo.py`
- `research/baselines2026/_memetic.py`
- `research/baselines2026/_mlsm.py`
- `research/baselines2026/_q_alns.py`
- `research/baselines2026/_r2d_ego.py`
- `research/baselines2026/_sas.py`
- `research/baselines2026/_tmoea.py`
- `research/baselines2026/campaign.py`

改动 `research/npgls/v3_ablation6.py`、`tests/test_v3_ablation6.py`。

逐场 JSON、预检、静态输出、pytest 输出、学习探针、续跑验真、汇总 CSV 与 SHA256SUMS 位于工作树的 `outputs/baselines2026_acceptance/`。
