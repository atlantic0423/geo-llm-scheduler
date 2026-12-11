# EJOR / TEVC 十二基线与 v3 补充消融

本地工程验收使用公开 Dev30 和合约集，入口默认包含 18 臂。期刊年份按正式卷期或 Early Access 确认，因此少数 2025 年卷期的论文使用 2024 年分配的 DOI。SAS 采用 Hao 等论文的多目标实验组合。TMOEA 的方法来源达到完整摘要，细节与默认参数层面的复现仍待论文全文。所有移植均使用本项目的 Exact 双目标及可行性。

| # | 实验臂 | 英文论文全称 | 期刊年份 | DOI | 类别 | 机制 | P/D 适配与偏差 |
|---:|---|---|---|---|---|---|---|
| 1 | `EJOR_MASKED_PPO` | Solving the paint shop problem with flexible management of multi-lane buffers using reinforcement learning and action masking | EJOR 2026 | [10.1016/j.ejor.2025.12.017](https://doi.org/10.1016/j.ejor.2025.12.017) | AI | 按动作掩码构造排程，用带值基线、GAE 和裁剪的 PPO 从零更新。 | 缓冲区动作映射成合法工序、P/D 路径和 Prefill 等待。采用共享的小型 NumPy 网络，保留 2,048 步、10 epochs、64 minibatch、裁剪 0.2、折扣 0.99，以当前实例内的 Exact 标量反馈替代跨实例训练。 |
| 2 | `EJOR_Q_ALNS` | Integrated trucks assignment and scheduling problem with mixed service mode docks: A Q-learning based adaptive large neighborhood search algorithm | EJOR 2026 | [10.1016/j.ejor.2025.12.036](https://doi.org/10.1016/j.ejor.2025.12.036) | AI | 模式扰动、三种破坏修复动作、停滞终止的内层退火、二状态 Q 更新和机会成本惩罚。 | 码头模式映射成保持 P、保持 D、跨区切换三类合法路由扰动。局部用 Exact 标量改善率，保留 200 回合暖启动、20 次停滞、0.50 学习率、0.70 折扣、0.99 探索衰减。 |
| 3 | `EJOR_DRL_LSH` | Deep reinforcement learning for solving the stochastic e-waste collection problem | EJOR 2025 | [10.1016/j.ejor.2025.04.033](https://doi.org/10.1016/j.ejor.2025.04.033) | AI | PPO 选择启发式，以新全局最优奖励训练，原生精英池用于路径重连。 | 重启、11 个结构邻域和路径重连映射到重复 OS、区域、合法路径和 Prefill 等待。使用每回合 128 决策的 NumPy PPO，并按独立回合采样 Flow/账单偏好。 |
| 4 | `EJOR_MLSM` | A multi-start local search matheuristic for the capacitated arc routing problem with irregular services | EJOR 2026 | [10.1016/j.ejor.2025.07.032](https://doi.org/10.1016/j.ejor.2025.07.032) | 非AI | 多起点路线列池、真实二进制主问题、两种邻域生成列、Exact 接受反馈。 | 每个区域列包含作业子集、合法路径和实际开始时间。HiGHS 解一作业一列及一地区一列的覆盖，同一计费时长下计算真实区域 TOU 和需量，重组后重新确定实际时长和 Exact 目标。 |
| 5 | `EJOR_BB_SPACES` | Green scheduling with time-of-use tariffs and machine states: Optimizing energy cost via branch-and-bound and bin packing strategies | EJOR 2026 | [10.1016/j.ejor.2025.06.026](https://doi.org/10.1016/j.ejor.2025.06.026) | 非AI | TOU 事件候选箱、贪心装箱上界、时序分支定界。 | 完全固定 Decode，从同区域抽取至多四个 Prefill 重新装箱，用删除未摆放操作后的账单下界。站点和设备的开关机状态由项目功率模型取代，定界仅针对该有限择时邻域。 |
| 6 | `EJOR_BCMS` | Solving soft and hard-clustered vehicle routing problems: A bi-population collaborative memetic search approach | EJOR 2025 | [10.1016/j.ejor.2025.02.021](https://doi.org/10.1016/j.ejor.2025.02.021) | 非AI | 双后代种群分别用边组装与组匹配，执行双层 VND，再以质量与距离协同留存。 | 用 P/D 路径地域组和重复工序优先序取代车辆与客户簇，用运行时作业聚类、区域负载构造及优先序下降替换原车辆簇划分和 LKH。保留种群 10、质量距离权重 0.5、重构门槛 0.7。 |
| 7 | `TEVC_R2D_EGO` | Many-to-Few Decomposition: Linking R2-based and Decomposition-based Multiobjective Efficient Global Optimization Algorithms | TEVC 2025 | [10.1109/TEVC.2024.3434511](https://doi.org/10.1109/TEVC.2024.3434511) | AI | 逐目标 GP、角向 DE 全局替换、矩匹配 ETI 和逐方向最大值的贪心批选。 | 使用 $4N$ 随机键，保留 200 方向、50 次代理迭代、批量 5。用 32 点 LHS 和最多 128 个在线精确样本控制高维成本。GP 用固定尺度并由样本和代理均值估理想点，省去 DACE 各维调参与独立完整的均值极值搜寻。 |
| 8 | `TEVC_CMOEA_TS` | Learning-Based Temporal Sequence of Constrained Handling Selection for Constrained Multi-Objective Evolutionary Optimization | TEVC 2026 | [10.1109/TEVC.2025.3584207](https://doi.org/10.1109/TEVC.2025.3584207) | AI | 用目标 DQN 对三种约束处理和三种变异的九个组合在线赋值，维护 TA 与 FP。 | 用 $4N$ 键。由于解码会修复硬约束，以受资源冲突拒绝的 Prefill 延时请求比例作为内部 CV，以在线 TA 代替已知 PF。保留论文 DQN 各层宽度及 replay/target 口径，环境选择按整代更新。 |
| 9 | `TEVC_SAS_RELATION` | Expensive Optimization via Relation | TEVC 2026 | [10.1109/TEVC.2025.3542303](https://doi.org/10.1109/TEVC.2025.3542303) | AI | 取该论文多目标实验的 SAS 组合，分类精确种群成对关系，投票排序未评估候选后送 Exact。 | 使用 $4N$ 键与紧凑的三类成对网络。自适应切分 Pareto 排名并处理单一类别，使用 50 个本场训练记录、三轮代理优化及最多 25 个 exact 新点。 |
| 10 | `TEVC_TIEA` | A Two-Individual Evolutionary Algorithm for Cumulative Capacitated Vehicle Routing With Single and Multiple Depots | TEVC 2025 | [10.1109/TEVC.2024.3361910](https://doi.org/10.1109/TEVC.2024.3361910) | 非AI | 双个体、定向 AB 循环、子环合并、首次改进 VND、质量距离更新和自适应记忆。 | 把路径的有向边映射到工序优先序，资源合法性由 SSGS 保证，原车辆超载惩罚在该表示中无对应量。保留变异概率 0.3、长度 2、更新阈值 150、记忆 5,000。 |
| 11 | `TEVC_TMOEA` | A Tree-Based Multiobjective Evolutionary Algorithm for Energy-Efficient Hybrid Flow-Shop Scheduling | TEVC 2025 | [10.1109/TEVC.2024.3411661](https://doi.org/10.1109/TEVC.2024.3411661) | 非AI | 分解、原生树档案、五邻域轮盘、TOPSIS 交叉、邻域交换及反向候选。 | 使用确定性的 AVL 原生档案，优先序与路由及等待代替速度决策。种群 50、均匀轮盘和三次停滞是本项目适配参数。 |
| 12 | `TEVC_AGOEA` | Adaptive Grouping-Based Offspring Generation for Sparse Large-Scale Multimodal Multi-objective Optimization | TEVC 2026 | [10.1109/TEVC.2026.3685860](https://doi.org/10.1109/TEVC.2026.3685860) | 非AI | 自由子种群的粗细分组、按掩码引导繁殖、周期检视和分区开发。 | 以固定合法参考键上的稀疏改动代替零值稀疏性。保留种群 100、周期 10、四组多项式变异，子群区分按核心掩码重叠进行。 |

完整作者、卷期及核验证据见 [baselines_sources.json](baselines_sources.json)。`author_code` 为空表示本轮未能核实对应算法的公开作者实现。BCMS 的公开手稿文本见 [正文镜像](https://www.scribd.com/document/971695755/Solving-Soft-and-Hard-Clustered-Vehicle-Routing-Prob-2025-European-Journal-o)。

## 评价与预算

- 离散适配使用同区合法 MS、重复工序 OS、Prefill 等待偏移。连续适配保留 $4N$ 键的路由、优先序和无目标等待修复。
- 所有完整候选通过 `EvaluationGateway`，被动档案只接受 Exact 的 Flow 与 TOU 加需量账单。R2/D-EGO 和 SAS 的预测只选下一批候选。原生档案、PPO 精英池、TA/FP、进化种群独立。
- 学习从本场的随机初始化开始，线上采样、梯度、Q 更新、GP 拟合和 MILP 时间都记入同一墙钟。每个进程使用一个 CPU，在线学习参数和模型从本场创建。
- 统一保留 `EXT_MOEAD`、`EXT_NSGAII`、`EXT_SPEA2`、`EXT_EPS_IBEA`，初始规则沿用 `component_random`，由 campaign 安装截止守卫。
- 默认 Dev30 30 个输入乘种子 29301、29302、29303，共 1,620 场。50/100/200 任务对应 600/1200/2400 秒。短预算用 `--seconds`。种子可重放固定工作量前缀，实际时钟下的迭代数取决于本机负载。JSON 中的 `rss_at_finish_bytes` 记录当场结束时的 RSS，`peak_worker_rss_bytes` 是工作进程历史峰值，也是单场峰值上界。

## 两个新增单因素臂

- `V3_WO_INIT_RAND` 传入 `initialization_arm="EXT_MOEAD"`，记录真实初始化器、成员来源计数和初始化指纹。P1、ShadowPulse 及 LP 预算沿用完整 v3。
- `V3_WO_P1_POLISH` 将完整 v3 的 P1 预算全额归还 raw，LP 保持原配额。真实 P1 标签为 `LSV2:RIGHTSHIFT`、`LSV2:TERMINAL_A7`、`LSV2:TERMINAL_A8`。这些标签在本臂所有阶段均为零。允许来自 ShadowPulse 和 1B LP 的 `stage0_zero_gap` 见证进入终态，并核对它在 raw 与 P1 评价计数中为零。
- 旧六臂仍由原入口支持，`V3_ABLATION_ARMS` 等于原六臂，`V3_ALL_ABLATION_ARMS` 包含八臂。统一入口可用 `--arms` 显式选择任意组合。

## 预检、续跑和离线验真

设置 `PYTHONPATH=src`。从 checkout 运行模块，可用 `--dev` 给出公开开发包根目录。该根目录应同时包含 `manifest.json`、`dev_30` 和 `contract_28`。输入 SHA 以包根目录的总 manifest 为准。下面的目录是待传入的本地参数。

```text
python -m research.baselines2026.campaign --dev PUBLIC_DEV_ROOT --output OUTPUT/preflight --workers 6 --preflight
python -m research.baselines2026.campaign --dev PUBLIC_DEV_ROOT --output OUTPUT/smoke --workers 6 --instances F02_50 F10_100 --seeds 29301 --seconds 12
python -m research.baselines2026.campaign --dev PUBLIC_DEV_ROOT --output OUTPUT/smoke --workers 6 --instances F02_50 F10_100 --seeds 29301 --seconds 12 --verify-only
```

Linux 可加 `--cpus` 传入物理核代表对应的逻辑编号。每个单场 JSON 原子写入 `runs/`，保存输入和配置 SHA、源码内容 SHA、计时、Exact 全前沿与阶段来源。已落盘单场通过 SHA 和独立 Exact 重放后可跳过。校验使用存储的 MS、OS 与 starts，保留使用合法等待得到的时序见证。生成的 `SHA256SUMS` 包含本次请求的矩阵和其单场文件。
