# Step 4 锁定空间的末段精修

研究入口沿用 Step 3。在纯规则 K20 或规则 K20 加七个学习槽上加 `--terminal-polish`，外层搜索于总墙钟的 95% 停止，剩余预算内仅精修当时 exact 外档中的候选。取样顺序覆盖 Flow 端、Bill 端、最大归一化前沿间隙两侧和中间点，按机器选择与实际开始时刻去重。其余冻结外档成员也可作为源。

精修共享原有的 `FastRightShiftPolish`、`ActivePack`、`PeakCoalition` 提议接口，每个源每个算子最多接收三条提议，且各提议从同一冻结源生成。完整候选按 exact 检查。机器选择、OS 和未选操作时刻冻结，入档时重算 waits。精修结果只进入外档，原种群库保持在 95% 时的版本。

预算包含初始化、外层展开、精修构造、exact 和入档。已有的单次算子调用同步完成，超时返回的候选不入档，超时量记入账本。若已用遍冻结外档，精修可以提前结束。账本保留切换前外档、每算子的机会与时间、被评候选、TOU 与区域需量分解。

## 同臂开发对照

按 [Step 3 入口](neural_timing_step3.md) 配置本地环境与冻结输入。对同一个数据、种子、计时配置和 `--arm` 跑两次。连续搜索臂使用原命令，精修臂加 `--terminal-polish`，两次使用不同的新输出目录。各规模默认预算保持 600、1200、2400 秒，精修时段分别为最后 30、60、120 秒。

```powershell
python scripts/verify_neural_terminal_pair.py --data $FrozenData --continuation $ContinuationOutput --polished $PolishedOutput --out $PairAudit
```

验证器重放已评精修候选，检查冻结时序、完整 exact、截止时间、外档变动与 waits，再在同一评价框重算两臂终态 HV 和 HV–时间面积。报告同一精修运行从切换到终态的收益，以及相对将末段还给空间搜索的终态收益。固定 Flow 的账单比较使用相同的上限，即 $1.02 F_{\mathrm{best,initial}}$。

本轮接入及本地验证属于开发进展。正式多臂矩阵、公开 Dev 动机图与后续盲测沿用研究计划和原有隔离口径。
