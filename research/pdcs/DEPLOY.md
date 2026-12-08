# PDCS 离线运行

部署包内置公开 Dev30、Contract28、冻结 CPU T1 权重、Linux x86-64 CPython 3.12.12 和离线 Python 依赖。Linux 需要 glibc 2.28 或更新版本、Bash、tar、sha256sum 和至少 2 GiB 可用磁盘。资源检查保留 2 GiB 可用内存，并按每个工作进程估算 768 MiB。

```bash
sha256sum -c SHA256SUMS
bash scripts/pdcs_server.sh bootstrap
bash scripts/pdcs_server.sh preflight --output runs/preflight
bash scripts/pdcs_server.sh quick --cases F04_100 F07_100 F08_100 F10_100 --seeds 52001 --workers 1 --output runs/quick
bash scripts/pdcs_server.sh 1200 --seeds 52001 52002 52003 52004 52005 --workers 1 --output runs/size100
bash scripts/pdcs_server.sh full --seeds 52001 52002 52003 52004 52005 --workers 1 --output runs/full
bash scripts/pdcs_server.sh aggregate runs/quick --out runs/quick/summary
```

协议 v5 默认四臂为 base、early_lp_only、early_lp_coalition_nodual 和 pdcs_full。三个研究臂共享早期调时，两个搬块臂共用父本轮换，只切换是否使用影子价格。同一物理排程和同一 Flow cap 的已认证价格可跨脉冲复用，记录当前认证、缓存和无价格三类来源。两种功率配置默认全部启用。用 `--arms base pdcs_full` 限定算法，用 `--power-regimes legacy:1:1:1 varfreq:0.35:1:0.35` 明确指定参数。重复使用完全相同的命令，会重放已有结果的 exact、核对摘要，再跳过已验证组合。不同实验矩阵用独立目录。Linux 可通过 `--workers 4 --pin-cores 2 3 4 5` 为每个工作进程指定一颗处在进程有效 CPU 范围内的独立核心。

预检复核源码、配置、58 个公开输入与 3 组冻结权重的 SHA256，打印 Python、NumPy、SciPy、HiGHS、PyTorch 和资源信息。随后对公开 F07_50 的两种功率口径各作 5 秒 PDCS 烟雾。正式预算包含该次算法初始化、T1 权重就地加载和所有求解。进程启动时只用合成一任务预热数值运行库。

120 秒及以上的预算，末段八档 LP 保留至少 2.5 秒或总预算的 2%，取较大值。18 秒烟雾为八档 LP 保留 1.2 秒，另留交接余量。所有臂使用同一时钟。到期仍在执行的同步调用可晚返回，其结果不能在截止后提交。

## 双容器长跑

用相同的案例、种子、算法、功耗和预算参数在本机生成一次全局分片计划。每个实例、种子和功耗的四臂进入同一个分片。服务端各自从同一计划选取 shard 0/2 或 1/2，并设置计划指定的进程数及互斥物理核。以独立目录运行各分片。

```bash
python research/pdcs/campaign.py --sizes 50 100 200 --power-regimes varfreq:0.35:1:0.35 --seeds 52001 52002 --output plan-only --shard-workers 11 11 --write-shard-plan SHARD_PLAN.json
bash scripts/pdcs_server.sh full --power-regimes varfreq:0.35:1:0.35 --seeds 52001 52002 --output runs/shard0 --workers 11 --pin-cores 0 1 2 3 4 5 6 7 8 9 10 --shard 0/2 --shard-plan SHARD_PLAN.json
bash scripts/pdcs_server.sh aggregate runs/shard0 runs/shard1 --out runs/summary
```

绑核数字仅作示例。正式启动使用最新资源采样中两个容器互斥的物理核。三个研究臂在 600、1200 和 2400 秒预算共享 8、12 和 16 次脉冲。粗排档独立供 T1 与 Pass1 使用。早期 LP 允许沿精排档接力，迁移对齐解独立保存。两类精排在 T1 与 Pass1 完成后进入共同终端 LP 档。协议 v3、v4 的历史四臂计划仍可独立读入、复演和汇总。逐脉冲的物理和初始 HV 归因在运行记录和汇总表中保存。留存以 MS 和开始时刻相同的物理见证计，原解在 LP 或对齐后换时刻会改变身份。共同 cap 使用同组初始化最小 Flow，包含 1.25 档。
