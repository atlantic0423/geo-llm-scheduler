# Stage 0A / 0B 双容器运行手册

两个容器分别预检，使用同一源码、同一份 formal/cases 与同一持久输出目录。共享文件系统须支持 POSIX 文件锁及同卷 rename。先核实持久目录、磁盘、cgroup 余量以及两个容器能相互读到新建文件。每个容器从一个 worker 起步。

## 本地封存与传输

在冻结工作树的 PowerShell 中执行。部署时按项目约定先核对 GitHub 对应版本。若远端尚无冻结提交，先在获得相应授权后完成版本同步。以下传输和运行命令供正式部署时使用。原 case 与 reference 的字节、换行必须保留。

~~~powershell
$branch = 'research/stage0a-outer-config-20261127'
git fetch --prune origin
git status --short --branch
git rev-parse HEAD
git ls-remote --heads origin $branch
git bundle create ../stage0.bundle $branch
git bundle verify ../stage0.bundle
$cases = (Resolve-Path ../component-search-v4-20261117/outputs/irace_integration/formal/cases).Path
tar -cf ../stage0-cases.tar -C (Split-Path $cases) cases
Get-FileHash ../stage0.bundle,../stage0-cases.tar -Algorithm SHA256
scp -P 20003 ../stage0.bundle ../stage0-cases.tar root@202.199.6.253:/workspace/zhouhanyu/
~~~

首次在 20003 新目录部署，核对以下两个文件 SHA 与本地回执以及检出提交。20005 使用同一持久检出和数据。

~~~bash
set -eu
cd /workspace/zhouhanyu
sha256sum stage0.bundle stage0-cases.tar
git clone -b research/stage0a-outer-config-20261127 stage0.bundle stage0-source
git -C stage0-source bundle verify ../stage0.bundle
git -C stage0-source rev-parse HEAD
mkdir -p stage0-data
tar -xf stage0-cases.tar -C stage0-data
~~~

## 两端环境与预检

两端使用相同 Python 与依赖版本，离线环境使用已有 wheelhouse。新 shell 需恢复环境变量和函数。两个节点的 hostname 应可区分。

~~~bash
cd /workspace/zhouhanyu/stage0-source
python -m venv /tmp/stage0-venv
. /tmp/stage0-venv/bin/activate
python -m pip install -e '.[dev]'
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CASES=/workspace/zhouhanyu/stage0-data/cases
export CAM=/workspace/zhouhanyu/stage0-20261127
hostname
df -h /workspace/zhouhanyu
mkdir -p "$CAM/logs"
s0() { python scripts/stage0_campaign.py "$@" --cases-root "$CASES" --campaign-dir "$CAM"; }
~~~

在一端执行 prepare，结束后两端分别执行 preflight。

~~~bash
s0 prepare
s0 preflight --workers 1
~~~

prepare 绑定源码、配置与 24 份原 case 表头的独立哈希，并锁定每例正外部尺度。preflight 在三模板上实际重建初始化，比较有序种群与档案，独立 exact 验真，运行单测并检查资源。Linux 门禁结合主机、CPU 亲和与 cgroup v1/v2，预留 2 GiB，以每 worker 1.5 GiB 估算。实机画像在放大并行度前复核。

## 双分片启动

20003 设 SHARD=1/2，20005 设 SHARD=2/2。每端执行下面的函数定义。每阶段等两端都完成，才执行下一阶段。日志与 PID 随 campaign 持久保存。

~~~bash
export SHARD=1/2
# 20005: export SHARD=2/2
launch() {
  phase="$1"
  k=$(echo "$SHARD" | cut -d/ -f1)
  stem="$CAM/logs/$phase-$k-$(date +%Y%m%d-%H%M%S)"
  cmd=(python scripts/stage0_campaign.py run --phase "$phase" --shard "$SHARD" --workers 1 --cases-root "$CASES" --campaign-dir "$CAM")
  printf '%q ' "${cmd[@]}" > "$stem.cmd"
  nohup "${cmd[@]}" > "$stem.out" 2> "$stem.err" < /dev/null &
  echo $! > "$stem.pid"
}
launch label
s0 status
~~~

达到 54/54 后，在一端拟合，再在两端分别 launch diag。60/60 后在一端分析。

~~~bash
s0 analyze --phase label
launch diag
s0 status
s0 analyze --phase diag
~~~

本批按用户确认连续执行 0A 与 0B。A/B/C 随诊断报告保留，三个档位均进入 0B，前缀及收据完整性逐项校验。任务在独立 attempt 中写入并原子发布。崩后重发相同 shard，逐项校验已完成收据，仅重算中断的任务。校验失败保留原件供排查。

0B 独立模式在两端运行第一行，72/72 后在一端分析。配对独立种子由固定 master、实例、原种子及 checkpoint 比例派生。

~~~bash
launch independent_suffix
s0 status
s0 analyze --phase independent_suffix
~~~

0B 复用模式在两端先 launch replay。6/6 后分别 launch same_stream。抽查固定 f09、32001，覆盖三个规模和两个比例，核对有序种群、档案、评价计数、子代数及最终 RNG 摘要。真实墙钟抖动可能使复用门失败，届时可显式运行独立模式。48 个干预后缀的 9.80 h 另加 6 个 P0 恢复抽查约 1.225 核时。两种模式单独存储与分析。

~~~bash
launch replay
s0 status
launch same_stream
s0 analyze --phase same_stream
~~~

## 报告口径

- 0A 标签 21.00 核时，诊断 23.33 核时。fit/as_model.pkl 与 as_fit_report.json 封存模型、CV、最佳常数与按规模最佳臂。下界取 18 个不同初始化 HV 的 10% 分位，三臂同前缀核对。标签面板另报嵌套留一实例的 AS 对照。
- 外部尺度取原 reference.json 的档案按该实例 metric.json 重评分后的正 HV。六例均过 $-0.01$、12 个 Bandit 都有决策且合并 p95 小于 1 ms 为 A；六例全低于界或 p95 至少 1 ms 为 C，其余为 B。输出每例两种子的配对差与跨规模等权均值。诊断五臂中，P0 有独立静态对照。其余模板记录路由相同或缺测。六例门控只用于工程诊断。
- 独立模式 72 个后缀约 14.70 核时。满 60 秒且至少一槽后的首个合法边界切回 P0。每个效应按同前缀 P0 配对，除以预先冻结的实例尺度。
- 1A 采用保守操作定义。至少一个固定干预臂在六例上均出现同例两种子方向一致的早晚反转。在六个配置实例中每次留出一个完整实例，固定 Ridge 正则强度为 1，比较状态加时钟、纯时钟与常数的策略收益。状态取分叉前归一化档案 HV、档案大小、累计 exact 速率。仅在独立模式中，反转证据与严格高于两个基线的平均留出收益同时成立时放行。报告保留逐例原值。

## 停写、打包与回收

确认两端均已结束写盘与日志后执行。清单列相对路径、长度、SHA256，索引自身和锁文件除外。外部整包 SHA 用于验证索引。留存服务器原件直至本地复核完成。

~~~bash
s0 status
s0 pack-manifest > /tmp/stage0-pack-log.json
cd "$(dirname "$CAM")"
tar -cf stage0-return.tar "$(basename "$CAM")"
sha256sum stage0-return.tar
~~~

在本地独立目录执行。先核对整包 SHA 与服务器回执，然后逐文件校验。

~~~powershell
New-Item -ItemType Directory -Force outputs/stage0-return | Out-Null
scp -P 20003 root@202.199.6.253:/workspace/zhouhanyu/stage0-return.tar outputs/stage0-return/
Get-FileHash outputs/stage0-return/stage0-return.tar -Algorithm SHA256
tar -xf outputs/stage0-return/stage0-return.tar -C outputs/stage0-return
$dest = Resolve-Path outputs/stage0-return/stage0-20261127
$entries = (Get-Content -Raw -Encoding UTF8 "$dest/pack-manifest.json" | ConvertFrom-Json).files
foreach ($e in $entries) {
  $p = Get-Item -LiteralPath (Join-Path $dest $e.path)
  if ($p.Length -ne $e.bytes -or (Get-FileHash -LiteralPath $p.FullName).Hash -ne $e.sha256) { throw $e.path }
}
$entries.Count
~~~


## 复审缺陷与验收位置

| 原因与影响 | 整改与回归证据 |
|---|---|
| 快照复用 pre-interleave 入场时间，决策后保存时引擎与 LS、GS4 可能错位；重建对象和邻域还会给恢复路径单独计时。 | 三方共享或同时暂停逻辑钟，在冻结边界重读预算；恢复重建完毕后统一释放。非零 I/O 的无快照、连续写盘和两点恢复对拍覆盖种群、档案、评价和 RNG。 |
| 预轮询按 95% 阈值先结主段，真实 terminal hook 再入账；短预算会把空轮询误当作真实决策。 | 主段结算挂在首个末段候选之前；阈值只禁止下一次主段切换。逐个决策样本单独落盘，零样本分位留空。AS 推理计入预算及总遥测。 |
| 仅凭文件名无法发现替换的前缀；源实例大小和一个浮点分数不足以证明标签身份。 | 用原 irace 表头 SHA 锁定实例、校准和指标，以冻结参考档案重评分；绑定 54 个键、实际选臂、种子、预算、七动作审计和前缀 HV。对损坏的 case、快照、结果或模型拒收。 |
| 同一实例三臂被当作三份归一化样本。在线奖励与终局评价可能被同一帧污染。 | 同前缀三份初始化 HV 必须相等，每例只入分位数一次。反事实更换外部 metric 后，要求窗口、提交、档案和 RNG 完全一致且外部评分改变。 |
| 分叉后的策略沿用全局窗号，第一干预窗可能永不回退。重连复合 sink 可能丢失业务回调；对缓存快照与自身比较无法验证恢复。 | 保留全局日志，单窗策略以分叉为局部起点；按业务与观察回调重绑。测试读取恢复入口中的真实 LRU、对象身份与候选通知次数，核对 30% 连续续写至 65%。 |
| 以控制器配置代替实际算子调用，会漏掉 GS4 空提案回退使用旧权重或 cap 的问题。 | 在真实父代选择、变异抽样、引擎出生替换和 LS 回流处取证，另以假钟检查 60 秒后两个 cap 同时回到 2。 |
| 通过缩时冒烟不能证明实机 P0 后缀可位级复用；同一路由也不提供独立运行的反事实。 | 单设连续 P0 恢复抽查；失败关闭 same_stream。诊断记录标明实际配对、路由相同和缺测，补标集的留出比较使用实测三臂标签。 |

专项测试位于 tests/test_stage0a_outer_config.py 和 tests/test_stage0_campaign.py。真实 50 任务冒烟使用绑定到原 case 的实例、校准和 metric，五臂及后缀返回的全部种群与档案重新 exact 验真。短冒烟使用按短预算缩小的驻留窗；正式 60 秒边界由独立事件成本钟测试覆盖。
