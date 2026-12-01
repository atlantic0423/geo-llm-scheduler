# 选择性 K4 在线对照

公开开发筛选使用四个冻结的 200 任务实例，配对种子为 31002。每个实例先跑一种策略，再跑另一种。两臂共享初始化、合法域、父代筛选、外档和最后 5% 的锁 MS 精修。每臂的 2,400 秒包括加载、初始化、外层和精修。

控制臂对每个空间骨架精确评一个 EST 时序。试验臂首先也评 EST。初始化全部采用同一 EST 口径。进入外层搜索后，距离上次已提交的 K4 至少 16 个已评骨架才可再展开。候选的 EST 账单须在满足 $F\le1.02F_{\mathrm{EST}}$ 的历史档案最低账单上方 2% 以内。如果该 Flow 上限内还没有档案点，也可展开。配额未使用时不产生可用于密集扩展的余额。

K4 固定重用本轮固定骨架回放的 0、1、10、19 槽。共同 EST 只向档案提交一次，其余三槽全部经同一 exact 路径检查。候选的曲线参与库内筛选和外档。每次展开记录骨架序号、EST 两目标、历史参照账单、留库状态及归档次数。介入只发生在 95% 搜索阶段内。

## 运行与验收

```powershell
python scripts/run_neural_spatial.py --data $PublicDev --index-sha256 $DevManifestSha --jobs 200 --dev-case F05_200 --seed 31002 --arm est --terminal-polish --out $Est
python scripts/run_neural_spatial.py --data $PublicDev --index-sha256 $DevManifestSha --jobs 200 --dev-case F05_200 --seed 31002 --arm selective_k4 --terminal-polish --out $K4
python scripts/verify_selective_k4_pair.py --data $PublicDev --baseline $Est --candidate $K4 --out $PairAudit
```

主指标为同例共同参考框下的终态 HV。另报时间平均 HV、共同初始化最快 Flow 的 102% 内的最低电费、完成骨架数、实际 K4 展开占比和留库率。当前固定配额属于事先指定的开发候选。
