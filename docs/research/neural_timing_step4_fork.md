# Step 4 共享切换状态的尾段对照

研究入口的 `--terminal-fork` 用总预算的前 95% 计算一次共同空间搜索前缀。其余两个分支各获得总预算的 5%，分别继续空间搜索和只精修已认证档案。每个分支按逻辑完整预算单独评分。运行器另外记录实际公共前缀用时、尾段用时和物理总用时。

`snapshot.json` 固定切换时的父代库和参考框、外档完整 exact 候选、搜索去重状态、计数、随机数状态和已抽取但尚未完成的空间提议。精修使用已提交外档。继续搜索先重试中断提议，沿用其原提议与已推进的 RNG。超截止的完整排程不计入公共前缀。输出包含快照 SHA256 和两支终态，校验器重放档案及精修候选并复核分支前缀。

```powershell
python scripts/run_neural_spatial.py --data $FrozenData --index-sha256 $IndexSha --jobs 200 --case-index 0 --seed 31001 --arm rule --terminal-fork --out $RuleFork
python scripts/verify_neural_terminal_pair.py --data $FrozenData --fork $RuleFork --out $ForkAudit
```

## 公开 Dev 首批筛选

首批只允许 F05、F06、F09 和 F10 的 200 任务实例。显式指定 `--dev-case`，启动参数中的 `--index-sha256` 使用公开 Dev 的 `manifest.json` SHA256。两个空间入口共用合法域、初始化见证、父代库规则和终点精修。单点 EST 每个已完成骨架只提交一份 exact 排程。纯规则 K20 的两支共用上述快照。默认总预算为 2,400 秒。

```powershell
python scripts/run_neural_spatial.py --data $PublicDev --index-sha256 $DevManifestSha --jobs 200 --dev-case F05_200 --seed 31001 --arm est --terminal-polish --out $Est
python scripts/run_neural_spatial.py --data $PublicDev --index-sha256 $DevManifestSha --jobs 200 --dev-case F05_200 --seed 31001 --arm rule --terminal-fork --out $RuleFork
python scripts/verify_neural_terminal_pair.py --data $PublicDev --fork $RuleFork --est $Est --out $PairAudit
```

比较按实例与种子配对。在单一实例的三个终态档案上建立共同 HV 评价框，先报告每例，再汇总。固定 Flow 的账单上限使用 $1.02 F_{\mathrm{best,initial}}$。等墙钟为主，按前缀与尾段拆解 HV 为辅。首批规模服务于工程和机制筛选。
