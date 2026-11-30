# Step 3 空间骨架搜索开发试验

空间搜索只继承 MS。初始化尝试四类各 4 个骨架，建立容量 16 的种群库。每次以规则时序生成共同的 K20 曲线，按移除整条曲线后的超体积损失截断种群库，并保留两个目标端点。对贡献相同的骨架，优先删除与其余骨架最相近的一个。整条曲线拥有的重复点会共同参与归属计算。

200 任务可比较 `rule` 与 `hybrid_archive`。两臂基于同一规则曲线进行父代选择，混合臂为每个骨架额外付费生成七个学习槽，其解经 exact 校验后进入独立 Pareto 外档。两臂独立计时，包含数据载入、模型载入和实际解码。只提交在预算内完成 exact 的骨架事务。50 和 100 任务使用 `rule`。

## 运行

先从此工作树构建原生扩展，再将 `src` 和构建目录加入 `PYTHONPATH`。

```powershell
./scripts/build_neural_timing.ps1 -BuildDirectory build/neural_timing_step3
$env:PYTHONPATH = "$PWD/src;$PWD/build/neural_timing_step3"
python scripts/run_neural_spatial.py --data $FrozenData --index-sha256 $IndexSha --jobs 200 --case-index 0 --seed 31001 --arm rule --out $RuleOutput
python scripts/run_neural_spatial.py --data $FrozenData --index-sha256 $IndexSha --jobs 200 --case-index 0 --seed 31001 --arm hybrid_archive --checkpoint $Checkpoint --checkpoint-sha256 $CheckpointSha --out $HybridOutput
python scripts/verify_neural_spatial_pair.py --data $FrozenData --rule $RuleOutput/result.json --hybrid $HybridOutput/result.json --out $PairAudit
```

目录须为新目录。默认墙钟为 50、100、200 任务各 600、1200、2400 秒。仅开发筛选可用 `--seconds` 缩短预算。终态档案写出 MS、开始时刻和 exact 目标值，可离线重新计算。

成对验收会重新评估两臂终态档案的可行性、Flow 与 Bill，核对共同初始化与骨架流前缀，在同一个评价坐标系重算终态 HV 和墙钟归一化 HV 面积，并比较 $1.02 F_{\mathrm{best,initial}}$ 约束内的最低 Bill。报告应保留每个实例和种子的原始配对。
