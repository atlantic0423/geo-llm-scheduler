# I05 Stage 1 research entry points

This package is opt-in. Activate the worktree explicitly before importing the package.

PowerShell:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B -m research.i05.contracts --dev $public --output $contractReceipt
python -B -m research.i05.stage1 --dev $public --cal $calibration --mode smoke3 --workers 3 --time-200 --output $smoke
python -B -m research.i05.end_to_end --dev $public --cal $calibration --mode smoke --case F01_50 --workers 4 --output $bridge
```

`$public` points at the public Dev/contract input directory with its original manifest. `$calibration` points at the existing frozen calibration collection, containing `DEV30_RESULTS.json` (the runner consumes only each case's calibration key) and `assets/calibration_{50,100,200}.json`. Both are explicit paths so the executors cannot silently switch power or input versions. All smoke commands are safe to resume with the same source and inputs. Each campaign resumes at its completed unit boundary; an interrupted unit restarts from the same seed. Stage 1 can use `--reuse-prefix` for matching pre-existing public prefix evidence.

## Offline Linux shards

Use a reviewed commit, its exact file tree, the public manifest, and the frozen calibration collection. Each container receives an exclusive physical CPU list consisting of one logical CPU ID per physical core in its Linux scheduling namespace. If the containers share a host, assign the lists from disjoint host cpusets. The script validates each local affinity and cgroup memory headroom; it cannot validate another container's CPU namespace from inside the local one.

```bash
bash research/i05/offline_shard.sh 0 "$DEV" "$CAL" "$OUT" "$PHYSICAL_CPU_IDS" "$REVIEWED_COMMIT"
bash research/i05/offline_shard.sh 0 "$DEV" "$CAL" "$OUT" "$PHYSICAL_CPU_IDS" "$REVIEWED_COMMIT" --execute --end-to-end
```

On the other container pass shard `1` and its separately assigned CPU list. Without `--execute` the script produces preflight manifests and performs a tiny local HiGHS check. Without `--end-to-end` it stops after the contract checks and full Stage 1 summary. Stage 1 supports `--include-secondary` when called directly. Stage 1 and the end-to-end campaign write per-unit checksums, config/source identity, and top-level `SHA256SUMS`. Completed end-to-end units are independently re-evaluated on resume. Use identical baseline options in both shards. Both campaigns count initialization and use their declared time slices.

For the default 30-instance, four-arm long matrix, six seeds are approximately 8.75 core-clock hours with 32 uniform cores and seven seeds approximately 8.17 hours with 40. These are balanced-work estimates excluding the Stage 1 prefix and verification. Actual completion also depends on job placement, storage, memory and solver time. The preflight prints the runnable workload. An explicit common `I05_END_SEEDS` shell value overrides the seed schedule.

After copying both Stage 1 outputs locally, regenerate the merged verdict:

```bash
python -B -m research.i05.merge_stage1 "$SHARD0/stage1" "$SHARD1/stage1" --output "$MERGED"
```

The bridge applies the same eligibility/replace/SSGS rules after installing its opt-in SSOT commit guard. The non-LP arms use 95% raw search and 5% isolated P1. The LP arms use 90% for raw search with charged early shadow pulses, 5% for isolated P1 and up to 5% for the eight terminal 1B slots. Shadow timing candidates are never exposed to the raw run. The budget equalizes total wall time including initialization, not stage durations. Tail completion can return unused reserved time if all slots finish. An in-flight kernel can return after its phase deadline; it cannot commit an out-of-budget candidate.

The smoke measures discovery, cap, and Python timing separately. Detailed CSV rows retain complementary equal-wall and common logical-evaluation measurements. Common work can be zero because a treatment could not generate a comparable construction; this is reported, and duplicates cannot fill a quota.
