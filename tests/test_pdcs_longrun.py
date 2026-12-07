"""Contracts for deterministic PDCS opportunities, causal ledger and sealed shards."""
from copy import deepcopy
from random import Random

import pytest

from research.pdcs.protocol import ARMS, checked_plan, digest, physical_id, run_key, shard_plan
from research.pdcs.v2py.pulse import DualPulse
from scripts.aggregate_pdcs_campaign import checked_runs, pulse_attribution, table


@pytest.mark.parametrize(("budget", "expected"), [(600,8),(1200,12),(2400,16)])
def test_fixed_times_shared_across_competing_arms(budget, expected):
    cutoff = .94*budget
    reasons = []
    for j,arm in enumerate(ARMS):
        pulse = DualPulse(arm,budget,Random(1))
        events = []
        for t in range(1,int(cutoff),1):
            label = pulse.due(t,cutoff,t*20,t if j%2 else 0)
            if label:
                events.append((t,label))
        reasons.append(events)
    assert reasons[0] == []
    assert reasons[1] == reasons[2] == reasons[3]
    assert len(reasons[1]) == expected


def test_short_stagnation_can_fire_only_once():
    pulse = DualPulse("pdcs_full",18,Random(1))
    labels = [pulse.due(i/10,16.,i*200,0) for i in range(160)]
    assert labels.count("stagnation") == 1
    assert len([x for x in labels if x and x.startswith("milestone")]) == 4


def matrix():
    return [dict(case=f"F01_{n}",regime="varfreq",seed=seed,arm=arm,
                 budget_s=n*12,source_sha256="source",power=[.35,1.,.35])
            for n in (50,100,200) for seed in (52001,52002) for arm in ARMS]


def test_sharding_covers_every_group_and_checks_digest_and_lanes(tmp_path):
    cfg = matrix()
    doc = shard_plan(cfg,[3,1])
    assert doc == shard_plan(list(reversed([*cfg[:0],*cfg]))[::-1],[3,1])
    plan = checked_plan(doc)
    assert [len(s) for s in plan["shards"]] == [16,8]
    assert all(len({run_key(c)[:3] for c in shard}) * 4 == len(shard) for shard in plan["shards"])
    assert not ({run_key(c)[:3] for c in plan["shards"][0]} & {run_key(c)[:3] for c in plan["shards"][1]})
    broken = deepcopy(doc)
    broken["plan"]["shards"][0].append(broken["plan"]["shards"][1][0])
    broken["sha256"] = digest(broken["plan"])
    with pytest.raises(ValueError,match="Invalid global"):
        checked_plan(broken)
    with pytest.raises(ValueError,match="four arms"):
        shard_plan(cfg[:-1],[3,1])

    from research.pdcs.protocol import canonical

    roots = [tmp_path/"0",tmp_path/"1"]
    for i,(path,shard) in enumerate(zip(roots,plan["shards"],strict=True)):
        (path/"runs").mkdir(parents=True)
        (path/"SHARD_PLAN.json").write_bytes(canonical(doc))
        (path/"CAMPAIGN.json").write_bytes(canonical(dict(matrix=shard,shard_index=i,
            shards_total=2,shard_plan_sha256=doc["sha256"],source_sha256="source",workers=[3,1][i])))
        for c in shard:
            run = dict(config=c, verification=dict(errors=0,late=0))
            (path/"runs"/("__".join(map(str,run_key(c)))+".json")).write_bytes(
                canonical(dict(result=run,sha256=digest(run))))
    assert len(checked_runs(roots)) == len(cfg)
    with pytest.raises(ValueError,match="full set"):
        checked_runs(roots[:1])
    with pytest.raises(ValueError,match="duplicated"):
        checked_runs([roots[0],roots[0]])
    next((roots[0]/"runs").glob("*.json")).unlink()
    with pytest.raises(ValueError,match="missing"):
        checked_runs(roots)


def test_attribution_counts_physical_witness_retention_and_split_metrics():
    a = dict(ms=[1,1],starts=[0.,2.])
    b = dict(ms=[1,1],starts=[1.,3.])
    caps = dict.fromkeys(("105","110","125","150","200"),True)
    pulse = dict(pulse_index=1,hv_physical_before=.3,hv_physical_after=.6,
                 hv_initial_before=.1,hv_initial_after=.4,min_bill_before=80.,min_bill_after=75.,
                 front_size_before=2,front_size_after=3,delta_hv_from_pulse_lp=.1,
                 delta_hv_from_blocks=.2,inter_pulse_delta_hv=None,pulse_total_s=.4,
                 delta_hv_from_pulse_lp_initial=.15,delta_hv_from_blocks_initial=.15,
                 inter_pulse_delta_hv_initial=None,proposal_truncated=False,proxy_k_star=5,
                 roots=[dict(admitted=True,primal=a,outcome="certified")],
                 blocks=[dict(outcome="exact",objectives=[8.,76.],parent_objectives=[7.,80.],
                     physical_ids=[physical_id(b["ms"],b["starts"])],common_cap_bill_hits=caps)])
    run = dict(config=dict(case="F07_200",regime="varfreq",arm="pdcs_full"),
               pre_lp=[a,b],archive=[b],pulses=[pulse])
    [row] = pulse_attribution([run])
    assert row["candidate_count"] == 2 and row["candidate_survival_pre_lp"] == 1
    assert row["candidate_survival_final"] == .5
    assert row["blind_hit_rate"] == 1 and row["blind_hits_cap_125"] == 1
    assert row["delta_hv_from_blocks_mean"] == .2

