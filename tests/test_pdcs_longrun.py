"""Contracts for deterministic PDCS opportunities, causal ledger and sealed shards."""

from copy import deepcopy
from random import Random

import pytest

from research.pdcs.protocol import ARMS, checked_plan, digest, physical_id, run_key, shard_plan
from research.pdcs.v2py.pulse import DualPulse
from scripts.aggregate_pdcs_campaign import checked_runs, pulse_attribution


@pytest.mark.parametrize(("budget", "expected"), [(600, 8), (1200, 12), (2400, 16)])
def test_fixed_times_shared_across_competing_arms(budget, expected):
    cutoff = 0.94 * budget
    reasons = []
    for j, arm in enumerate(ARMS):
        pulse = DualPulse(arm, budget, Random(1))
        events = []
        for t in range(1, int(cutoff), 1):
            label = pulse.due(t, cutoff, t * 20, t if j % 2 else 0)
            if label:
                events.append((t, label))
        reasons.append(events)
    assert reasons[0] == []
    assert reasons[1] == reasons[2] == reasons[3]
    assert len(reasons[1]) == expected


def test_short_stagnation_can_fire_only_once():
    pulse = DualPulse("pdcs_full", 18, Random(1))
    labels = [pulse.due(i / 10, 16.0, i * 200, 0) for i in range(160)]
    assert labels.count("stagnation") == 1
    assert len([x for x in labels if x and x.startswith("milestone")]) == 4


def matrix():
    return [
        dict(
            case=f"F01_{n}",
            regime="varfreq",
            seed=seed,
            arm=arm,
            budget_s=n * 12,
            source_sha256="source",
            power=[0.35, 1.0, 0.35],
        )
        for n in (50, 100, 200)
        for seed in (52001, 52002)
        for arm in ARMS
    ]


def test_sharding_covers_every_group_and_checks_digest_and_lanes(tmp_path):
    cfg = matrix()
    doc = shard_plan(cfg, [3, 1])
    assert doc == shard_plan(list(reversed([*cfg[:0], *cfg]))[::-1], [3, 1])
    plan = checked_plan(doc)
    assert [len(s) for s in plan["shards"]] == [16, 8]
    assert all(len({run_key(c)[:3] for c in shard}) * 4 == len(shard) for shard in plan["shards"])
    assert not (
        {run_key(c)[:3] for c in plan["shards"][0]} & {run_key(c)[:3] for c in plan["shards"][1]}
    )
    broken = deepcopy(doc)
    broken["plan"]["shards"][0].append(broken["plan"]["shards"][1][0])
    broken["sha256"] = digest(broken["plan"])
    with pytest.raises(ValueError, match="Invalid global"):
        checked_plan(broken)
    with pytest.raises(ValueError, match="four arms"):
        shard_plan(cfg[:-1], [3, 1])

    from research.pdcs.protocol import canonical

    roots = [tmp_path / "0", tmp_path / "1"]
    for i, (path, shard) in enumerate(zip(roots, plan["shards"], strict=True)):
        (path / "runs").mkdir(parents=True)
        (path / "SHARD_PLAN.json").write_bytes(canonical(doc))
        (path / "CAMPAIGN.json").write_bytes(
            canonical(
                dict(
                    matrix=shard,
                    shard_index=i,
                    shards_total=2,
                    shard_plan_sha256=doc["sha256"],
                    source_sha256="source",
                    workers=[3, 1][i],
                )
            )
        )
        for c in shard:
            run = dict(config=c, verification=dict(errors=0, late=0))
            (path / "runs" / ("__".join(map(str, run_key(c))) + ".json")).write_bytes(
                canonical(dict(result=run, sha256=digest(run)))
            )
    assert len(checked_runs(roots)) == len(cfg)
    with pytest.raises(ValueError, match="full set"):
        checked_runs(roots[:1])
    with pytest.raises(ValueError, match="duplicated"):
        checked_runs([roots[0], roots[0]])
    next((roots[0] / "runs").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="missing"):
        checked_runs(roots)


def test_attribution_counts_physical_witness_retention_and_split_metrics():
    a = dict(ms=[1, 1], starts=[0.0, 2.0])
    b = dict(ms=[1, 1], starts=[1.0, 3.0])
    caps = dict.fromkeys(("105", "110", "125", "150", "200"), True)
    pulse = dict(
        pulse_index=1,
        hv_physical_before=0.3,
        hv_physical_after=0.6,
        hv_initial_before=0.1,
        hv_initial_after=0.4,
        min_bill_before=80.0,
        min_bill_after=75.0,
        front_size_before=2,
        front_size_after=3,
        delta_hv_from_pulse_lp=0.1,
        delta_hv_from_blocks=0.2,
        inter_pulse_delta_hv=None,
        pulse_total_s=0.4,
        delta_hv_from_pulse_lp_initial=0.15,
        delta_hv_from_blocks_initial=0.15,
        inter_pulse_delta_hv_initial=None,
        proposal_truncated=False,
        proxy_k_star=5,
        roots=[dict(admitted=True, primal=a, outcome="certified")],
        blocks=[
            dict(
                outcome="exact",
                objectives=[8.0, 76.0],
                parent_objectives=[7.0, 80.0],
                physical_ids=[physical_id(b["ms"], b["starts"])],
                common_cap_bill_hits=caps,
            )
        ],
    )
    run = dict(
        config=dict(case="F07_200", regime="varfreq", arm="pdcs_full"),
        pre_lp=[a, b],
        archive=[b],
        pulses=[pulse],
    )
    [row] = pulse_attribution([run])
    assert row["candidate_count"] == 2 and row["candidate_survival_pre_lp"] == 1
    assert row["candidate_survival_final"] == 0.5
    assert row["blind_hit_rate"] == 1 and row["blind_hits_cap_125"] == 1
    assert row["delta_hv_from_blocks_mean"] == 0.2


def synthetic_front():
    """Three regions of a raw front, with physically distinguishable witnesses."""
    from geo_llm_scheduler.domain.models import Candidate, EvaluationResult, Genotype, Schedule

    members = []
    for i, (flow, bill) in enumerate(
        ((100.0, 30.0), (105.0, 27.0), (124.0, 23.0), (149.0, 20.0), (170.0, 17.0))
    ):
        members.append(
            Candidate(
                Genotype((i, i), (0, 0)),
                Schedule((0.0, 1.0)),
                EvaluationResult(True, flow, bill, (), ()),
                "fixture",
            )
        )
    return members


def test_shadow_matched_prices_and_empty_parent_fallback(monkeypatch):
    from types import SimpleNamespace

    from research.pdcs.v2py import shadow_pulse as sp

    raw = synthetic_front()

    def seen(ms):
        return ms == raw[1].genotype.ms

    price = SimpleNamespace(is_timing_saturated=False, as_dict=lambda: {"pricing": 1})
    probes = []
    blocks = []

    def oneb(problem, parent, cap, *, deadline, clock, diagnostics, dual_out, corner):
        probes.append((sp.witness_id(parent), cap, corner))
        assert deadline - clock() <= 0.15 + 1e-9
        dual_out.append(price)
        return parent, {"outcome": "certified", "solves": 1}

    class Constructor:
        def __init__(self, domain, rng):
            pass

        def propose(self, parent, mode, signal, allowed, *, seen, route_log):
            assert allowed() and mode == "pdcs_full"
            blocks.append((parent, signal))
            route_log.append({"seen": int(seen(parent.genotype.ms)), "ended": "completed"})
            return () if seen(parent.genotype.ms) else ("block",)

    monkeypatch.setattr(sp, "oneb", oneb)
    monkeypatch.setattr(sp, "CoalitionSearch", Constructor)
    outcomes = {}
    for arm in ("early_lp_only", "early_lp_coalition_nodual", "pdcs_full"):
        probes.clear()
        blocks.clear()
        pulse = sp.ShadowPulse(
            arm, 600.0, Random(52001), clock=lambda: 70.0, initial_min_flow=100.0
        )
        result = pulse.run(
            "unit",
            SimpleNamespace(problem=None),
            raw,
            0.0,
            564.0,
            lambda _: pytest.fail("raw admission"),
            seen,
        )
        ledger = pulse.ledger[-1]
        outcomes[arm] = list(probes)
        if arm == "early_lp_only":
            assert not result and not blocks and pulse._search is None
        else:
            assert result == ((raw[2], "block"),)
            assert ledger["parent_corner"] == "cap_125" and ledger["fallback_count"] == 1
            assert [r["outcome"] for r in ledger["parent_attempts"]] == ["empty", "proposed"]
            assert [r["price_available"] for r in ledger["parent_attempts"]] == [True, False]
            assert [r["dual_source"] for r in ledger["parent_attempts"]] == ["current", "none"]
            assert blocks == [(raw[1], price if arm == "pdcs_full" else None), (raw[2], None)]
    assert list(outcomes.values())[0] == list(outcomes.values())[1] == list(outcomes.values())[2]


def test_shadow_reuses_saturated_and_fallback_prices_without_extra_solves(monkeypatch):
    from types import SimpleNamespace

    from research.pdcs.v2py import shadow_pulse as sp

    raw = synthetic_front()
    tight = ("cap_105", raw[1], 105.0)
    fallback = ("cap_125", raw[2], 125.0)
    different_cap = ("cap_125", raw[2], 125.5)
    queues = [[fallback], [tight], [tight], [tight, fallback], [different_cap]]
    price = SimpleNamespace(is_timing_saturated=True, as_dict=lambda: {"pricing": 1})

    def queue(_members, _initial_flow, index):
        return queues[index - 1]

    probes = []
    proposals = []

    def oneb(_problem, parent, cap, **kwargs):
        probes.append((sp.witness_id(parent), cap))
        if cap == different_cap[2]:
            return None, {"outcome": "solver_timeout", "solves": 1}
        kwargs["dual_out"].append(price)
        return parent, {"outcome": "certified", "solves": 1}

    class Constructor:
        def __init__(self, _domain, _rng):
            pass

        def propose(self, parent, _mode, signal, _allowed, *, seen, route_log):
            rejected = seen(parent.genotype.ms)
            proposals.append((parent, signal))
            route_log.append({"seen": int(rejected), "ended": "completed"})
            return () if rejected else ("block",)

    monkeypatch.setattr(sp, "block_queue", queue)
    monkeypatch.setattr(sp, "oneb", oneb)
    monkeypatch.setattr(sp, "CoalitionSearch", Constructor)
    outcomes = {}
    for arm in ("early_lp_only", "early_lp_coalition_nodual", "pdcs_full"):
        pulse = sp.ShadowPulse(
            arm, 600.0, Random(52001), clock=lambda: 70.0, initial_min_flow=100.0
        )
        per_pulse_calls = []
        for i in range(len(queues)):
            probes.clear()
            proposals.clear()

            def seen(ms):
                return i == 3 and ms == raw[1].genotype.ms

            result = pulse.run(
                "unit",
                SimpleNamespace(problem=None),
                raw,
                0.0,
                564.0,
                lambda _: pytest.fail("raw admission"),
                seen,
            )
            per_pulse_calls.append(tuple(probes))
            ledger = pulse.ledger[-1]
            if i == 3:
                assert not probes
                assert any(
                    r["corner"] == "cap_105" and r["outcome"] == "repeated_local_saturation"
                    for r in ledger["roots"]
                )
                assert all(r["corner"] != "cap_125" for r in ledger["roots"])
                if arm != "early_lp_only":
                    assert result == ((raw[2], "block"),)
                    assert ledger["fallback_count"] == 1
                    assert [a["dual_source"] for a in ledger["parent_attempts"]] == [
                        "cached",
                        "cached",
                    ]
                    used = price if arm == "pdcs_full" else None
                    assert proposals == [(raw[1], used), (raw[2], used)]
            if i == 4 and arm != "early_lp_only":
                [attempt] = ledger["parent_attempts"]
                assert attempt["dual_source"] == "none" and not attempt["price_available"]
                assert proposals == [(raw[2], None)]
            if arm == "early_lp_only":
                assert not proposals

        outcomes[arm] = per_pulse_calls
    assert (
        outcomes["early_lp_only"] == outcomes["early_lp_coalition_nodual"] == outcomes["pdcs_full"]
    )


def test_shadow_reuses_later_physical_bill_root_without_raw_admission(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from geo_llm_scheduler.domain.models import Schedule
    from research.pdcs.v2py import shadow_pulse as sp

    raw = synthetic_front()
    price = SimpleNamespace(is_timing_saturated=False, as_dict=lambda: {"pricing": 1})

    def improve(problem, parent, cap, **kwargs):
        kwargs["dual_out"].append(price)
        if kwargs["corner"] == "bill_min":
            t = parent.schedule.starts[0] + 1
            score = replace(parent.evaluation, tou=parent.evaluation.bill - 1.0)
            return replace(parent, schedule=Schedule((t, t + 1)), evaluation=score), {
                "outcome": "certified",
                "solves": 1,
            }
        return parent, {"outcome": "certified", "solves": 1}

    monkeypatch.setattr(sp, "oneb", improve)
    pulse = sp.ShadowPulse(
        "early_lp_only", 600.0, Random(52001), clock=lambda: 70.0, initial_min_flow=100.0
    )

    def reject_raw(_):
        pytest.fail("LP tried to enter the raw archive")

    for _ in range(2):
        pulse.run(
            "unit", SimpleNamespace(problem=None), raw, 0.0, 564.0, reject_raw, lambda _: False
        )
    old, new = (next(e for e in p["roots"] if e["admitted"]) for p in pulse.ledger)
    assert new["anchor_archive"] == "lp"
    assert new["root_id"] == physical_id(old["primal"]["ms"], old["primal"]["starts"])
    assert len(pulse.lp_archive.members) == 1
    assert raw[-1].evaluation.bill == 17.0
    aligned = replace(raw[-1], evaluation=replace(raw[-1].evaluation, tou=13.0))
    assert pulse.admit_timing(aligned, aligned=True) == 70.0
    assert pulse.front([(v.evaluation.flow, v.evaluation.bill) for v in raw])[-1] == (170.0, 13.0)
    assert len(pulse.lp_archive.members) == len(pulse.aligned_archive.members) == 1
    pulse.clock = lambda: 564.0
    rejected = replace(aligned, evaluation=replace(aligned.evaluation, tou=12.0))
    assert pulse.admit_timing(rejected, aligned=True) is None
    assert pulse.aligned_archive.members == [aligned]


def test_original_four_arm_plan_remains_replayable():
    from research.pdcs.protocol import LEGACY_ARMS

    assert (
        checked_plan(
            shard_plan(
                [
                    dict(
                        case="F07_50",
                        regime="varfreq",
                        seed=52001,
                        arm=arm,
                        budget_s=600.0,
                        source_sha256="original",
                        version=3,
                    )
                    for arm in LEGACY_ARMS
                ],
                [1, 1],
            )
        )["eta_s"]
        == 2400.0
    )
