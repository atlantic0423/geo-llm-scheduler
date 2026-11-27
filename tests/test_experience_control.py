"""Unit, determinism, exactness and campaign tests for experience-driven GS4/N7 control."""

from __future__ import annotations

import hashlib
import importlib
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_guided_cost import _run
from test_guided_variation import _population
from test_lsv2_fast_rightshift import CAL
from test_s4_load_shift import _panel

from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import s4_moead
from geo_llm_scheduler.experiments.trans_runner import digest
from geo_llm_scheduler.lsv2.experience_control import (
    GUIDED,
    LOCAL_SEARCH,
    ORDINARY,
    Case,
    ContextualTSCore,
    EpisodicKNNCore,
    ExperienceConfig,
    N7WindowLedger,
    OnlineExperiencePolicy,
)
from geo_llm_scheduler.lsv2.frontier import FrozenFrame
from geo_llm_scheduler.lsv2.guided_variation import (
    REINSERTION_FAILURE,
    GuidedOptions,
    IntervalGuidedVariation,
    TargetedDestroyRepair,
)
from geo_llm_scheduler.lsv2.moead_search import MoeadOptions
from geo_llm_scheduler.moead.core import weights
from geo_llm_scheduler.utils.rng import RNGManager


def test_experience_config_validation() -> None:
    for bad in (
        dict(mode="invalid"),
        dict(lo=0.5, hi=0.2),
        dict(lo=0.02, hi=0.2, warmup_value=0.5),
        dict(warmup_seconds=-1.0),
        dict(k_neighbors=0),
        dict(k_neighbors=10, max_cases_per_arm=5),
        dict(sigma=0.0),
        dict(tau_seconds=0.0),
        dict(refresh_seconds=-0.1),
        dict(window_slots=0),
        dict(ts_samples=0),
        dict(prior_lambda=0.0),
    ):
        with pytest.raises(ValueError):
            ExperienceConfig(**bad)
    with pytest.raises(ValueError):
        GuidedOptions(controller="switch", condition_on_share=True)
    with pytest.raises(ValueError):
        MoeadOptions(share_refresh_seconds=0.0)


def test_knn_distinguishes_state_regimes_while_shuffled_collapses() -> None:
    cfg_knn = ExperienceConfig(
        mode="mem_knn", lo=0.02, hi=0.20, k_neighbors=8, sigma=0.20, tau_seconds=1000.0
    )
    cfg_shuf = ExperienceConfig(
        mode="mem_shuffled", lo=0.02, hi=0.20, k_neighbors=8, sigma=0.20, tau_seconds=1000.0
    )
    knn = EpisodicKNNCore(cfg_knn)
    shuf = EpisodicKNNCore(cfg_shuf)
    regime_a = (0.2, 0.9, 0.1, 0.7, 0.8)  # arm 1 strongly beats arm 0
    regime_b = (0.8, 0.1, 0.7, 0.7, 0.2)  # arm 0 strongly beats arm 1
    for i in range(16):
        t = float(i + 1)
        for core in (knn, shuf):
            core.add(0, Case(regime_a, seconds=1.0, gain=0.0001, timestamp=t))
            core.add(1, Case(regime_a, seconds=1.0, gain=0.0050, timestamp=t))
            core.add(0, Case(regime_b, seconds=1.0, gain=0.0050, timestamp=t))
            core.add(1, Case(regime_b, seconds=1.0, gain=0.0001, timestamp=t))
    val_a, _, _ = knn.predict(regime_a, 20.0, random.Random(1), scale=0.002)
    val_b, _, _ = knn.predict(regime_b, 20.0, random.Random(1), scale=0.002)
    assert val_a > 0.17 and val_b < 0.05 and val_a - val_b > 0.12

    # Shuffled control averages over mixed regimes irrespective of state query.
    shuf_a = [shuf.predict(regime_a, 20.0, random.Random(s), scale=0.002)[0] for s in range(40)]
    shuf_b = [shuf.predict(regime_b, 20.0, random.Random(s), scale=0.002)[0] for s in range(40)]
    assert abs(sum(shuf_a) / len(shuf_a) - sum(shuf_b) / len(shuf_b)) < 0.02


def test_contextual_ts_adapts_to_context_and_respects_bounds() -> None:
    cfg = ExperienceConfig(
        mode="ctx_ts", lo=0.05, hi=0.50, warmup_value=0.20, ts_samples=32, tau_seconds=500.0
    )
    core = ContextualTSCore(cfg, dim=5)
    regime_a = (0.2, 0.9, 0.1, 0.6, 0.8)
    regime_b = (0.8, 0.1, 0.8, 0.6, 0.2)
    for i in range(25):
        t = float(i + 1)
        core.update(0, regime_a, 1.0, 0.1, t)
        core.update(1, regime_a, 1.0, 2.0, t)
        core.update(0, regime_b, 1.0, 2.0, t)
        core.update(1, regime_b, 1.0, 0.1, t)
    va, _, _ = core.predict(regime_a, 30.0, random.Random(7), scale=1e-3)
    vb, _, _ = core.predict(regime_b, 30.0, random.Random(7), scale=1e-3)
    assert 0.05 <= vb < 0.15 and 0.40 < va <= 0.50


def test_online_policy_warmup_throttle_and_zero_global_rng_touch() -> None:
    cfg = ExperienceConfig(
        mode="mem_knn",
        lo=0.02,
        hi=0.20,
        warmup_value=0.02,
        warmup_seconds=5.0,
        refresh_seconds=2.0,
        window_seconds=0.5,
        window_slots=5,
    )
    pol = OnlineExperiencePolicy(cfg, budget_seconds=100.0)
    state_before = random.getstate()
    rng = random.Random(42)
    assert pol.value(1.0, rng)[0] == 0.02  # warm-up
    for i in range(10):
        pol.observe(0, 1.0, 0.001, 1, float(i + 1))
        pol.observe(1, 1.0, 0.005, 1, float(i + 1))
    v1, _, _ = pol.value(12.0, rng)
    assert 0.02 <= v1 <= 0.20 and pol.queries == 1
    # Within refresh_seconds=2.0, returns cached value without re-querying.
    v2, _, _ = pol.value(13.0, rng)
    assert v2 == v1 and pol.queries == 1
    assert random.getstate() == state_before


def test_all_experience_arms_registered_and_existing_records_unchanged() -> None:
    assert set(s4_moead.EXPERIENCE_ARMS) <= set(s4_moead.EXTRA_ARMS)
    assert len(s4_moead.EXPERIENCE_ARMS) == 12
    # Existing GS4 record remains unchanged (no unexpected keys).
    cfg = s4_moead.arm_config("GS4_GUIDED_RAND_SWITCH_D4", 7, 1200)
    rec = s4_moead.configuration_record("GS4_GUIDED_RAND_SWITCH_D4", cfg, CAL)
    assert "decouple_guided" not in rec["moead"]
    assert "share_refresh_seconds" not in rec["moead"]
    assert "condition_on_share" not in rec["guided"]

    # New arms carry their explicit configuration keys.
    j_rec = s4_moead.configuration_record("E3_JOINT_MEM", cfg, CAL)
    assert j_rec["guided"]["controller"] == "mem_knn"
    assert j_rec["guided"]["condition_on_share"] is True
    assert j_rec["moead"]["share_mode"] == "mem_knn"
    assert j_rec["moead"]["decouple_guided"] is True
    assert j_rec["moead"]["share_refresh_seconds"] == 5.0


@pytest.mark.parametrize("arm", (*s4_moead.EXPERIENCE_ARMS, *s4_moead.N7V2_ARMS))
def test_experience_arms_repeat_deterministically_and_pass_exact_audit(
    monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    kw = dict(guided_timer=True, probe=dict(probability=0.5, p_probe=0.05, warmup_seconds=0.0))
    global_rng = random.getstate()
    first, search_a = _run(monkeypatch, arm, **kw)
    second, search_b = _run(monkeypatch, arm, **kw)
    sig = lambda r, s: (  # noqa: E731
        [(c.genotype, c.schedule, c.evaluation) for c in r.gateway.archive.members],
        dict(r.gateway.counts),
        s.steps,
        s.moead_counts,
    )
    assert sig(first, search_a) == sig(second, search_b)
    assert random.getstate() == global_rng
    if arm in s4_moead.N7V2_ARMS:
        assert (
            search_a.interval_ledger.summary()["windows"]
            == search_b.interval_ledger.summary()["windows"]
        )
        assert search_a.interval_ledger.action == search_b.interval_ledger.action
    problem = first.gateway.problem
    for member in (*first.population, *first.gateway.archive.members):
        assert evaluate(problem, member.genotype, member.schedule) == member.evaluation
    summary = search_a.moead_summary()
    assert "f3" in summary
    if arm.startswith("E1_") or arm.startswith("E3_"):
        exp = summary["f3"]["controller"]["experience"]
        assert exp["controller_seconds"] >= 0.0
    if arm.startswith("E2_") or arm.startswith("E3_"):
        assert "three_way" in summary["share"]
        tw = summary["share"]["three_way"]
        assert set(tw["seconds"]) == {"ordinary", "guided", "ls"}
        assert all(v >= 0.0 for v in tw["seconds"].values())
    if arm in (
        "E2_MEM_N7",
        "E2_SHUF_N7",
        "E2_TS_N7",
        "E3_JOINT_MEM",
        "E3_JOINT_SHUF",
        "E3_JOINT_TS",
    ):
        assert "experience" in summary["share"]


@pytest.fixture
def exp_batch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("run_experience_control")


@pytest.mark.parametrize(
    ("group", "expected_arms"),
    [
        ("stage1", 5),
        ("stage2", 6),
        ("stage3", 5),
        ("all", 14),
    ],
)
def test_experience_batch_seals_20_instances_per_100_and_200_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exp_batch, group: str, expected_arms: int
) -> None:
    b = exp_batch
    panel, cal, _ = _panel(tmp_path, dict(beta=0.4, kappa_prefill=1.0, kappa_decode=0.25))
    monkeypatch.setattr(b.base, "PANEL", digest(panel / "manifest.json"))
    monkeypatch.setattr(b.base, "CAL", digest(cal))
    seen: list[str] = []
    runs = 0
    for k in range(2):
        root = tmp_path / f"{group}_shard{k}"
        b.prepare(root, panel, cal, "local", shard=f"{k}/2", group=group, seeds=(24,))
        m = b.validate_inputs(root)
        assert m["window_seconds"] == 20 * 3600
        assert len(m["arms"]) == expected_arms
        runs += m["runs"]
        seen += m["blocks"]
        spec = json.loads((root / "specs" / (m["blocks"][0] + ".json")).read_text())
        assert "run_experience_control.py" in spec["entry"]
        assert spec["seconds"] == {100: 1200, 200: 2400}[spec["n"]]
    assert len(seen) == len(set(seen)) == 40
    assert Counter(int(x.split("_")[1][1:]) for x in seen) == {100: 20, 200: 20}
    assert runs == 40 * expected_arms


def test_live_trajectory_callback_accounts_ls_before_completion(monkeypatch):
    _, gateway, members = _population()
    arm = "N7V2_LEDGER_FORMULA"
    search = s4_moead.make_search(arm, s4_moead.arm_config(arm, 24, 1200), CAL)
    clock = [0.0]
    search.timer = lambda: clock[0]
    streams = RNGManager(24)
    search(members, gateway, streams, lambda: clock[0])
    # Leave 0.02 s LS credit, permitting exactly one trajectory.
    clock[0] = 0.1

    def trajectory(population, gateway, streams, elapsed):
        start = clock[0]
        clock[0] = start + 0.8
        search.frame = FrozenFrame.of([(0.0, 1.0), (1.0, 0.0)])
        gateway.archive.insertions += 1
        search._on_candidate(replace(members[0], origin="LSV2:test"), gateway)
        search._share_accrue(clock[0])
        assert search.active_ls_seconds(clock[0]) == pytest.approx(0.8)
        assert search.interval_ledger._exposure(clock[0]) == pytest.approx((0, 0, 0.8))
        assert search._mtime["evo"] == 0
        assert search.interval_ledger.entries == [0, 0, 1]
        clock[0] = start + 0.9

    monkeypatch.setattr(search, "_trajectory", trajectory)
    search(members, gateway, streams, lambda: clock[0])
    assert search.active_ls_seconds(20) == pytest.approx(0.9)
    assert search.interval_ledger.seconds == pytest.approx([0, 0, 0.9])
    assert search._ls_active_start is None


def test_forced_guided_failure_then_ordinary_is_two_disjoint_intervals(monkeypatch):
    _, gateway, members = _population()
    clock = [0.0]
    ledger = N7WindowLedger("equimarginal", random.Random(1), 40, 0, 0)
    opts = GuidedOptions(probability=1.0, controller="switch", p_probe=1.0)
    guided = IntervalGuidedVariation(
        s4_moead.arm_config("N7V2_MEM", 24, 40), opts, timer=lambda: clock[0]
    )
    guided.ledger = ledger

    def fail(*args, **kwargs):
        clock[0] += 0.25
        raise ValueError(REINSERTION_FAILURE)

    monkeypatch.setattr(TargetedDestroyRepair, "propose", fail)
    assert guided(members, 0, (0, 1), weights(len(members)), gateway, RNGManager(24)) is None

    def build():
        clock[0] += 0.75
        ledger.insertion(clock[0], 2, False, False)
        return members[0]

    guided.ordinary(build)
    ledger.stop(3)
    window = ledger.windows[0]
    assert window.seconds == (0.75, 0.25, 0) and window.gains == (2, 0, 0)
    assert window.calls == (1, 1, 0) and window.guided_failures == 1
    assert window.guided_fraction() == 0.25
    assert ledger.summary()["common_seconds"] == 2
    ledger.begin(LOCAL_SEARCH, 4)
    ledger.end(6)
    assert ledger.summary()["seconds"] == [0.75, 0.25, 0]


def test_calendar_boundaries_fragmentation_and_pre_action_state():
    def replay(count, gain):
        ledger = N7WindowLedger("n7v2_mem", random.Random(3), 100, 0, 10)
        original = ledger.action
        ledger.begin(ORDINARY, 0)
        ledger.end(0.5)
        ledger.begin(LOCAL_SEARCH, 0.5)
        for i in range(1, count + 1):
            ledger.settle(0.5 + 2 * i / count)
        ledger.insertion(2.5, gain, True, True)
        ledger.settle(3)
        ledger.insertion(3.5, 1, False, False)
        ledger.end(6.5)
        ledger.stop(7)
        return ledger, original

    first, action = replay(1, 1)
    many, _ = replay(100, 1)
    other, other_action = replay(1, 0)
    assert action == other_action == 0.20
    assert first.windows == many.windows and first.action == many.action
    assert first.windows[0].state_start == other.windows[0].state_start
    assert first.windows[0].state_start[0] == 0.10
    assert first.windows[1].state_start != other.windows[1].state_start
    assert first.windows[0].seconds == (0.5, 0, 2.5) and first.windows[1].seconds == (0, 0, 3)
    assert first.windows[0].frame_reset and first.windows[0].degenerate
    assert first.summary()["partial"]["seconds"] == (0, 0, 0.5)


def test_joint_zero_exposure_zero_gain_tiny_exposure_and_shuffled_matching():
    global_rng = random.getstate()
    for mode in ("n7v2_mem", "n7v2_shuf"):
        ledger = N7WindowLedger(mode, random.Random(7), 100, 0, 0)
        ledger.begin(LOCAL_SEARCH, 0)
        ledger.insertion(1, 0, False, False)
        ledger.end(3)
        assert ledger.action == 0.20 and ledger.effective == 0
        ledger.begin(LOCAL_SEARCH, 3)
        ledger.insertion(4, 1, False, False)
        ledger.end(6)
        assert ledger.action == 0.20 and ledger.effective == 0
        ledger.begin(ORDINARY, 6)
        ledger.end(6.000001)
        ledger.settle(9)
        assert 0.20 < ledger.action < 0.200001
        summary = ledger.summary()
        assert (summary["shuf_changed_neighbors_frac"] > 0) == (mode == "n7v2_shuf")
        assert summary["mean_time_lag"] > 0
        zeros = N7WindowLedger(mode, random.Random(9), 100, 0, 0)
        zeros.begin(GUIDED, 0)
        zeros.end(1)
        zeros.begin(LOCAL_SEARCH, 1)
        zeros.end(3)
        assert zeros.action == 0.20 and zeros.summary()["zero_rate_frac"] == 1
    assert random.getstate() == global_rng


def _digest_record(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_all_legacy_records_match_frozen_parent():
    old = {
        a: s4_moead.configuration_record(a, s4_moead.arm_config(a, 24, 1200), CAL)
        for a in s4_moead.EXTRA_ARMS
        if a not in s4_moead.N7V2_ARMS
    }
    assert _digest_record(old) == "fc7cce80a5c70f6decf839582a87f30d5054f2272e12a716f3df0ecff6b6e12d"


@pytest.mark.parametrize(
    ("arm", "digest"),
    [
        ("E0_GS4_FIXED_LS", "b9ae0506c1b2d6c88144ac7077e0a4775b83308f586c044519d1b4fba1a26553"),
        (
            "GS4_GUIDED_RAND_SWITCH_D4",
            "022951b18f89d71e32f746225ba861768c0cecf5f702d6f712cad2e4c757a3c7",
        ),
        ("N7_P1_SHARE", "2d1900131f601b95c5a066d41ada28be25724ab89289b3718e79101e21419d63"),
    ],
)
def test_legacy_search_matches_frozen_parent(monkeypatch, arm, digest):
    before = random.getstate()
    result, search = _run(monkeypatch, arm, guided_timer=True)
    assert (
        _digest_record(
            [
                [asdict(c) for c in result.gateway.archive.members],
                [asdict(c) for c in result.population],
                result.gateway.counts,
                search.steps,
                search.moead_counts,
            ]
        )
        == digest
    )
    assert random.getstate() == before


@pytest.mark.parametrize(
    ("group", "runs", "hours"), [("n7_v2_pilot", 40, 20), ("n7_v2_full", 200, 100)]
)
def test_v2_shards_cover_exact_preselected_blocks(
    tmp_path, monkeypatch, exp_batch, group, runs, hours
):
    b = exp_batch
    panel, cal, _ = _panel(tmp_path, dict(beta=0.4, kappa_prefill=1.0, kappa_decode=0.25))
    monkeypatch.setattr(b.base, "PANEL", digest(panel / "manifest.json"))
    monkeypatch.setattr(b.base, "CAL", digest(cal))
    blocks = []
    for k in range(2):
        root = tmp_path / f"{group}_{k}"
        b.prepare(root, panel, cal, "local", shard=f"{k}/2", group=group)
        m = b.validate_inputs(root)
        assert m["runs"] == runs // 2 and m["solver_seconds"] == hours * 1800
        assert m["arms"] == ["E0_GS4_FIXED_LS", b.FORMULA_REF, *s4_moead.N7V2_ARMS]
        blocks.extend(m["blocks"])
    assert len(set(blocks)) == len(blocks) == runs // 5
    if group == "n7_v2_pilot":
        assert set(blocks) == {
            f"mx_n{n}_f{f:02}_r01_s24" for n in [100, 200] for f in [1, 4, 7, 10]
        }


def test_confirmation_matrix_balances_seeds_within_family_and_size(
    tmp_path, monkeypatch, exp_batch
):
    batch = exp_batch
    panel, cal, _ = _panel(tmp_path, dict(beta=0.4, kappa_prefill=1.0, kappa_decode=0.25))
    monkeypatch.setattr(batch.base, "PANEL", digest(panel / "manifest.json"))
    monkeypatch.setattr(batch.base, "CAL", digest(cal))
    combined = []
    for k in range(2):
        root = tmp_path / f"confirm{k}"
        batch.prepare(root, panel, cal, "local", f"{k}/2", "n7_v2_confirm", (31, 32))
        manifest = batch.validate_inputs(root)
        assert manifest["runs"] == 120 and manifest["solver_seconds"] == 216000
        assert manifest["arms"] == ["E0_GS4_FIXED_LS", batch.FORMULA_REF, "N7V2_LEDGER_FORMULA"]
        for n in (100, 200):
            for family in range(1, 11):
                keys = [
                    key for key in manifest["blocks"] if key.startswith(f"mx_n{n}_f{family:02}_")
                ]
                assert {key[-3:] for key in keys} == {"s31", "s32"}
                assert {key[-7:-4] for key in keys} == {"r03", "r04"}
        combined.extend(manifest["blocks"])
    assert len(combined) == len(set(combined)) == 80
