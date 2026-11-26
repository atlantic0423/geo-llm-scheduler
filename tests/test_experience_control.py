"""Unit, determinism, exactness and campaign tests for experience-driven GS4/N7 control."""

from __future__ import annotations

import importlib
import json
import random
from collections import Counter
from pathlib import Path

import pytest
from test_guided_cost import _run
from test_lsv2_fast_rightshift import CAL
from test_s4_load_shift import _panel

from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import s4_moead
from geo_llm_scheduler.experiments.trans_runner import digest
from geo_llm_scheduler.lsv2.experience_control import (
    Case,
    ContextualTSCore,
    EpisodicKNNCore,
    ExperienceConfig,
    OnlineExperiencePolicy,
)
from geo_llm_scheduler.lsv2.guided_variation import GuidedOptions
from geo_llm_scheduler.lsv2.moead_search import MoeadOptions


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


@pytest.mark.parametrize("arm", s4_moead.EXPERIENCE_ARMS)
def test_experience_arms_repeat_deterministically_and_pass_exact_audit(
    monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    kw = dict(guided_timer=True, probe=dict(probability=0.5, p_probe=0.05, warmup_seconds=0.0))
    first, search_a = _run(monkeypatch, arm, **kw)
    second, search_b = _run(monkeypatch, arm, **kw)
    sig = lambda r, s: (  # noqa: E731
        [(c.genotype, c.schedule, c.evaluation) for c in r.gateway.archive.members],
        dict(r.gateway.counts),
        s.steps,
        s.moead_counts,
    )
    assert sig(first, search_a) == sig(second, search_b)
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
