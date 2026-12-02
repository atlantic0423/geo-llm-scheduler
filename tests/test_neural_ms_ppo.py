"""Mathematical and streamed-search contracts for the opt-in MS learner."""

import math
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch
from test_neural_spatial import make_problem

from geo_llm_scheduler.neural_timing.ms_policy import (
    EPSILON,
    FEATURES,
    WORK_NAMES,
    MSProposer,
    mix_logp,
)
from geo_llm_scheduler.neural_timing.ms_ppo import Batch, WorkScale, ppo_update, rollout
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial


def test_true_mixture_and_masks() -> None:
    """A whole-action mixture must preserve all conditional factors."""
    assert math.exp(mix_logp(math.log(0.20), math.log(0.60))) == pytest.approx(
        (1 - EPSILON) * 0.20 + EPSILON * 0.60
    )


def _model():
    from geo_llm_scheduler.neural_timing.ms_policy import MSPolicy

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        return MSPolicy().double()


def test_masked_update_and_exact_match() -> None:
    """Replayed legal draws have unit identity ratios and nonzero updates."""
    pytest.importorskip("_neural_timing")
    torch.set_num_threads(1)
    policy = _model()
    scale = WorkScale((1.0,) * len(WORK_NAMES), 100.0)
    one = rollout(make_problem(), 4090, policy.scorer(), "actor", 96, scale)
    two = rollout(make_problem(), 4090, policy.scorer(), "actor", 96, scale)
    assert one.audited == two.audited > 0
    assert one.rewards == two.rewards and one.work == two.work
    assert one.actions == two.actions and one.outcomes == two.outcomes
    assert one.features[0].shape == (FEATURES,)
    assert sum(x[0] for x in one.work) == 96
    assert sum(v for k, v in one.outcomes.items() if k != "guard") == 96
    assert any(a.macro for a in one.actions)
    for i, action in enumerate(one.actions, 1):
        assert len(action.heads) == (5 if action.macro else 2)
        assert all(c.value in c.legal and abs(sum(c.exploration) - 1) < 1e-12 for c in action.heads)
        assert sum(a.macro for a in one.actions[:i]) <= i // 5
    batch = Batch([one], torch.device("cpu"), labels=False)
    old = batch.distribution(policy(batch.features)[0])[1]
    assert np.max(np.abs(old.detach().numpy() - batch.old.numpy())) <= 1e-10
    metrics = ppo_update(policy, torch.optim.AdamW(policy.parameters(), lr=0.0003), batch, 2)
    assert metrics["initial_ratio_min"] == metrics["initial_ratio_max"] == 1.0
    for tag in ("micro", "macro"):
        assert metrics[f"{tag}_shared_grad"] > 0.0
        assert 0.0 < metrics[f"{tag}_entropy"] <= 1.0 + 1e-9
        assert metrics[f"{tag}_kl"] < 0.02


def test_deferred_diagnostics_preserve_search_transactions() -> None:
    """The work-path optimization keeps archive points and the full decision trace."""
    pytest.importorskip("_neural_timing")
    scorer = _model().scorer()
    initial = make_problem()

    def run(defer: bool):
        policy = MSProposer(scorer, "actor", horizon=100, collect=False)
        return search_spatial(
            initial,
            47,
            180.0,
            max_proposals=100,
            est_only=True,
            optimize_est=True,
            spatial_proposer=policy,
            protect_macro_parent_slots=True,
            on_proposal=policy.observe,
            defer_archive_diagnostics=defer,
        )

    normal, deferred = run(False), run(True)
    for key in (
        "archive",
        "library",
        "initialization",
        "initial_frame",
        "search_frame",
        "action_families",
    ):
        assert normal[key] == deferred[key]
    assert normal["exact_scoring_count"] == deferred["exact_scoring_count"]
    keys = ("child", "outcome", "exact", "parent_guard_rejected", "search_reference")
    assert [[row.get(k) for k in keys] for row in normal["proposal_trace"]] == [
        [row.get(k) for k in keys] for row in deferred["proposal_trace"]
    ]
    assert normal["counts"]["archive_diagnostics_checks"] > 0
    assert deferred["counts"].get("archive_diagnostics_checks", 0) == 0


def test_lane_placement_has_no_smt_aliases() -> None:
    """Use 40 distinct physical cores, retain four on each NUMA node."""
    repo = Path(__file__).resolve().parents[1]
    launch = runpy.run_path(str(repo / "scripts/launch_neural_8gpu.py"))
    config = launch["read_settings"](repo / "configs/neural_timing_gpu_8x3090.json")
    topology = "\n".join(
        f"{cpu},{cpu % 48},{(cpu % 48) // 24},{(cpu % 48) // 24}" for cpu in range(96)
    )
    plan = launch["placement"](topology, set(range(96)), config["lanes"])
    physical = [cpu % 48 for cpus in plan.values() for cpu in cpus]
    assert len(set(physical)) == len(physical) == 40
    for lane in config["lanes"]:
        assert all((cpu % 48) // 24 == lane["node"] for cpu in plan[lane["gpu"]])
    with pytest.raises(ValueError, match="24 allowed"):
        launch["placement"](topology, set(range(23)), config["lanes"])
