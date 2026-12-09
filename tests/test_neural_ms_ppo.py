"""Mathematical and streamed-search contracts for the opt-in MS learner."""

import errno
import json
import math
import runpy
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_neural_spatial import make_problem

from geo_llm_scheduler.neural_timing.curve_union import Frame, SkeletonCurve
from geo_llm_scheduler.neural_timing.ms_policy import (
    EPSILON,
    FEATURES,
    GLOBAL_FEATURES,
    REGION_FEATURES,
    WORK_NAMES,
    MSProposer,
    mix_logp,
)
from geo_llm_scheduler.neural_timing.ms_ppo import (
    Batch,
    WorkScale,
    block_reward,
    front_scores,
    ppo_update,
    rollout,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial


def test_true_mixture_and_masks() -> None:
    """A whole-action mixture must preserve all conditional factors."""
    assert math.exp(mix_logp(math.log(0.20), math.log(0.60))) == pytest.approx(
        (1 - EPSILON) * 0.20 + EPSILON * 0.60
    )


@pytest.mark.parametrize("span", [(20.0, 20.0), (1e-12, 1e-12)])
def test_initial_ideal_breakthroughs_keep_positive_reward(span: tuple[float, float]) -> None:
    """Both consecutive extreme improvements remain measurable below the initial ideal."""
    frame = Frame((100.0, 10.0), span)
    scale = WorkScale((1.0,) * len(WORK_NAMES), 100.0)
    work = (32, *(0 for _ in WORK_NAMES[1:]))
    for fronts in (
        [[(100.0, 10.0)], [(100.0, 9.9)], [(100.0, 9.8)]],
        [[(100.0, 10.0)], [(99.9, 10.0)], [(99.8, 10.0)]],
        [[(100.0, 10.0)], [(99.9, 9.9)], [(99.8, 9.8)]],
    ):
        scores = [front_scores(frame, front, 100.0) for front in fronts]
        for before, after in zip(scores, scores[1:]):
            assert 0.0 <= before[0] < after[0] < 10.0
            assert before[1] <= after[1]
            if fronts[0][0][1] != fronts[-1][0][1]:
                assert before[1] < after[1]
            assert 0.0 < block_reward(before, after, work, 0, scale) <= 1.0


def test_region_load_keeps_minimum_tariff_independent() -> None:
    """Changing the same jobs' region moves only the dynamic slot of each region."""
    domain = SpatialDomain(make_problem())
    policy = MSProposer(_model().scorer(), "actor", horizon=64, collect=True)
    for draw, machine in ((0, 0), (32, 2)):
        member = SkeletonCurve((machine,) * (2 * len(domain.routes)), ((100.0, 10.0),))
        policy(domain, (member,), draw, Random(3), Random(4))
    first, second = [f[GLOBAL_FEATURES:].reshape(-1, REGION_FEATURES) for f in policy.features]
    np.testing.assert_array_equal(first[:, :-1], second[:, :-1])
    for i, region in enumerate(policy.regions):
        assert first[i, 0] == min(t.price for t in domain.problem.regions[region].tariffs)
        assert first[i, -1] == float(region == 0)
        assert second[i, -1] == float(region == 1)
    assert not first[len(policy.regions) :].any()
    assert not second[len(policy.regions) :].any()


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


def _launcher_globals():
    repo = Path(__file__).resolve().parents[1]
    return runpy.run_path(str(repo / "scripts/launch_neural_8gpu.py"))["main"].__globals__


def test_readonly_memory_mount_uses_rss_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = _launcher_globals()
    closed = []

    def cgroup(name, size):
        if name.endswith("gpu1"):
            raise OSError(errno.EROFS, "read-only")
        return SimpleNamespace(close=lambda: closed.append(name))

    monkeypatch.setitem(launch, "MemoryGroup", cgroup)
    groups, guard = launch["memory_guard"](
        [{"gpu": 0, "memory_gib": 18}, {"gpu": 1, "memory_gib": 18}]
    )
    assert not groups and guard["type"] == "process_group_rss"
    assert guard["hard_lane_limit"] is False
    assert len(closed) == 1 and closed[0].endswith("gpu0")


def test_group_rss_includes_workers_but_not_other_sessions(tmp_path: Path) -> None:
    launch = _launcher_globals()
    for pid, group, session, kb in ((10, 10, 10, 20), (11, 10, 10, 30), (13, 13, 13, 40)):
        process = tmp_path / str(pid)
        process.mkdir()
        (process / "stat").write_text(f"{pid} (python ) worker) S 1 {group} {session}\n")
        (process / "status").write_text(f"VmRSS:\t{kb} kB\n")
    assert launch["group_rss"]({10, 99}, tmp_path) == {10: 50 * 1024, 99: 0}


@pytest.mark.parametrize("reason", ["worker_exit", "lane_rss_limit", "system_memory_emergency"])
def test_supervisor_isolates_a_lane_unless_memory_emergency(reason, monkeypatch):
    launch = _launcher_globals()
    codes = {10: 4 if reason == "worker_exit" else None, 11: None}
    children = {
        gpu: SimpleNamespace(pid=pid, poll=lambda pid=pid: codes[pid])
        for gpu, pid in enumerate(codes)
    }
    states = {gpu: {"state": "running"} for gpu in children}
    signals = []

    def kill(pid, sig):
        signals.append(pid)
        codes[pid] = -int(sig)

    def tick(interval):
        if codes[11] is None:
            codes[11] = 0

    monkeypatch.setitem(launch, "stop_group", kill)
    monkeypatch.setitem(launch, "signal", SimpleNamespace(SIGTERM=15, SIGKILL=9))
    monkeypatch.setitem(
        launch,
        "memory_available",
        lambda: {"MemAvailable": 1 if reason == "system_memory_emergency" else 999},
    )
    monkeypatch.setitem(
        launch, "group_rss", lambda pids: {10: 200 if reason == "lane_rss_limit" else 1}
    )
    monkeypatch.setattr(launch["time"], "sleep", tick)
    result = launch["supervise"](
        children, states, {0: 100, 1: 100}, 24, True, lambda row: None, 1.0
    )
    assert states[0]["state"] == "failed"
    assert states[0]["reason"] == reason
    if reason == "system_memory_emergency":
        assert result == "memory_emergency"
        assert set(signals) == {10, 11}
    else:
        assert result == "completed_with_lane_failures"
        assert states[1]["state"] == "completed"
        assert set(signals) == {10}


def test_calibration_uses_steady_update_and_full_epoch(tmp_path: Path) -> None:
    launch = _launcher_globals()
    (tmp_path / "PAYLOAD_MANIFEST.json").write_text('{"source_commit":"frozen"}')
    lanes = {gpu: {"name": f"gpu{gpu}", "family": "ms" if gpu < 4 else "t1"} for gpu in range(2, 8)}
    for gpu, lane in lanes.items():
        folder = tmp_path / "calibration" / lane["name"]
        folder.mkdir(parents=True)
        if gpu < 4:
            rows = [
                {"phase": "ppo", "iteration_seconds": 999.0},
                {"phase": "ppo", "iteration_seconds": 24.0 + gpu, "validation_seconds": 10.0},
            ]
            (folder / "train_progress.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
        else:
            (folder / "validation_1.json").write_text(
                '{"epoch_seconds":110,"validation_seconds":14,"steps":96}'
            )
    plan = launch["training_plan"](tmp_path, lanes)
    assert plan["source_commit"] == "frozen"
    assert plan["estimate"]["old_ms_seconds"] == 120 * 18.0
    assert plan["ms"]["pvol"] == 768
    assert 2 * 3600 < plan["estimate"]["ms_bc_seconds"] < 4 * 3600
    assert plan["t1"] == {"epochs": 12, "steps": 256, "warmup_epochs": 2}
    assert plan["estimate"]["t1_seconds_at_epoch_cap"] == [12 * (256 + 14)] * 4
