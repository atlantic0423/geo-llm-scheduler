"""Tests for G1.5 additive candidate-pool, peak-shave, and block-steer diagnostics."""

from __future__ import annotations

import importlib
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import Frame
from geo_llm_scheduler.neural_timing.upper_v2_g1 import Limits, Source, _search, _snapshot
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import ARMS, FAMILIES, SIZES
from geo_llm_scheduler.neural_timing.upper_v2_g15_diag import (
    DIAG_ARMS,
    _BlockSteerUpperV2,
    _fork_diag_branch,
    analyze_diag_sources,
    prepare_arm_head,
    render_diag_report,
    run_diag_source,
    select_diag_18,
    snapshot_seen_key,
)
from geo_llm_scheduler.neural_timing.upper_v2_policy import PurePriorA, UpperV2
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT.parents[1] / "outputs/stress_bench_v2_dev_20261129/contract_28"
G1_MANIFEST = ROOT.parents[1] / "outputs/upper_rl_v2_g1_prep_20261203/g1_manifest.json"
SEED = 31002


def _problem_fixture() -> ProblemInstance:
    p = load_instance(CONTRACT / "K7_1.json")
    jobs = tuple(replace(p.jobs[j % 2], name=f"job-{j}", release=j * 30.0) for j in range(8))
    return replace(p, jobs=jobs)


def test_select_diag_18_balance_if_manifest_present() -> None:
    if G1_MANIFEST.is_file():
        manifest = json.loads(G1_MANIFEST.read_bytes())
    else:
        manifest = {
            "g1_60": [
                {
                    "opaque": f"s-{size}-{fam}-{copy}",
                    "jobs": size,
                    "family": fam,
                    "fold": (fam + copy) % 5,
                    "arm": ARMS[(size // 50 + fam + copy) % 3],
                }
                for size in SIZES
                for fam in FAMILIES
                for copy in range(2)
            ]
        }
    chosen = select_diag_18(manifest)
    assert len(chosen) == 18
    assert len({r["opaque"] for r in chosen}) == 18
    for size in SIZES:
        sub = [r for r in chosen if r["jobs"] == size]
        assert len(sub) == 6
        assert len({r["family"] for r in sub}) == 6
        assert {arm: sum(r["arm"] == arm for r in sub) for arm in ARMS} == {
            arm: 2 for arm in ARMS
        }
    assert {r["family"] for r in chosen} == set(FAMILIES)
    assert {r["fold"] for r in chosen} == set(range(5))


def test_seen_filter_peak_shave_no_hidden_exact_and_rng_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = _problem_fixture()
    norms = {"D": 64, "E": 64}
    snap: SearchSnapshot = _snapshot(
        _search(
            problem,
            arm="a",
            seed=SEED,
            budget=1.0,
            cap=32,
            control=UpperV2(PurePriorA(), draw_scale=norms["D"], exact_scale=norms["E"]),
            front=lambda _: None,
            proposal=lambda *_: None,
            replay=True,
            capture=True,
        ),
        32,
    )
    assert snap.archive.members
    # Pre-seed M0 children into seen (on a clone) to confirm M1 avoids them when unseen alternatives exist.
    _, head0, _, _ = prepare_arm_head("M0_baseline", problem, snap, norms)
    cloned = snap.clone()
    for opt in head0.menu:
        if opt.child is not None:
            cloned.seen.add(snapshot_seen_key(cloned, opt.child))

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Hidden exact or witness evaluation called during menu build")

    with monkeypatch.context() as m:
        for mod, name in (
            ("geo_llm_scheduler.evaluation.exact", "evaluate"),
            ("geo_llm_scheduler.scheduling.ssgs", "decode"),
            ("geo_llm_scheduler.neural_timing.pools", "evaluate"),
        ):
            m.setattr(importlib.import_module(mod), name, forbidden)
        m.setattr(BatchEngine, "build_witnesses", forbidden)

        py_rng = random.getstate()
        np_rng = np.random.get_state(legacy=True)
        th_rng = torch.get_rng_state()

        _, head1, _, _ = prepare_arm_head("M1_seen_filter_coloc", problem, cloned, norms)
        _, head2, _, _ = prepare_arm_head("M2_peak_shave_op", problem, cloned, norms)

        assert random.getstate() == py_rng
        assert torch.equal(torch.get_rng_state(), th_rng)
        after_np = np.random.get_state(legacy=True)
        assert isinstance(np_rng, tuple) and isinstance(after_np, tuple)
        assert np.array_equal(after_np[1], np_rng[1]) and after_np[2:] == np_rng[2:]

    assert all(opt.kind != 5 for opt in head1.menu)
    assert all(opt.kind != 5 for opt in head2.menu)
    # At least one option in M1/M2 should escape the pre-poisoned seen keys of M0.
    unseen1 = sum(
        opt.child is not None and snapshot_seen_key(cloned, opt.child) not in cloned.seen
        for opt in head1.menu
    )
    unseen2 = sum(
        opt.child is not None and snapshot_seen_key(cloned, opt.child) not in cloned.seen
        for opt in head2.menu
    )
    assert unseen1 >= 1 and unseen2 >= 1

    # Independently audit M1 and M2 child mutations with exact evaluator.
    engine = BatchEngine(problem)
    for opt in (*head1.menu, *head2.menu):
        if opt.child is None:
            continue
        w = engine.build_witnesses(opt.child)
        assert w.fastest is not None
        cand = engine.certify_row(
            w,
            {
                "starts": [w.fastest["starts"]],
                "commit_orders": [w.fastest["order"]],
                "feasible": [True],
                "fell_back": [False],
            },
            0,
            diagnostics=False,
        )
        ev = evaluate(problem, cand.genotype, cand.schedule)
        assert ev.feasible and ev == cand.evaluation


def test_block32_steer_reverts_cleanly_at_block1() -> None:
    problem = _problem_fixture()
    norms = {"D": 64, "E": 64}
    snap: SearchSnapshot = _snapshot(
        _search(
            problem,
            arm="a",
            seed=SEED,
            budget=1.0,
            cap=0,
            control=UpperV2(PurePriorA(), draw_scale=norms["D"], exact_scale=norms["E"]),
            front=lambda _: None,
            proposal=lambda *_: None,
            replay=True,
            capture=True,
        ),
        0,
    )
    _, head3, _, _ = prepare_arm_head("M3_block32_steer", problem, snap, norms)
    ctrl = _BlockSteerUpperV2(
        PurePriorA(),
        draw_scale=norms["D"],
        exact_scale=norms["E"],
        steer_start=0,
        seen_set=snap.seen,
        seen_format=snap.layout.seen_format,
    )
    assert snap.controller is not None
    ctrl.restore(problem, snap.controller, counterfactual=True)
    frame = Frame.fit([c.points[0] for c in snap.members])

    # Draw 0: forced head
    ctrl.propose(snap.members, snap.archive_front, frame, 0, snap.exact, forced=0, head=head3)
    assert ctrl.steer_parent_ms == head3.menu[0].proposal.parent.ms
    assert ctrl.steer_kind == head3.menu[0].kind

    # Draw 1..31: steered without consuming global RNG
    py_rng = random.getstate()
    for d in range(1, 32):
        prop = ctrl.propose(snap.members, snap.archive_front, frame, d, snap.exact)
        if prop.mutation is not None:
            assert ctrl.candidates.domain.valid(prop.mutation.ms)
    assert random.getstate() == py_rng

    # Draw 32: block 1 head cleanly delegates to standard UpperV2.propose
    p32 = ctrl.propose(snap.members, snap.archive_front, frame, 32, snap.exact)
    assert p32.mutation is None or ctrl.candidates.domain.valid(p32.mutation.ms)


def test_step0_telemetry_detects_forced_duplicate_vs_evaluated() -> None:
    problem = _problem_fixture()
    norms = {"D": 32, "E": 32}
    snap: SearchSnapshot = _snapshot(
        _search(
            problem,
            arm="a",
            seed=SEED,
            budget=1.0,
            cap=0,
            control=UpperV2(PurePriorA(), draw_scale=norms["D"], exact_scale=norms["E"]),
            front=lambda _: None,
            proposal=lambda *_: None,
            replay=True,
            capture=True,
        ),
        0,
    )
    control, head0, _, _ = prepare_arm_head("M0_baseline", problem, snap, norms)
    assert head0.menu[0].child is not None
    # Unseen branch: evaluated must be True and hit_seen must be False.
    fresh = _fork_diag_branch(
        "M0_baseline", problem, snap, head0, control.initial, SEED + 1, 0, norms
    )
    assert fresh["head"]["evaluated"] is True and fresh["head"]["hit_seen"] is False

    # Poisoned clone where child 0 is in seen: hit_seen must be True and evaluated False.
    dup_snap = snap.clone()
    dup_snap.seen.add(snapshot_seen_key(dup_snap, head0.menu[0].child))
    dup = _fork_diag_branch(
        "M0_baseline", problem, dup_snap, head0, control.initial, SEED + 1, 0, norms
    )
    assert dup["head"]["hit_seen"] is True
    assert dup["head"]["evaluated"] is False
    assert dup["head"]["head_exact_delta"] == 0


def test_diag_end_to_end_smoke_all_arms_and_telemetry() -> None:
    problem = _problem_fixture()
    norms = {"D": 32, "E": 32}
    src = Source("smoke-diag-0", len(problem.jobs), 1, 0, "v2fast")
    res = run_diag_source(problem, src, norms, limits=Limits(max_proposals=32))
    assert len(res["stages"]) == 5
    for st in res["stages"]:
        assert set(st["arms"]) == set(DIAG_ARMS)
        for arm in DIAG_ARMS:
            blob = st["arms"][arm]
            assert len(blob["replicas"]) == 2
            for rep in blob["replicas"]:
                for br in rep["branches"]:
                    hd = br["head"]
                    assert {"hit_seen", "evaluated", "retained_library", "archive_inserted"} <= set(
                        hd
                    )
                    assert hd["hit_seen"] != (hd["evaluated"] or hd["empty"] or hd["no_witness"])
    report = analyze_diag_sources([res])
    md = render_diag_report(report)
    assert "M3_block32_steer" in md and "M0_baseline" in md
