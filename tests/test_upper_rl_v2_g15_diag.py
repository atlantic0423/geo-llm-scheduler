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
    DIAG_HORIZONS,
    EVACUATE,
    NO_CERT,
    NO_MOVE,
    _absolute_contrast,
    _attach_common_exact,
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
        assert {arm: sum(r["arm"] == arm for r in sub) for arm in ARMS} == {arm: 2 for arm in ARMS}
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


def test_m2_replaces_only_slot_six(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _problem_fixture()
    norms = {"D": 64, "E": 64}
    snap = _snapshot(
        _search(
            problem,
            arm="a",
            seed=SEED,
            budget=1.0,
            cap=0,
            control=UpperV2(PurePriorA(), draw_scale=64, exact_scale=64),
            front=lambda _: None,
            proposal=lambda *_: None,
            replay=True,
            capture=True,
        ),
        0,
    )
    module = importlib.import_module(prepare_arm_head.__module__)
    layout1: dict[str, Any] = {}
    _, m1, _, _ = prepare_arm_head(DIAG_ARMS[1], problem, snap, norms, layout1)
    m1_slots = dict(zip(layout1["slots"], m1.menu, strict=True))
    assert m1_slots[6].proposal.mutation.operator == EVACUATE
    archived = snap.archive.members[0]
    unrelated = replace(archived, genotype=replace(archived.genotype, ms=()))
    snap.archive.members[:] = [unrelated]

    def forbidden(*_: Any) -> Any:
        raise AssertionError("Peak construction used an unrelated certified schedule")

    monkeypatch.setattr(module, "_peak_shave_move", forbidden)
    layout2: dict[str, Any] = {}
    _, m2, _, _ = prepare_arm_head(DIAG_ARMS[2], problem, snap, norms, layout2)
    m2_slots = dict(zip(layout2["slots"], m2.menu, strict=True))
    assert layout1["slots"] == layout2["slots"]
    assert all(m1_slots[s] == m2_slots[s] for s in m1_slots if s != 6)
    baseline = m1_slots[6].proposal.mutation
    fallback = m2_slots[6].proposal.mutation
    assert baseline is not None and fallback == replace(baseline, operator=NO_CERT)
    snap.archive.members[:] = [
        replace(archived, genotype=replace(archived.genotype, ms=m1_slots[6].proposal.parent.ms))
    ]
    monkeypatch.setattr(module, "_peak_shave_move", lambda *_: ({}, None))
    _, no_move, _, _ = prepare_arm_head(DIAG_ARMS[2], problem, snap, norms)
    assert any(
        o.proposal.mutation and o.proposal.mutation.operator == NO_MOVE for o in no_move.menu
    )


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
    assert snap.controller is not None
    frame = Frame.fit([c.points[0] for c in snap.members])
    standard = UpperV2(PurePriorA(), draw_scale=64, exact_scale=64)
    standard.restore(problem, snap.controller, counterfactual=True)
    standard.rekey(SEED)
    unconsumed = standard.continuation_rng.getstate()
    for d in range(1, 32):
        standard.propose(snap.members, snap.archive_front, frame, d, snap.exact)
    matched = standard.continuation_rng.getstate()
    assert matched != unconsumed
    ctrl = _BlockSteerUpperV2(
        PurePriorA(),
        draw_scale=norms["D"],
        exact_scale=norms["E"],
        steer_start=0,
        seen_set=snap.seen,
        seen_format=snap.layout.seen_format,
        matched_continuation=matched,
    )
    ctrl.restore(problem, snap.controller, counterfactual=True)

    # Draw 0: forced head
    ctrl.propose(snap.members, snap.archive_front, frame, 0, snap.exact, forced=0, head=head3)
    assert ctrl.steer_parent_ms == head3.menu[0].proposal.parent.ms
    assert ctrl.steer_kind == head3.menu[0].kind
    child = head3.menu[0].child
    assert child is not None and snapshot_seen_key(snap, child) in ctrl._local_seen
    ctrl.rekey(SEED)

    # Draw 1..31: steered without consuming global RNG
    py_rng = random.getstate()
    for d in range(1, 32):
        prop = ctrl.propose(snap.members, snap.archive_front, frame, d, snap.exact)
        if prop.mutation is not None:
            assert ctrl.candidates.domain.valid(prop.mutation.ms)
            assert snapshot_seen_key(snap, prop.mutation.ms) in ctrl._local_seen
    assert random.getstate() == py_rng
    assert ctrl.steering["continuation_steps"] > 0
    assert ctrl.continuation_rng.getstate() == unconsumed

    # Draw 32: block 1 head cleanly delegates to standard UpperV2.propose
    p32 = ctrl.propose(snap.members, snap.archive_front, frame, 32, snap.exact)
    assert p32 == standard.propose(snap.members, snap.archive_front, frame, 32, snap.exact)
    assert ctrl.continuation_rng.getstate() == standard.continuation_rng.getstate()
    assert not ctrl._local_seen
    assert ctrl.propose(
        snap.members, snap.archive_front, frame, 33, snap.exact
    ) == standard.propose(snap.members, snap.archive_front, frame, 33, snap.exact)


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
                    assert tuple(map(int, br["horizons"])) == DIAG_HORIZONS
                    assert br["events"][0][0] == 0
                    hd = br["head"]
                    assert {"hit_seen", "evaluated", "retained_library", "archive_inserted"} <= set(
                        hd
                    )
                    assert hd["hit_seen"] != (hd["evaluated"] or hd["empty"] or hd["no_witness"])
    report = analyze_diag_sources([res])
    md = render_diag_report(report)
    assert "M3_block32_steer" in md and "M0_baseline" in md


def test_cross_arm_exact_decomposition_preserves_events() -> None:
    def branch(u: float, n: int, events: list[tuple[int, float]]) -> dict[str, Any]:
        return {"horizons": {"32": {"U": u, "exact_delta": n}}, "events": events}

    base = branch(8, 2, [(0, 0), (2, 4), (2, 8)])
    ref = branch(10, 3, [(0, 0), (2, 9), (3, 10)])
    winner = branch(16, 4, [(0, 0), (2, 12), (4, 16)])
    _attach_common_exact([ref, winner], 0)
    assert winner["events"][-1] == (4, 16)
    zero = branch(0, 0, [(0, 0)])
    _attach_common_exact([zero, winner], 0)
    assert winner["horizons"]["32"]["U_common_exact"] == 0
    arm = dict(reference=0, replicas=[{"branches": [ref, winner]}] * 2)
    baseline = dict(reference=0, replicas=[{"branches": [base]}] * 2)
    assert _absolute_contrast(arm, baseline, 32) == dict(
        B_M=2.0,
        G_M=6.0,
        T_M=8.0,
        B_M_eq=1.0,
        G_M_eq=3.0,
        T_M_eq=4.0,
    )


def test_diag_identity_rejects_stale_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = importlib.import_module("scripts.run_upper_rl_v2_g15_diag")
    diag = tmp_path / "diag.py"
    entry = tmp_path / "runner.py"
    diag.write_bytes(b"diag")
    entry.write_bytes(b"runner")
    monkeypatch.setattr(runner, "DIAG_CODE", diag)
    monkeypatch.setattr(runner, "__file__", str(entry))
    row = {"opaque": "src", "sha256": "input"}

    def identity(source_sha: str = "source") -> dict[str, Any]:
        return dict(runner._diag_identity("m", "c", row, False, None, source_sha))

    original = identity()
    assert original["schema"] == 2 and original["protocol_version"] == "g15_v2"
    artifact = tmp_path / "source.json.gz"
    runner._save_artifact(artifact, original, {"test": 1})
    assert runner._load_artifact(artifact, original) == {"test": 1}
    revised = [identity("other-source")]
    diag.write_bytes(b"diag changed")
    revised.append(identity())
    diag.write_bytes(b"diag")
    entry.write_bytes(b"runner changed")
    revised.append(identity())
    entry.write_bytes(b"runner")
    monkeypatch.setattr(runner, "PROTOCOL_VERSION", "g15_next")
    revised.append(identity())
    assert len({runner.encoded(x) for x in revised + [original]}) == 5
    for expected in revised:
        with pytest.raises(ValueError, match="provenance mismatch"):
            runner._load_artifact(artifact, expected)
