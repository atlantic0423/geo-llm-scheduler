"""Deletion goldens, legal moves, archive isolation and budget transaction tests."""

from __future__ import annotations

import importlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from geo_llm_scheduler.domain.models import (
    Job,
    ProblemInstance,
    Profile,
    Region,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.neural_timing.curve_union import (
    Frame,
    SkeletonCurve,
    local_front,
    union_contributions,
    update_library,
)
from geo_llm_scheduler.neural_timing.rule_curve import rule_curve
from geo_llm_scheduler.neural_timing.spatial_moves import OPERATORS, SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial


def test_sweep_matches_deletion_with_hidden_and_shared_points() -> None:
    reference = (11.0, 10.0)
    fixtures = [
        [[(1.0, 4.0), (8.0, 1.0)], [(5.0, 5.0), (7.0, 2.0)], [(4.0, 4.0), (10.0, 1.0)]],
        [[(1.0, 5.0), (3.0, 1.0)], [(1.0, 5.0), (3.0, 1.0)]],
        [[(0.0, 10.0), (11.0, 0.0)]],
        [[(0.0, 0.0)]],
        [[], [(2.0, 2.0)], []],
        [],
    ]
    rng = random.Random(429)
    fixtures.extend(
        [
            [
                (float(rng.randrange(-2, 12)), float(rng.randrange(-2, 11)))
                for _ in range(rng.randrange(12))
            ]
            for _ in range(rng.randrange(1, 18))
        ]
        for _ in range(320)
    )
    for curves in fixtures:
        ref = hypervolume([p for c in curves for p in c], reference)
        hv, losses = union_contributions(curves, reference)
        deleted = [
            ref - hypervolume([p for j, c in enumerate(curves) if j != i for p in c], reference)
            for i in range(len(curves))
        ]
        assert hv == pytest.approx(ref, abs=1e-12)
        assert losses == pytest.approx(deleted, abs=1e-12)
    with pytest.raises(ValueError, match="reference"):
        union_contributions([[(12.0, 2.0)]], reference)


def test_library_keeps_endpoint_owners_and_expands_one_shared_frame() -> None:
    # The same fastest Flow is present twice. Only one owner is protected.
    points = [(1.0, 4.0), (4.0, 1.0), (2.0, 2.0)]
    current = [
        SkeletonCurve((0, 0, 0, 0), local_front(points)),
        SkeletonCurve((1, 1, 1, 1), ((1.0, 5.0),)),
    ]
    frame = Frame.fit(points + [(1.0, 5.0)])
    child = SkeletonCurve((0, 1, 1, 1), ((12.0, 1.5),))
    result = update_library(current, child, frame, 2)
    assert result.frame.reference[0] > frame.reference[0]
    assert result.frame.reference[1] == frame.reference[1]
    assert result.frame.project((2.0, 2.0)) == frame.project((2.0, 2.0))
    assert result.protected == (0,)
    assert current[0] in result.members
    assert result.removed is not None
    with pytest.raises(ValueError, match="distinct"):
        update_library(current, current[0], frame, 2)


def make_problem() -> ProblemInstance:
    return ProblemInstance(
        tuple(
            Job(
                str(j), 40 + j * 10, Profile(54 + j, 0.5, 3), Profile(33 + j, 0.45, 4), float(j + 1)
            )
            for j in range(12)
        ),
        (
            Region("east", (Tariff(0.0, 900.0, 0.9), Tariff(900.0, 3600.0, 0.3)), 0.7),
            Region("west", (Tariff(0.0, 900.0, 0.4), Tariff(900.0, 3600.0, 0.7)), 0.2),
        ),
        tuple(ServingInstance(f"gpu_{i}", i // 2, 12, 0.1, 0.8) for i in range(4)),
    )


def test_all_moves_emit_valid_structures_without_touching_other_jobs() -> None:
    p = make_problem()
    d = SpatialDomain(p)
    parent = tuple(m for j in range(12) for m in ((0, 0) if j < 6 else (2, 3)))
    rng = random.Random(12)
    observed = set()
    for _ in range(160):
        m, _ = d.propose(parent, rng)
        assert m is not None and d.valid(m.ms)
        observed.add(m.operator)
        changed = tuple(
            j for j in range(12) if parent[2 * j : 2 * j + 2] != m.ms[2 * j : 2 * j + 2]
        )
        assert changed == m.touched and m.ms != parent
        assert m.kv_delta_seconds == sum(
            ((m.ms[2 * j] != m.ms[2 * j + 1]) - (parent[2 * j] != parent[2 * j + 1]))
            * p.jobs[j].kv_delay
            for j in changed
        )
        old = {d.regions[parent[2 * j]] for j in changed}
        new = {d.regions[m.ms[2 * j]] for j in changed}
        if m.operator == "block_swap":
            assert len(old) == 2 and old == new and len(changed) >= 4
        elif m.operator == "group_move":
            assert len(new) == 1 and len(changed) >= 2 and next(iter(new)) not in old
        elif m.operator == "cross_region":
            assert len(changed) == 1 and old != new
        else:
            assert len(changed) == 1 and old == new
            if m.operator == "toggle_colocation":
                j = changed[0]
                assert (parent[2 * j] == parent[2 * j + 1]) != (m.ms[2 * j] == m.ms[2 * j + 1])
    assert observed == {n for n, _ in OPERATORS}


def seven_duplicates(engine, group):
    r = rule_curve(engine, group)
    return {
        k: v[:7]
        for k, v in r.items()
        if k in ("starts", "flows", "bills", "fell_back", "feasible", "commit_orders")
    }


def test_search_exact_learned_archive_cannot_change_the_rule_library_prefix() -> None:
    pytest.importorskip("_neural_timing")
    p = make_problem()
    plain = search_spatial(p, 99, 30.0, max_proposals=30)
    hybrid = search_spatial(p, 99, 30.0, max_proposals=30, supplement=seven_duplicates)
    assert plain["state"] == hybrid["state"] == "complete"
    assert plain["stop"] == hybrid["stop"] == "proposal_limit"
    assert len(plain["initialization"]) == len(plain["library"]) == 16
    for k in ("initialization", "proposal_trace", "library"):
        assert plain[k] == hybrid[k]
    evals = hybrid["counts"]["evaluated_skeletons"]
    assert hybrid["counts"]["archive_attempts_learned"] == 7 * evals
    assert hybrid["archive_totals"]["attempts"] == 27 * evals
    assert plain["archive_totals"]["attempts"] == 20 * evals
    assert sorted((c["flow"], c["bill"]) for c in plain["archive"]) == sorted(
        (c["flow"], c["bill"]) for c in hybrid["archive"]
    )


def test_deadline_discards_the_whole_unfinished_transaction() -> None:
    pytest.importorskip("_neural_timing")
    now = 0.0
    attempts = 0

    def extra(engine, group):
        nonlocal attempts, now
        attempts += 1
        extra = seven_duplicates(engine, group)
        if attempts == 2:
            now = 1.0
        return extra

    r = search_spatial(make_problem(), 99, 1.0, started_at=0.0, clock=lambda: now, supplement=extra)
    assert r["stop"] == "budget" and len(r["initialization"]) == 1
    assert r["counts"]["rule_expanded_slots"] == 40
    assert r["counts"]["learned_expanded_slots"] == 14
    assert r["archive_totals"]["attempts"] == r["counts"]["committed_slots"] == 27
    assert max(h["elapsed_s"] for h in r["history"]) < r["budget_s"]


def test_pair_audit_recomputes_serialized_regional_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("_neural_timing")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    verifier = importlib.import_module("verify_neural_spatial_pair")
    problem = make_problem()
    result = json.loads(json.dumps(search_spatial(problem, 99, 30.0, max_proposals=1)))
    result["manifest"] = {"jobs": 12, "case_index": 0, "index_sha256": "", "input_sha256": ""}
    monkeypatch.setattr(verifier, "instance_spec", lambda *_: (Path(), {"sha256": ""}))
    monkeypatch.setattr(verifier, "load_instance", lambda _: problem)
    frame = Frame.fit([(p["flow"], p["bill"]) for p in result["archive"]])
    score = verifier._score(Path(), result, frame, float("inf"))
    assert score["archive_exact_max_abs_error"] == {"flow": 0, "bill": 0, "tou": 0, "demand": 0}
    result["archive"][0]["demand"][0] += 1
    with pytest.raises(AssertionError, match="demand"):
        verifier._score(Path(), result, frame, float("inf"))


def test_frozen_policy_seven_slots_keep_their_original_exact_points() -> None:
    pytest.importorskip("_neural_timing")
    torch = pytest.importorskip("torch")
    from geo_llm_scheduler.neural_timing.batch import BatchEngine
    from geo_llm_scheduler.neural_timing.model import TimingPolicy
    from geo_llm_scheduler.neural_timing.run2 import WEIGHTS, infer

    p = make_problem()
    engine = BatchEngine(p)
    group = engine.extract_est_features(tuple(0 for _ in range(p.operation_count)))
    choices = np.arange(0, 19, 3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model = TimingPolicy().eval()
    full = infer(model, engine, group, torch.device("cpu"), 8)
    partial = infer(
        model, engine, group, torch.device("cpu"), 8, weights=WEIGHTS[choices], include_est=False
    )
    assert len(partial["flows"]) == 7
    for k in ("flows", "bills", "starts"):
        assert np.allclose(partial[k], full[k][choices + 1], atol=1e-5)
