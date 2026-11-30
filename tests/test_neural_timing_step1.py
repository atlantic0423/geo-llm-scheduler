"""Continuous reference, fallback, physical contract and native regression cases."""

from __future__ import annotations

import importlib.util
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from geo_llm_scheduler.domain.models import (
    Job,
    ProblemInstance,
    Profile,
    Region,
    Schedule,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.decoder import offsets_for, reserve, space_genotype
from geo_llm_scheduler.neural_timing.witness import build_witnesses, decode

MS = (0, 1, 0, 2)


def _example(horizon: float = 100.0, *, compatible: bool = False) -> ProblemInstance:
    demand = 0.5 if compatible else 1.0
    return ProblemInstance(
        (
            Job("long", 0.0, Profile(10, demand, 5), Profile(1, 1, 3)),
            Job("short", 0.0, Profile(1, demand, 5), Profile(1, 1, 3)),
        ),
        (Region("zone", (Tariff(0.0, horizon, 1.0),), 0.1),),
        (
            ServingInstance("shared", 0, 10, 0.1, 1),
            ServingInstance("decode1", 0, 10, 0.1, 1),
            ServingInstance("decode2", 0, 10, 0.1, 1),
        ),
    )


def test_short_tie_and_discontinuous_order() -> None:
    p = _example()
    short_first = decode(p, MS, [0] * 4)
    assert short_first.witness is not None
    assert short_first.witness.commit_order[0] == 2
    assert short_first.witness.candidate.evaluation.flow == 14.0
    long_first = decode(p, MS, [0, 0, 1e-7, 0])
    assert long_first.witness is not None
    assert long_first.witness.commit_order[0] == 0
    assert long_first.witness.candidate.evaluation.flow == 23.0


def test_reserve_insertion_and_concurrency() -> None:
    p = _example(compatible=True)
    g = space_genotype(p, MS)
    result = reserve(p, MS, (0, 0, 3, 0))
    assert result.starts == (0, 10, 3, 4)
    assert evaluate(p, g, Schedule(result.starts)).feasible
    # A reserved, much later appointment must not fill the gap before it.
    # Op 0 blocks a subsequent long op on its machine; the short op holding
    # the same resource on that machine can still fit before the appointment.
    jobs = (
        Job("later_blocker", 5, Profile(10, 1, 10), Profile(1, 1, 1)),
        Job("reserved", 5.01, Profile(12, 1, 10), Profile(1, 1, 1)),
        Job("fits_before", 6, Profile(1, 1, 10), Profile(1, 1, 1)),
        Job("fits_gap", 0, Profile(4, 1, 10), Profile(1, 1, 1)),
    )
    q = replace(p, jobs=jobs)
    ms = (0, 1, 0, 1, 0, 2, 0, 2)
    s = reserve(q, ms, (0, 0, 0, 0, 0, 0, 0, 0))
    assert s.starts[2] == 15
    # Target order was different from chronological order, and equal boundary is allowed.
    assert s.commit_order.index(2) < s.commit_order.index(4)
    # An orthogonal short operation uses a gap left before a future reservation.
    gap = replace(
        q,
        jobs=(
            Job("A", 0, Profile(5, 0.5, 5), Profile(1, 1, 1)),
            Job("B", 0, Profile(10, 0.75, 7), Profile(1, 1, 1)),
            Job("C", 1, Profile(2, 0.5, 5), Profile(1, 1, 1)),
        ),
    )
    got = reserve(gap, (0, 1, 0, 1, 0, 2), (0, 0, 0, 0, 0, 0))
    assert got.starts[2] == 5 and got.starts[4] == 1
    assert got.commit_order.index(2) < got.commit_order.index(4)


def test_replay_and_mirrored_machine_labels() -> None:
    p = _example(compatible=True)
    rng = random.Random(20261130)
    for _ in range(60):
        offsets = [rng.uniform(0.05, 20.0) for _ in MS]
        reserved = reserve(p, MS, offsets)
        assert reserved.reason is None
        replay = reserve(p, MS, offsets_for(p, MS, reserved.starts))
        assert max(abs(a - b) for a, b in zip(replay.starts, reserved.starts, strict=True)) < 1e-12
        mirror = replace(p, instances=tuple(reversed(p.instances)))
        rerun = reserve(mirror, tuple(2 - m for m in MS), offsets)
        assert rerun == reserved


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_offsets(bad: float) -> None:
    p = _example()
    with pytest.raises(ValueError, match="finite and nonnegative"):
        reserve(p, MS, [0, 0, bad, 0])


def test_fallback_same_space_and_diagnostics() -> None:
    p = _example()
    group = build_witnesses(p, MS)
    out = decode(p, MS, [0, 0, 0, 1000], witnesses=group)
    assert out.fell_back and out.reason == "tariff_horizon" and out.witness is group.fastest
    assert out.witness is not None
    assert len(out.witness.candidate.schedule.resource_wait) == 4
    assert len(out.witness.candidate.schedule.intentional_wait) == 4
    assert out.witness.candidate.genotype.ms == MS
    assert out.witness.candidate.genotype.os == (0, 0, 1, 1)
    with pytest.raises(ValueError, match="belong"):
        decode(p, (0, 2, 0, 1), [0] * 4, witnesses=group)
    tight = _example(horizon=5)
    assert decode(tight, MS, [0] * 4).reason == "no_feasible_witness"


@pytest.mark.skipif(
    importlib.util.find_spec("_neural_timing") is None, reason="Build Step 1 native module"
)
def test_native_output_and_verification_modes() -> None:
    p = _example()
    group = build_witnesses(p, MS)
    engine = BatchEngine(p)
    actions = np.asarray([[0, 0, 0, 0], [0, 0, 1000, 0], [0, 0, 1e-7, 0]])
    out = engine.expand(group, actions, workers=2, verify="all", windows=True)
    assert out["flows"].tolist() == [14, 14, 23]
    assert out["fell_back"].tolist() == [False, True, False]
    assert len(out["verified"]) == 3
    certified = engine.certify_row(group, out, 2)
    assert certified.evaluation.flow == 23
    assert certified.schedule.starts == tuple(out["starts"][2])
    assert len(certified.schedule.intentional_wait) == len(MS)
    with pytest.raises(ValueError, match="missing"):
        engine.certify_row(group, out, -1)
    assert len(engine.expand(group, actions, verify=[2])["verified"]) == 1
    assert "windows" not in engine.expand(group, actions)
    assert engine.expand(group, np.zeros((0, 4)))["starts"].shape == (0, 4)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        engine.expand(group, [[0, 0, float("inf"), 0]])
    with pytest.raises(ValueError, match=r"Expected a \[K, 2N\]"):
        engine.expand(group, np.zeros((2, 3)))


@pytest.mark.skipif(
    importlib.util.find_spec("_neural_timing") is None, reason="Build Step 1 native module"
)
def test_native_resource_sum_on_compute_tolerance() -> None:
    p = _example()
    # With naive summation the last job fits at time zero. Reference float
    # summation is one ulp greater and has to move it to the completion event.
    weights = (
        0.07930798437160504,
        0.09015144089188892,
        0.07613875315265198,
        0.07457933705164416,
        0.0764332759298037,
        0.6033892096024062,
    )
    jobs = tuple(
        Job(str(i), 0, Profile(10, compute, 1), Profile(1, 0.1, 1))
        for i, compute in enumerate(weights)
    )
    p = replace(p, jobs=jobs)
    group = build_witnesses(p, (0, 1) * len(jobs))
    result = BatchEngine(p).expand(group, np.zeros((1, 12)), verify="all")
    assert result["starts"][0, 10] == 10


def test_public_signed_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[3] / "outputs/stress_bench_v2_dev_20261129"
    if not root.is_dir():
        pytest.skip("The frozen public data is distributed separately from the repository")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from audit_neural_timing import contract_audit  # type: ignore[import-not-found]

    rows, _ = contract_audit(root, native=importlib.util.find_spec("_neural_timing") is not None)
    assert len(rows) == 28 and all(row["status"] == "PASS" for row in rows)
