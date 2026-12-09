"""Training-preparation invariants runnable without any formal optimizer steps."""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, replace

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
from geo_llm_scheduler.neural_timing.actions import catalogue
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.data import physical_fingerprint


def _instance() -> ProblemInstance:
    p = Profile(5, 0.7, 4)
    return ProblemInstance(
        (Job("j", 0, p, p, 2),),
        (Region("r", (Tariff(0, 900, 1), Tariff(900, 1800, 0.1)), 0.3),),
        (ServingInstance("p", 0, 8, 0.2, 1, (0,)), ServingInstance("d", 0, 8, 0.1, 0.8, (1,))),
    )


@pytest.mark.skipif(importlib.util.find_spec("_neural_timing") is None, reason="Build native first")
def test_anchor_uses_actual_prefill_finish() -> None:
    env = BatchEngine(_instance())
    g = env.extract_est_features((0, 1))
    res = env.expand(
        g, [[0.0, 1.0], [0.0, 0.0]], anchors=np.asarray([[10.0, 9.0], [-1, -1]]), verify="all"
    )
    assert np.array_equal(res["starts"], np.array([[10.0, 18.0], [0.0, 7.0]]))
    assert g.payload["ready"] == [0, 7]
    assert env.certify_row(g, res, 0).evaluation.feasible


def test_canonical_fingerprint_ignores_labels_and_order() -> None:
    problem = _instance()
    clone = replace(
        problem,
        jobs=(replace(problem.jobs[0], name="different"),),
        regions=(replace(problem.regions[0], name="different"),),
        instances=tuple(replace(m, name=str(i)) for i, m in enumerate(reversed(problem.instances))),
    )
    assert physical_fingerprint(asdict(problem)) == physical_fingerprint(asdict(clone))
    changed = replace(clone, jobs=(replace(clone.jobs[0], release=0.001),))
    assert physical_fingerprint(asdict(clone)) != physical_fingerprint(asdict(changed))


@pytest.mark.skipif(importlib.util.find_spec("_neural_timing") is None, reason="Build native first")
@pytest.mark.parametrize("second_duration", [50.0, 49.5])
def test_peak_anchor_reaches_both_tied_or_near_tied_windows(second_duration: float) -> None:
    stage = Profile(50, 0.8, 4)
    problem = ProblemInstance(
        (
            Job("first", 0, stage, stage),
            Job("second", 900, stage, replace(stage, duration=second_duration)),
        ),
        (Region("r", (Tariff(0, 3600, 1),), 1),),
        (ServingInstance("m", 0, 8, 0, 1),),
    )
    engine = BatchEngine(problem)
    group = engine.extract_est_features((0, 0, 0, 0))
    options = catalogue(group)
    assert options.valid[:, 4].tolist() == [True] * 4
    assert options.starts[:, 4].tolist() == [900, 900, 1800, 1800]
    assert options.residual_cap[:, 0].tolist() == [0] * 4
    assert options.residual_cap[:, 4].max() == 300
    out = engine.expand(
        group, np.zeros((1, 4)), anchors=options.starts[:, 4][None, :], verify="all"
    )
    assert bool(out["feasible"][0])
