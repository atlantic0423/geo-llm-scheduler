"""G1 provenance, paired branches, OOF isolation and inference contracts."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pytest
import torch

from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.upper_v2_features import MenuFeatures
from geo_llm_scheduler.neural_timing.upper_v2_g1 import (
    Limits,
    PrefixJournal,
    Source,
    _search,
    _snapshot,
    calibration_medians,
    future_seed,
    run_source,
    stage_draws,
)
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import (
    ARMS,
    MASTER,
    RECIPE,
    SIZES,
    Identity,
    derive,
    prepare_manifest,
    require_disjoint,
)
from geo_llm_scheduler.neural_timing.upper_v2_g1_stats import (
    Example,
    ReplicateScores,
    fit_ranker,
    gate,
    oof_actions,
    source_bootstrap,
)
from geo_llm_scheduler.neural_timing.upper_v2_policy import NewPoolZero, PurePriorA, UpperV2

OUTPUTS = Path(__file__).resolve().parents[3] / "outputs"
TRAIN = OUTPUTS / "neural_timing_train_v1"
DEV = OUTPUTS / "stress_bench_v2_dev_20261129"


@pytest.fixture(scope="module")
def manifest() -> dict:
    """Audit the actual approved public inputs when the distributed files are present."""
    if not (TRAIN / "train_index.json").exists() or not (DEV / "manifest.json").exists():
        pytest.skip("The published public inputs are stored outside the repository")
    return prepare_manifest(TRAIN, DEV)


@pytest.mark.parametrize("field", ["sha256", "physical_sha256", "ancestor", "task_ancestor"])
def test_collisions_fail_closed(field: str) -> None:
    a = Identity("a", "train", 50, 1, "x", "A", "B", "C", "D", "E")
    b = Identity("b", "validation", 50, 1, "y", "F", "G", "H", "I", "J")
    require_disjoint([a, b])
    with pytest.raises(ValueError, match=f"{field} collision"):
        require_disjoint([a, replace(b, **{field: getattr(a, field)})])


def test_missing_provenance_fails_before_reading_the_input(tmp_path: Path) -> None:
    train, dev = tmp_path / "train", tmp_path / "dev"
    train.mkdir()
    dev.mkdir()
    opaque = f"{derive(MASTER['train'], 1, 50, 0, 'opaque'):032x}"
    row = dict(opaque=opaque, jobs=50, input=f"inputs/train/{opaque}.json", sha256="a" * 64)
    (train / "train_index.json").write_text(
        json.dumps(
            dict(recipe=RECIPE, master_namespaces=MASTER, splits=dict(train=[row], validation=[]))
        ),
        encoding="utf-8",
    )
    (dev / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing provenance"):
        prepare_manifest(train, dev)


def test_public_grid_and_lineages_are_frozen(manifest: dict) -> None:
    audit = manifest["verification"]
    assert audit["counts"] == {"train": 3000, "validation": 300, "dev_30": 30}
    assert (
        audit["byte_collisions"]
        == audit["physical_collisions"]
        == audit["ancestor_collisions"]
        == 0
    )
    groups = [manifest[k] for k in ("calibration_30", "g1_60", "remaining_train", "validation")]
    assert list(map(len, groups)) == [30, 60, 2910, 300]
    for key in ("opaque", "sha256", "physical_sha256", "ancestor", "task_ancestor"):
        assert len({r[key] for group in groups for r in group}) == 3300
    for group, quota in ((groups[0], 1), (groups[1], 2), (groups[2], 97), (groups[3], 10)):
        assert Counter((r["jobs"], r["family"]) for r in group) == {
            (n, f): quota for n in SIZES for f in range(1, 11)
        }
    sources = groups[1]
    assert Counter(r["arm"] for r in sources) == dict.fromkeys(ARMS, 20)
    for size, counts in zip(SIZES, ((7, 7, 6), (7, 6, 7), (6, 7, 7)), strict=True):
        assert Counter(r["arm"] for r in sources if r["jobs"] == size) == dict(
            zip(ARMS, counts, strict=True)
        )
        for fold in range(5):
            rows = [r for r in sources if r["fold"] == fold and r["jobs"] == size]
            assert len(rows) == len({r["family"] for r in rows}) == 4
    for f in range(1, 11):
        assert Counter(r["arm"] for r in sources if r["family"] == f) == dict.fromkeys(ARMS, 2)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, (0, 0, 0, 0, 0)),
        (33, (0, 32, 32, 32, 32)),
        (129, (0, 32, 96, 128, 128)),
        (1000, (0, 224, 512, 800, 960)),
    ],
)
def test_stage_boundary_rounding(n: int, expected: tuple[int, ...]) -> None:
    assert stage_draws(n) == expected


def test_calibration_rounds_half_up_per_size() -> None:
    data = [dict(jobs=n, draws=d, post_init_exact=e) for n in SIZES for d, e in ((4, 0), (5, 1))]
    assert calibration_medians(data) == {str(n): {"D": 5, "E": 1} for n in SIZES}


def test_unselected_future_eliminates_noise_selection_bias() -> None:
    rng = np.random.default_rng(31002)
    tables = rng.normal(size=(6000, 2, 8))
    oracle, biased = [], []
    for a, b in tables:
        pair = ReplicateScores(tuple(a), tuple(b), 0)
        oracle.append(pair.oracle())
        biased.append((max(a) - a[0] + max(b) - b[0]) / 2)
    assert abs(float(np.mean(oracle))) < 0.03
    assert float(np.mean(biased)) > 1.15


def test_paired_stratified_bootstrap_and_gate() -> None:
    rows = [dict(jobs=n, oracle=n / 1000, ranker=n / 2000) for n in SIZES for _ in range(20)]
    report = source_bootstrap(rows)
    expected = sum(SIZES) / 3000
    assert report["oracle"]["mean"] == pytest.approx(expected)
    assert report["oracle"]["ci95"] == pytest.approx([expected, expected])
    assert gate(0.01, 0.001, [0.01, 0.01, -0.01], 0.003) == "pass"
    assert gate(0.01, 0.001, [0.01, 0.01, -0.01], 0.002) == "ranker_insufficient"
    assert gate(0.01, 0.0, [0.01, 0.01, -0.01], 0.003) == "oracle_insufficient"


def test_forced_sibling_actions_share_future_rng(manifest: dict) -> None:
    row = next(r for r in manifest["g1_60"] if r["jobs"] == 50 and r["arm"] == "zero")
    problem = load_instance(TRAIN / row["input"])
    control = UpperV2(NewPoolZero())
    common: dict[str, Any] = dict(
        problem=problem,
        seed=31002,
        budget=1.0,
        front=lambda row: None,
        proposal=lambda row, front: None,
        replay=True,
        capture=True,
    )
    state = _snapshot(_search(**common, arm="zero", cap=0, control=control), 0)
    options = control.prepare(state.members, state.archive_front, state.frame, 0, state.exact)
    assert len(options.menu) > 1
    streams = []
    for replica in (1, 2):
        siblings = []
        for action in (0, 1):
            branch = _snapshot(
                _search(
                    **common,
                    arm="a",
                    cap=1,
                    control=UpperV2(PurePriorA()),
                    base=state,
                    forced=action,
                    head=options,
                    replica_seed=future_seed(row["opaque"], 0, replica),
                ),
                1,
            )
            assert branch.controller is not None
            recorded = branch.controller
            siblings.append(
                (recorded.candidate_seed, recorded.scoring_rng, recorded.continuation_rng)
            )
        assert siblings[0] == siblings[1]
        streams.append(siblings[0])
    assert all(a != b for a, b in zip(*streams, strict=True))


def _separable(j: int) -> Example:
    features = np.zeros((2, 14))
    winner = (j // 5) % 2
    features[winner, 6] = 1.0
    values = tuple(1.0 if i == winner else 0.0 for i in range(2))
    feats = MenuFeatures(
        np.zeros(18), np.zeros((1, 1, 9)), np.zeros((1, 10)), features, np.zeros((2, 1)), (0, 0)
    )
    return Example(f"source-{j:02d}", j % 5, 0, feats, ReplicateScores(values, values, 0))


def test_ranker_recovers_signal_without_touching_rng_or_heldout_labels() -> None:
    examples = [_separable(j) for j in range(30)]
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    predicted = oof_actions(examples)
    captured = sum(r.scores.advantage(predicted[(r.source, r.stage)]) for r in examples)
    attainable = sum(r.scores.oracle() for r in examples)
    assert attainable > 0 and captured / attainable >= 0.95
    a = fit_ranker(examples, 0, epochs=2)
    switched = [
        replace(ex, scores=ReplicateScores((1000.0, -1000.0), (1000.0, -1000.0), 0))
        if ex.fold == 0
        else ex
        for ex in examples
    ]
    b = fit_ranker(switched, 0, epochs=2)
    assert all(torch.equal(v, b.state_dict()[name]) for name, v in a.state_dict().items())
    assert python_rng == random.getstate() and torch.equal(torch_rng, torch.get_rng_state())
    after = np.random.get_state(legacy=True)
    assert isinstance(after, tuple) and isinstance(numpy_rng, tuple)
    assert np.array_equal(after[1], numpy_rng[1]) and after[2:] == numpy_rng[2:]


def test_live_replay_and_terminal_branches_on_public_train(manifest: dict) -> None:
    row = next(r for r in manifest["g1_60"] if r["jobs"] == 50 and r["arm"] == "v2fast")
    problem = load_instance(TRAIN / row["input"])
    source = Source(row["opaque"], row["jobs"], row["family"], row["fold"], row["arm"])
    report = run_source(problem, source, {"D": 32, "E": 32}, Limits(max_proposals=32))
    assert report["live_completed_draws"] == 32
    assert [stage["draw"] for stage in report["stages"]] == [0, 32, 32, 32, 32]
    assert report["rss_peak_gib"] < 2.0
    for stage in report["stages"]:
        for replica in stage["replicas"]:
            for branch in replica["branches"]:
                assert branch["audits"] > 0
                assert branch["horizons"]["128"]["realized_draws"] == 128
                assert branch["horizons"]["512"]["realized_draws"] == 512
                assert branch["horizons"]["512"]["common_exact"] > 0


def test_live_deadline_boundary_has_matching_physical_replay(manifest: dict[str, Any]) -> None:
    row = next(r for r in manifest["g1_60"] if r["jobs"] == 50 and r["arm"] == "v2fast")
    problem = load_instance(TRAIN / row["input"])
    first = PrefixJournal(perf_counter())
    result = _search(
        problem,
        arm="v2fast",
        seed=31002,
        budget=0.65,
        cap=None,
        control=UpperV2(PurePriorA()),
        front=first.front,
        proposal=first.proposal,
        boundary=first.boundary,
    )
    assert result["stop"] == "budget" and first.d >= 32
    draw = (first.d // 32) * 32
    second = PrefixJournal(perf_counter())
    checked = _snapshot(
        _search(
            problem,
            arm="v2fast",
            seed=31002,
            budget=1.0,
            cap=draw,
            control=UpperV2(PurePriorA()),
            front=second.front,
            proposal=second.proposal,
            boundary=second.boundary,
            capture=True,
            replay=True,
        ),
        draw,
    )
    assert second.fingerprint == first.blocks[draw // 32][0]
    assert checked.completed_draws == draw and checked.pending is None
