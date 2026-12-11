"""Exactness, deterministic prefixes, algorithm mechanisms and public campaign guards."""

from __future__ import annotations

import json
import os
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np
import pytest

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.validation import validate_genotype
from research.baselines2026 import _agoea, _cmoea_ts, _drl_lsh, _masked_ppo, _q_alns, _r2d_ego, _sas
from research.baselines2026.campaign import (
    CLASSIC_ARMS,
    DEFAULT_ARMS,
    NEW_BASELINE_ARMS,
    _load_public,
    _manifest,
    _matrix,
    _safe_path,
    run_baseline,
)

NEW_NONLEARN = ("EJOR_MLSM", "EJOR_BB_SPACES", "EJOR_BCMS", "TEVC_TIEA", "TEVC_TMOEA", "TEVC_AGOEA")
CASES = ("K1_1", "K2_1", "K3_1", "K4_1", "K5_1", "K6_1", "K7_1")


@pytest.fixture(scope="module")
def public_root() -> Path:
    raw = os.environ.get("GEO_PUBLIC_DEV")
    if not raw:
        pytest.skip("GEO_PUBLIC_DEV must point to the public development/contract bundle")
    return _safe_path(Path(raw), "public test data")


def _problem(public_root: Path, case: str) -> ProblemInstance:
    return _load_public(
        public_root, "contract_28", case, _manifest(public_root)[f"contract_28/{case}.json"]
    )


@pytest.fixture
def short_mechanisms(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fixed work for unit tests. The campaign uses the unmodified algorithm settings.
    monkeypatch.setattr(_q_alns, "_WARMUP", 0)
    monkeypatch.setattr(_masked_ppo, "_ROLLOUT", 12)
    monkeypatch.setattr(_masked_ppo, "_EPOCHS", 2)
    monkeypatch.setattr(_drl_lsh, "_ROLLOUT", 8)
    monkeypatch.setattr(_cmoea_ts, "_BATCH", 2)
    monkeypatch.setattr(_cmoea_ts, "_SIZE", 20)
    monkeypatch.setattr(_agoea, "_SIZE", 16)
    monkeypatch.setattr(_r2d_ego, "_RAYS", 16)
    monkeypatch.setattr(_r2d_ego, "_INNER_GENERATIONS", 4)
    monkeypatch.setattr(_sas, "_EPOCHS", 2)


@pytest.mark.parametrize("arm", NEW_BASELINE_ARMS)
def test_mechanism_exactness_and_deterministic_prefix(
    arm: str, public_root: Path, short_mechanisms: None
) -> None:
    problem = _problem(public_root, "K7_1")
    a, front = run_baseline(problem, arm, 29301, 10.0, max_steps=8, clock=lambda: 0.0)
    b, again = run_baseline(problem, arm, 29301, 10.0, max_steps=8, clock=lambda: 0.0)
    assert front and a["diagnostics"] == b["diagnostics"]
    assert front == again
    assert a["commits_after_deadline"] == b["commits_after_deadline"] == 0
    for c in front:
        validate_genotype(problem, c.genotype)
        assert c.evaluation == evaluate(problem, c.genotype, c.schedule)
        assert all(isfinite(v) for v in c.evaluation.objectives)
    d = a["diagnostics"]
    if arm in ("EJOR_MASKED_PPO", "EJOR_DRL_LSH"):
        assert d["gradient_updates"] > 0 and d["parameter_displacement"] > 0
    elif arm == "EJOR_Q_ALNS":
        assert d["td_updates"] > 0 and len(d["q"]) == 2 and sum(d["actions"]) == 8
    elif arm == "EJOR_MLSM":
        assert d["master_solves"] >= d["optimal_masters"] > 0
        assert a["counts"]["exact:mlsm_master"] > 0
    elif arm == "EJOR_BB_SPACES":
        assert a["counts"]["exact:bb_spaces:structural_root"] == 8
    elif arm == "EJOR_BCMS":
        assert d["edges_crossovers"] > 0 and d["matching_crossovers"] > 0
        assert d["cooperative_updates"] == 8
    elif arm == "TEVC_R2D_EGO":
        assert d["gp_refits"] == 16 and d["acquisition_generations"] == 32
        assert 0 < d["exact_infill"] < a["raw_exact"]
        assert d["proxy_candidates"] > d["exact_infill"]
    elif arm == "TEVC_CMOEA_TS":
        assert d["q_gradient_updates"] > 0 and d["q_parameter_displacement"] > 0
        assert sum(d["actions"]) == 8
    elif arm == "TEVC_SAS_RELATION":
        assert d["relation_votes"] > a["raw_exact"]
        assert d["pair_gradient_updates"] > 0 and d["relation_weight_displacement"] > 0
    elif arm == "TEVC_TIEA":
        assert a["counts"]["exact:tiea:deax"] == 8 and d["memory_size"] == 10
        assert d["population_size"] == 2
    elif arm == "TEVC_TMOEA":
        assert d["tree_insertions"] >= d["tree_size"] > 0 and d["topsis_crossovers"] == 8
    elif arm == "TEVC_AGOEA":
        assert d["mask_generations"] == 8 and d["native_populations"] >= 1


@pytest.mark.parametrize("arm", NEW_BASELINE_ARMS)
def test_guard_discards_late_candidates_on_contract(
    arm: str, public_root: Path, short_mechanisms: None
) -> None:
    problem = _problem(public_root, "K1_1")
    ticks = 0

    def clock() -> float:
        nonlocal ticks
        ticks += 1
        return ticks / 10000

    ledger, front = run_baseline(problem, arm, 29302, 0.06, clock=clock)
    assert ledger["commits_after_deadline"] == 0
    assert 0 <= ledger["last_commit"]["raw"] < 0.06
    assert front and ledger["elapsed_s"] < 0.062
    for c in front:
        assert c.evaluation == evaluate(problem, c.genotype, c.schedule)


@pytest.mark.parametrize("case", CASES)
def test_each_contract_family_all_arms(
    case: str, public_root: Path, short_mechanisms: None
) -> None:
    problem = _problem(public_root, case)
    for arm in NEW_BASELINE_ARMS:
        ledger, front = run_baseline(problem, arm, 29303, 10.0, max_steps=1, clock=lambda: 0.0)
        assert ledger["commits_after_deadline"] == 0
        assert front
        for c in front:
            validate_genotype(problem, c.genotype)
            assert c.evaluation == evaluate(problem, c.genotype, c.schedule)
            assert all(isfinite(v) for v in c.evaluation.objectives)


def test_q_credit_terminal_and_m2f_counterexample() -> None:
    q = np.zeros((2, 3))
    prior = np.zeros(3)
    q[1] = 100.0
    reward = _q_alns._update(q, prior, 0, 0, 1, 0.2, 0.1, 9, terminal=True)
    assert reward > 0 and q[0, 0] == pytest.approx(reward / 2)
    penalized = _q_alns._update(q, prior, 0, 1, 1, 0, 0, 9, terminal=True)
    assert penalized < 0 and q[0, 1] < 0
    ei = np.asarray([[8.0, 8.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 9.0]])
    assert _r2d_ego._many_to_few(ei, 2) == [0, 3]


def test_default_matrix_and_guard(public_root: Path, tmp_path: Path) -> None:
    assert len(DEFAULT_ARMS) == len(set(DEFAULT_ARMS)) == 18
    assert CLASSIC_ARMS == ("EXT_MOEAD", "EXT_NSGAII", "EXT_SPEA2", "EXT_EPS_IBEA")
    assert len(set(NEW_BASELINE_ARMS) - set(NEW_NONLEARN)) == 6
    actual = _matrix(public_root, DEFAULT_ARMS, (29301, 29302, 29303), ("F02_50", "F10_100"), None)
    assert len(actual) == 108
    assert Counter(u.seconds for u in actual) == {600.0: 54, 1200.0: 54}
    assert all(len(unit.instance_sha) == 64 for unit in actual)
    with pytest.raises(ValueError, match="Frozen/blind"):
        _safe_path(tmp_path / "blind_example", "test fixture")
    with pytest.raises(ValueError, match="Invalid arm"):
        _matrix(public_root, ("invented_arm",), (1,), ("F02_50",), 1)
    with pytest.raises(ValueError, match="SHA mismatch"):
        _load_public(public_root, "dev_30", "F02_50", "0" * 64)


def test_sources_match_registry() -> None:
    path = Path(__file__).resolve().parents[1] / "docs/experiments/baselines_sources.json"
    sources = json.loads(path.read_text(encoding="utf-8"))
    assert set(s["arm"] for s in sources) == set(NEW_BASELINE_ARMS)
    assert len({s["doi"].casefold() for s in sources}) == 12
    assert set(s["year"] for s in sources) <= {2025, 2026}
    by_type = Counter((s["journal"], s["category"]) for s in sources)
    assert len(by_type) == 4 and set(by_type.values()) == {3}
