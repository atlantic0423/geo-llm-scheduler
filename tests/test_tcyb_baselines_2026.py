"""Exactness, deterministic prefixes, mathematical invariants, and deadline guards for the 6 TCYB baselines."""

from __future__ import annotations

import json
import os
from math import isfinite
from pathlib import Path

import numpy as np
import pytest

from geo_llm_scheduler.domain.models import ProblemInstance
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.validation import validate_genotype
from research.baselines2026 import (
    _tcyb_3d_eda_rl,
    _tcyb_gdrl,
    _tcyb_hoa_dstm,
    _tcyb_hrra,
    _tcyb_mlpso,
    _tcyb_pbiga,
)
from research.baselines2026._baseline_common import ExactRun
from research.baselines2026.campaign import (
    TCYB_BASELINE_ARMS,
    _load_public,
    _manifest,
    _safe_path,
    run_baseline,
)

CASES = ("K1_1", "K2_1", "K3_1", "K4_1", "K5_1", "K6_1", "K7_1")


@pytest.fixture(scope="module")
def public_root() -> Path:
    raw = os.environ.get("GEO_PUBLIC_DEV")
    if not raw:
        default = Path(r"E:\LLM调度\outputs\stress_bench_v2_dev_20261129")
        if default.is_dir():
            raw = str(default)
        else:
            pytest.skip("GEO_PUBLIC_DEV must point to the public development/contract bundle")
    return _safe_path(Path(raw), "public test data")


def _problem(public_root: Path, case: str) -> ProblemInstance:
    return _load_public(
        public_root, "contract_28", case, _manifest(public_root)[f"contract_28/{case}.json"]
    )


@pytest.fixture
def short_tcyb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compact deterministic sizes for unit tests; production runs use unmodified paper defaults."""
    monkeypatch.setattr(_tcyb_pbiga, "_POP_SIZE", 10)
    monkeypatch.setattr(_tcyb_mlpso, "_SWARM_SIZE", 8)
    monkeypatch.setattr(_tcyb_mlpso, "_DSLS_I", 2)
    monkeypatch.setattr(_tcyb_hoa_dstm, "_POP_SIZE", 8)
    monkeypatch.setattr(_tcyb_hoa_dstm, "_DSTM_EVAL_CAP", 12)
    monkeypatch.setattr(_tcyb_3d_eda_rl, "_POP_SIZE", 9)
    monkeypatch.setattr(_tcyb_hrra, "_POP_SIZE", 6)
    monkeypatch.setattr(_tcyb_gdrl, "_BATCH", 3)
    monkeypatch.setattr(_tcyb_gdrl, "_PPO_EPOCHS", 2)


@pytest.mark.parametrize("arm", TCYB_BASELINE_ARMS)
def test_tcyb_exactness_and_deterministic_prefix(
    arm: str, public_root: Path, short_tcyb: None
) -> None:
    problem = _problem(public_root, "K7_1")
    a, front = run_baseline(problem, arm, 29301, 20.0, max_steps=4, clock=lambda: 0.0)
    b, again = run_baseline(problem, arm, 29301, 20.0, max_steps=4, clock=lambda: 0.0)
    assert front and a["diagnostics"] == b["diagnostics"]
    assert front == again
    assert a["commits_after_deadline"] == b["commits_after_deadline"] == 0
    for c in front:
        validate_genotype(problem, c.genotype)
        assert c.evaluation == evaluate(problem, c.genotype, c.schedule)
        assert all(isfinite(v) for v in c.evaluation.objectives)

    d = a["diagnostics"]
    if arm == "TCYB_PBIGA":
        assert all(d[f"init_I{k}"] > 0 for k in range(1, 6))
        assert d["q_updates"] > 0 and d["global_crossovers"] > 0
        assert d.get("dc_case1", 0) + d.get("dc_case23", 0) > 0
    elif arm == "TCYB_MLPSO":
        assert d["particle_updates"] > 0 and d["active_archive_size"] > 0
        assert d.get("dsls_relocate_c1", 0) + d.get("dsls_relocate_c2", 0) > 0
    elif arm == "TCYB_HOA_DSTM":
        assert d["sarsa_steps"] + d["ql_steps"] == 4
        assert d["dstm_syncs"] > 0 and d.get("dstm_fa_evals", 0) + d.get("dstm_os_evals", 0) > 0
    elif arm == "TCYB_3D_EDA_RL":
        assert d["pm_updates"] == 4 and d["rl_updates"] == 4 and sum(d["actions"]) == 4
    elif arm == "TCYB_HRRA":
        assert d["milp1_solves"] >= d["milp1_feasible"] > 0
        assert d["drrm_calls"] > 0 and d["srrm_triggered"] == 1 and d["srrm_evals"] > 0
    elif arm == "TCYB_GDRL":
        assert d["gradient_updates"] > 0 and d["parameter_displacement"] > 0
        assert d["rollouts"] > 0 and d["greedy_evals"] > 0


@pytest.mark.parametrize("arm", TCYB_BASELINE_ARMS)
def test_tcyb_guard_discards_late_candidates(
    arm: str, public_root: Path, short_tcyb: None
) -> None:
    problem = _problem(public_root, "K1_1")
    ticks = 0

    def clock() -> float:
        nonlocal ticks
        ticks += 1
        return ticks / 10000.0

    ledger, front = run_baseline(problem, arm, 29302, 0.06, clock=clock)
    assert ledger["commits_after_deadline"] == 0
    assert 0.0 <= ledger["last_commit"]["raw"] < 0.06
    assert front and ledger["elapsed_s"] < 0.065
    for c in front:
        validate_genotype(problem, c.genotype)
        assert c.evaluation == evaluate(problem, c.genotype, c.schedule)


@pytest.mark.parametrize("case", CASES)
def test_tcyb_each_contract_family_all_arms(
    case: str, public_root: Path, short_tcyb: None
) -> None:
    problem = _problem(public_root, case)
    for arm in TCYB_BASELINE_ARMS:
        ledger, front = run_baseline(problem, arm, 29303, 20.0, max_steps=1, clock=lambda: 0.0)
        assert ledger["commits_after_deadline"] == 0
        assert front
        for c in front:
            validate_genotype(problem, c.genotype)
            assert c.evaluation == evaluate(problem, c.genotype, c.schedule)
            assert all(isfinite(v) for v in c.evaluation.objectives)


def test_mlpso_sparse_hamming_equals_dense_eq13_15(public_root: Path) -> None:
    problem = _problem(public_root, "K7_1")
    run = ExactRun(problem, 123, 10.0, 1, clock=lambda: 0.0)
    n = len(problem.jobs)
    all_paths = tuple(sorted({pd for pairs in run.legal for pd in pairs}))
    p2i = {pd: k for k, pd in enumerate(all_paths)}

    def dense(rep: _tcyb_mlpso._MatrixRep) -> tuple[np.ndarray, np.ndarray]:
        xc = np.zeros((2 * n + 1, 2 * n + 1), dtype=int)
        for u, v in zip(rep.seq, rep.seq[1:], strict=False):
            xc[u, v] = 1
            xc[v, u] = 1
        xta = np.zeros((n, len(all_paths)), dtype=int)
        for j, k in enumerate(rep.alloc):
            xta[j, k] = 1
        return xc, xta

    for _ in range(10):
        r1 = _tcyb_mlpso._encode_matrix(run.random_genome().genotype, n, p2i)
        r2 = _tcyb_mlpso._encode_matrix(run.random_genome().genotype, n, p2i)
        xc1, xta1 = dense(r1)
        xc2, xta2 = dense(r2)
        expected = int(np.abs(xc1 - xc2).sum() + np.abs(xta1 - xta2).sum())
        assert _tcyb_mlpso.hamming_distance(r1, r2) == expected


def test_3d_eda_pm_normalization_and_mask_invariant(public_root: Path) -> None:
    problem = _problem(public_root, "K7_1")
    run = ExactRun(problem, 456, 10.0, 1, clock=lambda: 0.0)
    n = len(problem.jobs)
    n_reg = len(problem.regions)
    by_reg = _tcyb_3d_eda_rl._by_region(run)
    pm = _tcyb_3d_eda_rl.init_3d_pm(n, n_reg, by_reg)
    elites = [_tcyb_3d_eda_rl._init_chrom(run, 2, by_reg, 0.5) for _ in range(4)]
    pm = _tcyb_3d_eda_rl.update_3d_pm(pm, elites, by_reg, beta=0.85)

    for j in range(n):
        assert float(pm[j, j, :].sum()) == pytest.approx(1.0, abs=1e-9)
        for r in range(n_reg):
            if r not in by_reg[j]:
                assert pm[j, j, r] == 0.0
    for r in range(n_reg):
        sl = pm[:, :, r].copy()
        np.fill_diagonal(sl, 0.0)
        assert float(sl.sum()) == pytest.approx(1.0, abs=1e-9)


def test_gdrl_analytic_gradient_matches_finite_difference(public_root: Path) -> None:
    problem = _problem(public_root, "K7_1")
    run = ExactRun(problem, 789, 10.0, 1, clock=lambda: 0.0)
    by_reg = _tcyb_gdrl._by_region(run)
    policy = _tcyb_gdrl._GDRLPolicy(run.rng)
    _, records, _, _ = _tcyb_gdrl._rollout(run, policy, by_reg, 0.8, greedy=False, scale_ref=None)

    p1_rec = next(r for r in records if r.phase == 1)
    p2_rec = next(r for r in records if r.phase == 2)
    eps = 1e-6

    for rec in (p1_rec, p2_rec):
        adv, ret = 0.37, -0.42
        _, grads = policy.step_loss_and_grads(rec, adv, ret)
        params = policy.params()
        # Spot-check gradients across every HGNN stage, actor head, and critic head.
        for p_arr, g_arr in zip(params, grads, strict=True):
            flat_p = p_arr.ravel()
            flat_g = g_arr.ravel()
            check_idx = int(np.argmax(np.abs(flat_g)))
            orig = float(flat_p[check_idx])
            flat_p[check_idx] = orig + eps
            loss_plus, _ = policy.step_loss_and_grads(rec, adv, ret)
            flat_p[check_idx] = orig - eps
            loss_minus, _ = policy.step_loss_and_grads(rec, adv, ret)
            flat_p[check_idx] = orig
            num_g = (loss_plus - loss_minus) / (2.0 * eps)
            ana_g = float(flat_g[check_idx])
            assert ana_g == pytest.approx(num_g, rel=1e-4, abs=1e-5)


def test_hoa_dstm_preserves_os_occurrences_under_ties(public_root: Path) -> None:
    """Regression test: repeated tie acceptance inside DSTM OS/FA scans must never duplicate OS tokens."""
    problem = _problem(public_root, "K7_1")
    run = ExactRun(problem, 999, 10.0, 1, clock=lambda: 0.0)
    by_reg = _tcyb_hoa_dstm._by_region(run)
    elite = run.evaluate(run.random_genome(), "dstm_test")
    # Constant score forces every non-noop neighbor to enter the `<= cur_score` branch.
    tuned = _tcyb_hoa_dstm._dstm(run, elite, lambda _c: 1.0, by_reg)
    validate_genotype(problem, tuned.genotype)
    assert run.stats["dstm_fa_evals"] + run.stats["dstm_os_evals"] > 0


def test_mlpso_dsls_snapshot_safe_under_archive_shrink(public_root: Path) -> None:
    """Regression test: DSLS route-crossover updating/pruning archive must never invalidate snapshot indices."""
    problem = _problem(public_root, "K7_1")
    run = ExactRun(problem, 2026, 10.0, 1, clock=lambda: 0.0)
    n = len(problem.jobs)
    all_paths = tuple(sorted({pd for pairs in run.legal for pd in pairs}))
    p2i = {pd: k for k, pd in enumerate(all_paths)}
    by_reg = _tcyb_mlpso._by_region(run)
    archive: list[tuple[object, _tcyb_mlpso._MatrixRep]] = []
    for _ in range(12):
        c = run.evaluate(run.random_genome(), "dsls_test")
        _tcyb_mlpso._update_archive(archive, c, _tcyb_mlpso._encode_matrix(c.genotype, n, p2i))  # type: ignore[arg-type]
    _tcyb_mlpso._dsls(run, archive, by_reg, p2i)  # type: ignore[arg-type]
    assert archive


def test_tcyb_sources_registry() -> None:
    path = Path(__file__).resolve().parents[1] / "docs/experiments/tcyb_baselines_sources.json"
    sources = json.loads(path.read_text(encoding="utf-8"))
    assert [s["arm"] for s in sources] == list(TCYB_BASELINE_ARMS)
    assert len({s["doi"].casefold() for s in sources}) == 6
    assert set(s["year"] for s in sources) <= {2024, 2025, 2026}
    assert all(s["journal"] == "IEEE Transactions on Cybernetics" for s in sources)
