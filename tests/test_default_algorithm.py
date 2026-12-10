"""Provisional default wires GS4+I05+N7(MOEAD-B-DIFF x N-PGLS)+ShadowPulse/1B-LP without Q-learning."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from test_lsv2_fast_rightshift import CAL, synthetic

from geo_llm_scheduler import default_algorithm as default
from geo_llm_scheduler.experiments import s4_moead, trans_runner
from geo_llm_scheduler.experiments.gs4_i05_shadow_lp import (
    GS4_BASE_ARM,
    make_npgls_search,
    run_combined_with_front,
    tail_budgets,
)
from geo_llm_scheduler.experiments.runner import run_config
from geo_llm_scheduler.io.loaders import save_instance
from geo_llm_scheduler.lsv2.qlearning import QLearningSearch
from geo_llm_scheduler.lsv2.search import LSV2Search
from research.npgls.phase2_e2e import run_phase2_arm, verify_front_exact


@pytest.mark.parametrize("jobs,budget", [(50, 600), (100, 1200), (200, 2400)])
def test_default_inclusive_budget_and_frozen_arm_without_calibration(monkeypatch, jobs, budget):
    monkeypatch.setattr(default, "load_instance", lambda _: SimpleNamespace(jobs=range(jobs)))
    calls = []
    monkeypatch.setattr(default.trans_runner, "run_case", lambda *a, **kw: calls.append((a, kw)))
    default.run_default("instance.json", "out", seed=9)
    args, kwargs = calls[0]
    assert args == ("NPGLS_B11_NOVEL_PHYS_LP", Path("instance.json"), Path("out"))
    assert kwargs == dict(calibration=None, seed=9, seconds=budget)


def test_missing_calibration_legacy_and_unknown_size_fail_before_output(tmp_path):
    output = tmp_path / "out"
    for arm in (default.PREVIOUS_DEFAULT_ALGORITHM, default.LEGACY_DEFAULT_ALGORITHM):
        with pytest.raises(ValueError, match="calibration"):
            default.run_default("missing", output, algorithm=arm, calibration={})
    instance = tmp_path / "tiny.json"
    save_instance(synthetic()[0], instance)
    with pytest.raises(ValueError, match="default budget"):
        default.run_default(instance, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "kwargs",
    [{"seconds": 0}, {"seconds": float("nan")}, {"seconds": True}, {"seconds": 1, "seed": True}],
)
def test_invalid_run_parameters_fail_before_search(kwargs):
    with pytest.raises(ValueError):
        default.run_default("missing", "out", **kwargs)


def test_profile_dispatch_and_historical_override_rejection(tmp_path, monkeypatch):
    calibration = tmp_path / "cal.json"
    calibration.write_text(json.dumps({"fold": CAL}))
    calls = []
    monkeypatch.setattr(default, "run_default", lambda *a, **kw: calls.append((a, kw)))
    data = yaml.safe_load(Path("configs/default.yaml").read_text())
    assert data["profile"] == default.DEFAULT_PROFILE == "working-default/v3"
    run_config(
        "configs/default.yaml",
        seed=4,
        output="out",
        instance="input",
        seconds=2,
    )
    assert calls == [
        (
            ("input", "out"),
            dict(calibration=None, seed=4, seconds=2, algorithm=default.DEFAULT_ALGORITHM),
        )
    ]

    # Previous working-default/v2 routes to archived GS4_I05_shadow_lp with calibration.
    calls.clear()
    default.run_default_config(
        {"profile": default.PREVIOUS_DEFAULT_PROFILE},
        seed=5,
        output="out_v2",
        instance="input",
        calibration=calibration,
        calibration_key="fold",
        seconds=3,
    )
    assert calls == [
        (
            ("input", "out_v2"),
            dict(
                calibration=CAL,
                seed=5,
                seconds=3,
                algorithm=default.PREVIOUS_DEFAULT_ALGORITHM,
            ),
        )
    ]

    # Legacy working-default/v1 routes to archived GS4_GUIDED_RAND_SWITCH_D4 with calibration.
    calls.clear()
    default.run_default_config(
        {"profile": default.LEGACY_DEFAULT_PROFILE},
        seed=6,
        output="out_v1",
        instance="input",
        calibration=calibration,
        calibration_key="fold",
        seconds=3,
    )
    assert calls == [
        (
            ("input", "out_v1"),
            dict(
                calibration=CAL,
                seed=6,
                seconds=3,
                algorithm=default.LEGACY_DEFAULT_ALGORITHM,
            ),
        )
    ]
    with pytest.raises(ValueError, match="overrides require"):
        run_config("configs/smoke.yaml", seconds=1)
    with pytest.raises(ValueError, match="unknown fields"):
        default.run_default_config({"profile": default.DEFAULT_PROFILE, "r1": True})
    with pytest.raises(ValueError, match="requires instance"):
        default.run_default_config(data)
    with pytest.raises(ValueError, match="calibration_key requires calibration"):
        default.run_default_config(
            data,
            instance="input",
            output="out",
            calibration_key="fold",
        )


def test_npgls_search_has_no_qlearning_and_matches_phase2_e2e():
    cfg = s4_moead.arm_config(GS4_BASE_ARM, 1, 2.0)
    search = make_npgls_search(cfg)
    assert isinstance(search, LSV2Search)
    assert not isinstance(search, QLearningSearch)

    problem, _ = synthetic(4)
    capture_v3: dict = {}
    ledger_v3, _r3, _p3, _l3, _t3, front_v3 = run_combined_with_front(
        problem,
        default.DEFAULT_ALGORITHM,
        seed=1,
        budget=2.0,
        max_generations=1,
        capture=capture_v3,
    )
    capture_p2: dict = {}
    ledger_p2, _rp, _pp, _lp, _tp, front_p2 = run_phase2_arm(
        problem,
        default.DEFAULT_ALGORITHM,
        seed=1,
        budget=2.0,
        max_generations=1,
        capture=capture_p2,
    )
    assert ledger_v3["commits_after_deadline"] == 0
    assert ledger_p2["commits_after_deadline"] == 0
    assert capture_v3["q_table"] is None and capture_p2["q_table"] is None
    assert "npgls" in ledger_v3 and "npgls" in ledger_p2
    assert len(ledger_v3["slots"]) == len(ledger_p2["slots"]) == 8
    for prob_front in (front_v3, front_p2):
        checked, mismatches = verify_front_exact(problem, prob_front)
        assert checked == len(prob_front) >= 1 and mismatches == 0


def test_cli_without_config_executes_v3_default_without_qlearning_and_exact_audit(
    tmp_path, monkeypatch, capsys
):
    instance, calibration, output = (
        tmp_path / "tiny.json",
        tmp_path / "cal.json",
        tmp_path / "result",
    )
    save_instance(synthetic(4)[0], instance)
    calibration.write_text(json.dumps(CAL))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--instance",
            str(instance),
            "--output",
            str(output),
            "--seconds",
            "2",
        ],
    )
    runpy.run_module("geo_llm_scheduler.cli.run", run_name="__main__")
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "complete" and summary["independent_exact_audit"] == "passed"
    assert summary["algorithm"] == default.DEFAULT_ALGORITHM == "NPGLS_B11_NOVEL_PHYS_LP"
    assert summary["budget_seconds"] == 2
    assert summary["archive_size"] > 0

    raw_budget, p1_budget, lp_budget = tail_budgets(2, True)
    actual = json.loads((output / "algorithm_config.json").read_text())
    assert actual["protocol"] == "gs4-i05-npgls-shadow-lp/v1"
    assert actual["arm"] == "NPGLS_B11_NOVEL_PHYS_LP"
    assert actual["initialization"] == "bill4"
    assert actual["guided"]["destroy_count"] == 4 and not actual["guided"]["direction_aware"]
    assert actual["local_search"]["engine"] == "npgls"
    assert actual["local_search"]["seed_mode"] == "b_diff"
    assert actual["local_search"]["mode"] == "phys_only"
    assert actual["local_search"]["q_learning"] is False
    assert actual["local_search"]["destroy_repair_in_ls"] is False
    assert actual["local_search"]["offline_weights"] is False
    assert actual["local_search"]["calibration_required"] is False
    assert actual["local_search"]["isolate_i05_bucket"] is True
    assert actual["i05"] == {
        "mode": "AB_tightB",
        "group_coexist": True,
        "group_min_share": 0.20,
        "group_max_share": 0.65,
        "group_budget_soft_cap": 0.08,
        "group_budget_hard_cap": 0.14,
    }
    assert actual["shadow_lp"]["pulse_arm"] == "early_lp_only"
    assert actual["shadow_lp"]["terminal_lp_slots"] == 8
    assert actual["budgets"]["raw_seconds"] == pytest.approx(raw_budget)
    assert actual["budgets"]["p1_seconds"] == pytest.approx(p1_budget)
    assert actual["budgets"]["terminal_lp_seconds"] == pytest.approx(lp_budget)

    shadow = json.loads((output / "shadow_lp.json").read_text())
    ledger = shadow["ledger"]
    assert ledger["arm"] == "NPGLS_B11_NOVEL_PHYS_LP"
    assert ledger["commits_after_deadline"] == 0
    assert len(ledger["slots"]) == 8
    assert "npgls" in ledger
    assert ledger["i05"]["group_min_share"] == pytest.approx(0.20)
    assert ledger["i05"]["group_max_share"] == pytest.approx(0.65)
    assert ledger["i05"]["group_budget_soft_cap"] == pytest.approx(0.08)
    assert ledger["i05"]["group_budget_hard_cap"] == pytest.approx(0.14)
    assert not (output / "q_table.json").exists()
    assert not (output / "r1_online.json").exists()
    assert not (output / "gap_allocation.json").exists()
    with pytest.raises(FileExistsError):
        default.run_default(instance, output, seconds=2)

    # Historical GS4_I05_shadow_lp (v2) and GS4_GUIDED_RAND_SWITCH_D4 (v1) remain reproducible.
    for idx, legacy_arm in enumerate(
        (default.PREVIOUS_DEFAULT_ALGORITHM, default.LEGACY_DEFAULT_ALGORITHM), start=1
    ):
        legacy_out = tmp_path / f"legacy_{idx}"
        legacy = trans_runner.run_case(
            legacy_arm,
            instance,
            legacy_out,
            seed=1,
            seconds=1,
            calibration=CAL,
        )
        assert legacy["status"] == "complete"
        assert legacy["algorithm"] == legacy_arm
        assert legacy["independent_exact_audit"] == "passed"
        assert (legacy_out / "q_table.json").exists()


def test_cli_missing_inputs_reports_actionable_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit, match="2"):
        runpy.run_module("geo_llm_scheduler.cli.run", run_name="__main__")
    assert "requires instance" in capsys.readouterr().err
