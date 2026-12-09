"""Default adoption wires GS4 + I05(gshare guarded) + ShadowPulse/1B-LP and preserves legacy GS4."""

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
from geo_llm_scheduler.experiments.gs4_i05_shadow_lp import GS4_BASE_ARM, tail_budgets
from geo_llm_scheduler.experiments.runner import run_config
from geo_llm_scheduler.io.loaders import save_instance


@pytest.mark.parametrize("jobs,budget", [(50, 600), (100, 1200), (200, 2400)])
def test_default_inclusive_budget_and_frozen_arm(monkeypatch, jobs, budget):
    monkeypatch.setattr(default, "load_instance", lambda _: SimpleNamespace(jobs=range(jobs)))
    calls = []
    monkeypatch.setattr(default.trans_runner, "run_case", lambda *a, **kw: calls.append((a, kw)))
    default.run_default("instance.json", "out", calibration=CAL, seed=9)
    args, kwargs = calls[0]
    assert args == ("GS4_I05_shadow_lp", Path("instance.json"), Path("out"))
    assert kwargs == dict(calibration=CAL, seed=9, seconds=budget)


def test_missing_calibration_and_unknown_size_fail_before_output(tmp_path):
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="calibration"):
        default.run_default("missing", output, calibration={})
    instance = tmp_path / "tiny.json"
    save_instance(synthetic()[0], instance)
    with pytest.raises(ValueError, match="default budget"):
        default.run_default(instance, output, calibration=CAL)
    assert not output.exists()


@pytest.mark.parametrize(
    "kwargs",
    [{"seconds": 0}, {"seconds": float("nan")}, {"seconds": True}, {"seconds": 1, "seed": True}],
)
def test_invalid_run_parameters_fail_before_search(kwargs):
    with pytest.raises(ValueError):
        default.run_default("missing", "out", calibration=CAL, **kwargs)


def test_profile_dispatch_and_historical_override_rejection(tmp_path, monkeypatch):
    calibration = tmp_path / "cal.json"
    calibration.write_text(json.dumps({"fold": CAL}))
    calls = []
    monkeypatch.setattr(default, "run_default", lambda *a, **kw: calls.append((a, kw)))
    data = yaml.safe_load(Path("configs/default.yaml").read_text())
    assert data["profile"] == default.DEFAULT_PROFILE == "working-default/v2"
    run_config(
        "configs/default.yaml",
        seed=4,
        output="out",
        instance="input",
        calibration=calibration,
        calibration_key="fold",
        seconds=2,
    )
    assert calls == [(("input", "out"), dict(calibration=CAL, seed=4, seconds=2))]
    # Legacy working-default/v1 explicitly routes to the archived GS4 arm.
    run_config(
        "configs/default.yaml",
        seed=5,
        output="out_legacy",
        instance="input",
        calibration=calibration,
        calibration_key="fold",
        seconds=2,
    )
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
            dict(calibration=CAL, seed=6, seconds=3, algorithm=default.LEGACY_DEFAULT_ALGORITHM),
        )
    ]
    with pytest.raises(ValueError, match="overrides require"):
        run_config("configs/smoke.yaml", seconds=1)
    with pytest.raises(ValueError, match="unknown fields"):
        default.run_default_config({"profile": default.DEFAULT_PROFILE, "r1": True})
    with pytest.raises(ValueError, match="requires instance"):
        default.run_default_config(data)


def test_cli_without_config_executes_v2_default_and_exact_audit(tmp_path, monkeypatch, capsys):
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
            "--calibration",
            str(calibration),
            "--output",
            str(output),
            "--seconds",
            "1",
        ],
    )
    runpy.run_module("geo_llm_scheduler.cli.run", run_name="__main__")
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "complete" and summary["independent_exact_audit"] == "passed"
    assert summary["algorithm"] == default.DEFAULT_ALGORITHM == "GS4_I05_shadow_lp"
    assert summary["budget_seconds"] == 1
    assert summary["archive_size"] > 0

    raw_budget, p1_budget, lp_budget = tail_budgets(1, True)
    config = s4_moead.arm_config(GS4_BASE_ARM, 1, raw_budget)
    expected = s4_moead.configuration_record(GS4_BASE_ARM, config, CAL)
    actual = json.loads((output / "algorithm_config.json").read_text())
    assert actual["protocol"] == "gs4-i05-shadow-lp/v1"
    assert actual["arm"] == "GS4_I05_shadow_lp"
    assert actual["base_arm"] == GS4_BASE_ARM
    assert actual["guided"] == json.loads(json.dumps(expected["guided"]))
    assert actual["guided"]["destroy_count"] == 4 and not actual["guided"]["direction_aware"]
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
    assert ledger["arm"] == "GS4_I05_shadow_lp"
    assert ledger["commits_after_deadline"] == 0
    assert len(ledger["slots"]) == 8
    assert ledger["i05"]["group_min_share"] == pytest.approx(0.20)
    assert ledger["i05"]["group_max_share"] == pytest.approx(0.65)
    assert ledger["i05"]["group_budget_soft_cap"] == pytest.approx(0.08)
    assert ledger["i05"]["group_budget_hard_cap"] == pytest.approx(0.14)
    assert not (output / "r1_online.json").exists()
    assert not (output / "gap_allocation.json").exists()
    with pytest.raises(FileExistsError):
        default.run_default(instance, output, calibration=CAL, seconds=1)

    # Historical GS4_GUIDED_RAND_SWITCH_D4 remains reproducible via explicit runner call.
    legacy_out = tmp_path / "legacy"
    legacy = trans_runner.run_case(
        default.LEGACY_DEFAULT_ALGORITHM,
        instance,
        legacy_out,
        seed=1,
        seconds=1,
        calibration=CAL,
    )
    assert legacy["status"] == "complete"
    assert legacy["algorithm"] == "GS4_GUIDED_RAND_SWITCH_D4"
    assert legacy["independent_exact_audit"] == "passed"


def test_cli_missing_inputs_reports_actionable_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit, match="2"):
        runpy.run_module("geo_llm_scheduler.cli.run", run_name="__main__")
    assert "requires instance" in capsys.readouterr().err
