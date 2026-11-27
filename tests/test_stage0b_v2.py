"""Scripted probe boundary, restoration, treatment, and analysis checks."""

from pathlib import Path

import numpy as np
import pytest
from test_component_search_v4 import CAL, panel
from test_stage0a_outer_config import (
    EventCostClock,
    _archive_signature,
    _install_event_cost_gateway,
    _panel_report_metric,
    _pop_signature,
)

from geo_llm_scheduler.experiments import stage0a_outer_config as outer
from geo_llm_scheduler.experiments.stage0b_analysis import analyze_probes
from geo_llm_scheduler.experiments.stage0b_campaign import SEEDS, _cost, matrix
from geo_llm_scheduler.experiments.stage0b_catalog import STAGE0B_TEMPLATES, destroy_count
from geo_llm_scheduler.experiments.stage0b_inputs import CASE_FILES
from geo_llm_scheduler.moead.core import neighborhoods


def test_catalog_and_frozen_matrix():
    assert STAGE0B_TEMPLATES["M1"] == outer.TRACK1_TEMPLATES["P2"]
    assert [destroy_count("M5", n) for n in (50, 100, 200)] == [4, 4, 8]
    assert len(CASE_FILES) == 24
    assert not (CASE_FILES.keys() & set(outer.STAGE0A_LABELING_INSTANCES))
    assert not (CASE_FILES.keys() & set(outer.STAGE0A_DIAGNOSTIC_INSTANCES))
    prefix, probe = matrix("prefix"), matrix("probe")
    assert (len(prefix), len(probe)) == (48, 768)
    assert len({t.key for t in probe}) == 768
    assert all(_cost(a) >= _cost(b) for a, b in zip(probe, probe[1:]))
    assert sum(map(_cost, prefix + probe)) / 3600 == pytest.approx(179.9466666667)
    with pytest.raises(ValueError, match="valid Track I"):
        outer.ScriptedSwitchPolicy(("M0",))


def test_static_anchor_equals_opt_in_fake_clock(monkeypatch):
    problem = panel()
    clock = EventCostClock()
    bridge = _install_event_cost_gateway(monkeypatch, clock)
    a, b = {}, {}
    native = outer.run_stage0a_arm(
        problem,
        "S0-P0-LS1",
        19,
        12,
        CAL,
        a,
        clock=clock,
        policy_override=outer.StaticTemplatePolicy("P2"),
    )
    bridge[0] = EventCostClock()
    active = outer.run_stage0a_arm(
        problem,
        "S0-P0-LS1",
        19,
        12,
        CAL,
        b,
        clock=bridge[0],
        probe=True,
        policy_override=outer.ScriptedSwitchPolicy(("M1",), probe=True),
    )
    assert _pop_signature(native.population) == _pop_signature(active.population)
    assert _archive_signature(native.archive.members) == _archive_signature(active.archive.members)
    assert native.gateway.counts == active.gateway.counts
    assert a["final_rng_sha256"] == b["final_rng_sha256"]


def test_legal_slot_updates_all_consumers(monkeypatch):
    clock = EventCostClock()
    _install_event_cost_gateway(monkeypatch, clock)
    controllers, observed = [], []
    witness = {}
    native = outer.DynamicConfigController.make_offspring_factory

    def instrument(controller):
        build = native(controller)

        def factory(pop, birth, neighbors, cfg, gateway, streams, **kw):
            assert neighbors is controller.search.neighbors[birth]
            witness["ordinary"] = witness.get("ordinary", 0) + 1
            return build(pop, birth, neighbors, cfg, gateway, streams, **kw)

        return factory

    monkeypatch.setattr(outer.DynamicConfigController, "make_offspring_factory", instrument)

    def observe(event, data):
        controller = controllers[0]
        search = controller.search
        spec = STAGE0B_TEMPLATES[controller.active.template_id]
        if event == "before_replacement":
            assert set(data["neighbors"]) == set(search.neighbors[data["subproblem"]])
            assert search.neighbors is controller.current_neighborhoods()
            assert search.neighbors == neighborhoods(search.lambdas, spec.neighborhood)
            assert search.engine_config.replacement_cap == spec.replacement_cap
            assert controller.current_replacement_cap() == spec.replacement_cap
            assert (search.config.budget, search.config.trajectory_steps) == (
                spec.ls_width,
                spec.ls_depth,
            )
            assert search.guided.options.destroy_count == destroy_count(
                controller.active.template_id, len(panel().jobs)
            )
            observed.append(controller.active.template_id)

    outer.run_stage0a_arm(
        panel(),
        "S0-P0-LS1",
        19,
        12,
        CAL,
        {},
        clock=clock,
        probe=True,
        policy_override=outer.ScriptedSwitchPolicy(
            ("M2", "M1", "M5", "M7", "M0"), tau_min=0.15, probe=True
        ),
        controller_sink=controllers.append,
        observer=observe,
    )
    assert list(dict.fromkeys(observed)) == ["M2", "M1", "M5", "M7", "M0"]
    assert witness["ordinary"]
    controller = controllers[0]
    guided = controller.search.guided
    rates, t0, gain_probe = guided.rates, guided.t0, guided.gain_probe
    controller.probe_jobs = 200
    controller.commit_snapshot("M5", 0, "test")
    assert guided.options.destroy_count == 8
    assert guided.rates is rates and guided.t0 == t0 and guided.gain_probe is gain_probe


def test_prefix_renewal_and_eight_paired_suffixes(monkeypatch, tmp_path):
    clock = EventCostClock()
    bridge = _install_event_cost_gateway(monkeypatch, clock)
    original_save = outer.save_stage0a_checkpoint

    def delayed(path, state, controller, fraction):
        bridge[0].advance(4)
        return original_save(path, state, controller, fraction)

    monkeypatch.setattr(outer, "save_stage0a_checkpoint", delayed)
    evidence = {}
    base = outer.run_stage0a_arm(
        panel(),
        "S0-P0-LS1",
        19,
        24,
        CAL,
        evidence,
        clock=clock,
        probe=True,
        policy_override=outer.ScriptedSwitchPolicy(("M1",), probe=True),
        checkpoint_dir=tmp_path,
        checkpoint_fractions=(0.20, 0.68),
        stop_at_last_checkpoint=True,
    )
    assert base.termination_reason == "checkpoint_boundary"
    assert evidence["timing"]["checkpoint_io_clock_seconds"] == 8
    paths = [Path(s) for s in evidence["outer_controller"]["checkpoints"].values()]
    paths.sort(key=lambda p: p.name)
    first, late = [outer.load_stage0a_checkpoint(p) for p in paths]
    assert first["engine"]["elapsed"] >= 4.8 and late["engine"]["elapsed"] >= 16.32
    assert late["engine"]["elapsed"] == base.elapsed
    assert first["probe"]["marks"]["20"]["metrics"]["exact"] > 0
    with pytest.raises(ValueError, match="catalogue"):
        outer.resume_stage0a_from_checkpoint(panel(), paths[0], CAL, {})
    bridge[0] = EventCostClock()
    resumed = outer.resume_stage0a_from_checkpoint(
        panel(),
        paths[0],
        CAL,
        {},
        clock=bridge[0],
        probe=True,
        save_future_checkpoints=True,
        checkpoint_dir_override=tmp_path / "renewed",
        stop_at_last_checkpoint=True,
    )
    assert _pop_signature(resumed.population) == _pop_signature(base.population)
    assert _archive_signature(resumed.archive.members) == _archive_signature(base.archive.members)
    # A short synthetic budget permits eight full fake-clock suffixes in a few seconds.
    for arm in STAGE0B_TEMPLATES:
        bridge[0] = EventCostClock()
        ev = {}
        result = outer.resume_stage0a_from_checkpoint(
            panel(),
            paths[1],
            CAL,
            ev,
            clock=bridge[0],
            probe=True,
            suffix_replicate_seed=817,
            report_metric=_panel_report_metric(),
            policy_override=outer.ScriptedSwitchPolicy((arm, "M1"), tau_min=0.18 * 24, probe=True),
        )
        windows = ev["outer_controller"]["windows"]
        (window,) = [w for w in windows if w["reason"] == "dwell_switch"]
        assert window["template_id"] == arm
        assert window["duration"] >= 0.18 * 24 and window["slots"] > 0
        assert window["end_elapsed"] < 0.95 * 24
        assert ev["outer_controller"]["active_snapshot"]["template_id"] == "M1"
        assert any(w["reason"] == "terminal_handoff" for w in windows)
        assert result.termination_reason == "time_budget"
        assert ev["suffix_replicate_seed"] == 817
        assert ev["probe_end_front"]


def _synthetic():
    return [
        {
            "instance": i,
            "seed": seed,
            "pct": pct,
            "arm": arm,
            "state": {
                "progress": pct / 100,
                "stagnation": float(seed % 2),
                "gap": 0.1,
                "tou_fraction": 0.6,
                "admission_rate": 0.2,
            },
            "external_scale": 1.0,
            "suffix_seed": (i, seed, pct),
            "checkpoint_sha256": str((i, seed, pct)),
            "normalized_score": 1 + (0.03 if (pct, arm) in ((20, "M2"), (68, "M7")) else 0),
            "window_score": 1.0,
        }
        for i in CASE_FILES
        for seed in SEEDS
        for pct in (20, 68)
        for arm in STAGE0B_TEMPLATES
    ]


def test_lofo_phase_and_oracle_arithmetic():
    rows = _synthetic()
    report = analyze_probes(rows)
    assert report["gates"] == {"complete": True, "phase": True, "oracle": True, "state": False}
    assert report["oracle"]["mean"] == pytest.approx(0.015)
    assert np.allclose(report["interaction"], 0.06)
    assert report["sign_p"] == pytest.approx(1 / 2**24)
    assert report["family_flip_p"] == pytest.approx(1 / 2**8)
    rows[0]["suffix_seed"] = -1
    with pytest.raises(ValueError, match="Unpaired"):
        analyze_probes(rows)
