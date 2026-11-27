"""Campaign dependency, corruption, paired suffix and resource boundary tests."""

from __future__ import annotations

import pickle
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_component_search_v4 import CAL, panel
from test_stage0a_outer_config import EventCostClock, _install_event_cost_gateway

from geo_llm_scheduler.experiments import stage0_campaign as c
from geo_llm_scheduler.experiments import stage0a_outer_config as o
from geo_llm_scheduler.experiments.irace_target import metric_spec, score_front
from geo_llm_scheduler.io.loaders import save_instance


def _cases(root, mp):
    for i in c.IDS:
        n = int(i.split("_")[1][1:])
        base = panel()
        p = replace(base, jobs=tuple(replace(base.jobs[j % 6], name=str(j)) for j in range(n)))
        d = root / i
        d.mkdir(parents=True)
        save_instance(p, d / "instance.json")
        c.atomic_json(d / "calibration.json", CAL)
        c.atomic_json(
            d / "reference.json",
            {"archive": [{"evaluation": {"flow": 1, "tou": 1, "demand": [0]}}]},
        )
        metric = metric_spec([(1, 1), (3, 3)], {"sha256": c._hash(d / "reference.json")})
        c.atomic_json(d / "metric.json", metric)
        header = {
            "instance_id": i,
            "purpose": "formal",
            "split": "configuration",
            "seconds": o.STAGE0A_BUDGETS[n],
        }
        for name in ("instance", "metric", "calibration"):
            header[name] = {"path": name + ".json", "sha256": c._hash(d / (name + ".json"))}
        c.atomic_json(d / "case.json", header)
        mp.setitem(c.CASE_SHA256, i, c._hash(d / "case.json"))


def test_campaign_all_phases_and_corruption(tmp_path, monkeypatch):
    root, dest = tmp_path / "cases", tmp_path / "runs"
    _cases(root, monkeypatch)
    monkeypatch.setattr(c, "_source", lambda: "fixture")
    monkeypatch.setattr(c, "_capacity", lambda n: 1)
    monkeypatch.setattr(c, "_test_subset", lambda: None)
    monkeypatch.setattr(c, "_probe", lambda root, i: c._hash(root / i / "instance.json"))
    matrix = c.prepare(root, dest)["matrix"]
    assert {p: len(v) for p, v in matrix.items()} == dict(
        label=54, diag=60, replay=6, same_stream=48, independent_suffix=72
    )
    c.preflight(root, dest, 1)
    for phase, items in c._matrix().items():
        left, right = (set(c._shard(items, s)) for s in ("1/2", "2/2"))
        assert not left & right and left | right == set(items)
    _, seal = c._identity(dest)

    def solve(root, dest, t, stage, seal):
        problem, cal, metric, scale = c._case(root, t.instance)
        front = [(1.0, 1.0)]
        checkpoint_names = {}
        if t.arm == "S0-P0-LS1":
            for pct in (30, 65):
                name = f"test_{t.instance}_seed{t.seed}_pct{pct}.pkl"
                config = o.TRACK1_TEMPLATES["P0"].engine_config(
                    t.seed, o.STAGE0A_BUDGETS[int(t.instance.split("_")[1][1:])]
                )
                identity = {
                    "instance_id": t.instance,
                    "seed": t.seed,
                    "config_sha256": o.config_sha256(config),
                    "problem_sha256": o.problem_sha256(problem),
                    "calibration_sha256": o.calibration_sha256(cal),
                }
                data = {
                    "schema_version": o.CHECKPOINT_SCHEMA_VERSION,
                    "fraction": pct / 100,
                    "engine": {"elapsed": config.seconds * pct / 100},
                    "identity": identity,
                    "base_config": config,
                    "seed": t.seed,
                    "outer_controller": {
                        "active": o.ActiveSnapshot.from_components(
                            0, "P0", o.TRACK1_TEMPLATES["P0"]
                        )
                    },
                }
                path = stage / name
                path.write_bytes(pickle.dumps(data))
                c.atomic_json(path.with_suffix(".sha256.json"), {"sha256": c._hash(path)})
                checkpoint_names[str(pct)] = name
        gain = (1 if t.pct == 30 else -1) * 0.1 if t.arm == "P1" and t.pct else 0
        hv = -score_front(front, metric) + gain
        return {
            **asdict(t),
            "instance_id": t.instance,
            "front": front,
            "external_hv": hv,
            "normalized_score": hv / scale,
            "external_scale": scale,
            "case_sha256": c.CASE_SHA256[t.instance],
            "seconds": o.STAGE0A_BUDGETS[int(t.instance.split("_")[1][1:])],
            "h_start": 1.0,
            "ls_s1_audit": {
                "is_pure_uniform_ls_s1": True,
                "q_select_count": 0,
                "q_pending_updates": 0,
                "selector": "uniform",
                "operators": o.LS_S1_OPERATORS,
                "streams_checked": True,
                "uniform_select_count": 1,
                "executed_steps": 1,
            },
            "chosen": t.arm if t.phase == "label" else "P0",
            "decisions": [1.2],
            "checkpoints": checkpoint_names,
            "suffix_seed": 123 if t.phase == "independent_suffix" else None,
            "predecision_state": [1, 2, 3],
        }

    monkeypatch.setattr(c, "_solve", solve)
    with pytest.raises(FileNotFoundError):
        c.run_phase(root, dest, "diag", "1/1", 1)
    first = c._matrix()["label"][0]

    def crash(*args):
        raise RuntimeError("power loss")

    with monkeypatch.context() as m:
        m.setattr(c, "_solve", crash)
        with pytest.raises(RuntimeError, match="power loss"):
            c._execute(root, dest, first, seal)
    for shard in ("1/2", "2/2"):
        c.run_phase(root, dest, "label", shard, 1)
    manifest = c._dir(dest, first) / "complete.json"
    mtime = manifest.stat().st_mtime_ns
    c._execute(root, dest, first, seal)
    assert manifest.stat().st_mtime_ns == mtime
    report = c.analyze(root, dest, "label")
    assert (
        report["record_count"] == 54
        and report["floor_provenance"]["count"] == 18
        and len(report["label_baselines"]) == 18
    )
    records = c._all(dest, "label", seal)
    for patch in (
        {"h_start": 9},
        {"seed": 0},
        {"normalized_score": 99},
        {"chosen": "wrong"},
        {"ls_s1_audit": {}},
        {"arm": "P1"},
        {"instance_id": o.STAGE0A_DIAGNOSTIC_INSTANCES[0]},
    ):
        with pytest.raises(ValueError):
            o.Stage0AInstanceSelector.fit_formal_stage0a_records(
                [{**records[0], **patch}, *records[1:]], root
            )
    c.run_phase(root, dest, "diag", "1/1", 1)
    result = c.analyze(root, dest, "diag")
    assert (
        result["channel"] == "C"
        and result["balanced_mean"] == 0
        and result["bandit_ms"]["p95"] == 1.2
    )
    with pytest.raises(FileNotFoundError):
        c.run_phase(root, dest, "same_stream", "1/1", 1)
    for phase in ("replay", *c.MODES):
        c.run_phase(root, dest, phase, "1/1", 1)
        if phase in c.MODES:
            out = c.analyze(root, dest, phase)
            assert (
                len(out["effects"]) == len(matrix[phase]) and out["stable_fixed_arm_all_instances"]
            )
            assert not out["activate_stage1a"]
            assert next(
                r["D"] for r in out["effects"] if r["arm"] == "P1" and r["pct"] == 30
            ) == pytest.approx(0.1 / 1.21)
    assert c.status(dest)["diag"]["complete"] == 60 and c.pack_manifest(dest)["files"]
    snap = o.verify_stage0a_p0_checkpoints(dest / "runs" / "diag")[0]
    snap.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA256"):
        o.verify_stage0a_p0_checkpoints(dest / "runs" / "diag")
    with pytest.raises(ValueError, match="checksum"):
        c.analyze(root, dest, "diag")
    path = root / first.instance / "instance.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        c._case(root, first.instance)


@pytest.mark.parametrize("replicate", [None, 55401])
def test_sixty_second_intervention_resets_both_live_caps(tmp_path: Path, monkeypatch, replicate):
    clock = EventCostClock()
    p = panel()
    _install_event_cost_gateway(monkeypatch, clock, structural_dt=0.25, timing_dt=0.125)
    ev = {}
    o.run_stage0a_arm(
        p,
        "S0-P0-LS1",
        19,
        400,
        CAL,
        ev,
        clock=clock,
        checkpoint_dir=tmp_path,
        checkpoint_fractions=(0.3, 0.65),
    )
    for fraction in (0.3, 0.65):
        observed = []
        controllers = []

        def observer(event, data):
            if event == "offspring":
                ctrl = controllers[0]
                observed.append(
                    (
                        data["elapsed"],
                        ctrl.active.template_id,
                        ctrl.current_replacement_cap(),
                        ctrl.search.engine_config.replacement_cap,
                    )
                )

        evidence = {}
        o.resume_stage0a_from_checkpoint(
            p,
            Path(ev["outer_controller"]["checkpoints"][str(fraction)]),
            CAL,
            evidence,
            expected_fraction=fraction,
            expected_seed=19,
            clock=clock,
            policy_override=o.ScriptedSwitchPolicy(("P2", "P0"), tau_min=60),
            suffix_replicate_seed=replicate,
            controller_sink=controllers.append,
            observer=observer,
        )
        oc = evidence["outer_controller"]
        (switch,) = [w for w in oc["windows"] if w["reason"] == "dwell_switch"]
        # Commit occurs at the first legal boundary, exactly the just-finished slot's timestamp.
        times = [at for at, arm, _, _ in observed if arm == "P2"]
        assert len(times) == switch["slots"] and times[-1] == switch["end_elapsed"]
        assert times[-2] < switch["start_elapsed"] + 60 <= times[-1]
        assert {(a, x, y) for _, a, x, y in observed} == {("P2", 3, 3), ("P0", 2, 2)}
        assert [k["template_id"] for k in oc["commits"][-2:]] == ["P2", "P0"]


def test_production_solver_receipts_exact_replay_and_paired_seeds(tmp_path, monkeypatch):
    p = panel()
    problem_id = o.STAGE0A_DIAGNOSTIC_INSTANCES[0]
    metric = metric_spec([(1, 1), (1000, 10)], {"test": "clock"})
    monkeypatch.setattr(c, "_case", lambda root, i: (p, CAL, metric, 2.0))
    monkeypatch.setattr(c, "_model", lambda dest, seal: (None, {"s_floor": 0.1}))
    c.atomic_json(tmp_path / "fit" / "complete.json", {})
    monkeypatch.setitem(o.STAGE0A_BUDGETS, len(p.jobs), 400.0)
    clock = EventCostClock()
    _install_event_cost_gateway(monkeypatch, clock, structural_dt=0.25, timing_dt=0.125)
    real = o.run_stage0a_arm
    restore = o.resume_stage0a_from_checkpoint
    monkeypatch.setattr(o, "run_stage0a_arm", lambda *a, **kw: real(*a, **kw, clock=clock))
    monkeypatch.setattr(
        o, "resume_stage0a_from_checkpoint", lambda *a, **kw: restore(*a, **kw, clock=clock)
    )
    t = c.Task("diag", problem_id, 32001, "S0-P0-LS1")
    c._execute(tmp_path, tmp_path, t, "micro")
    parent = c._receipt(tmp_path, t, "micro")
    assert parent["termination"] == "time_budget" and len(parent["checkpoints"]) == 2
    solutions = c._read(c._dir(tmp_path, t) / "solutions.json")
    assert len(solutions["population"]) == 100 and solutions["archive"]
    for phase, arms in (
        ("replay", ["P0"]),
        ("same_stream", ["P1"]),
        ("independent_suffix", ["P0", "P1", "P2"]),
    ):
        suffix_seeds = []
        for a in arms:
            task = c.Task(phase, problem_id, t.seed, a, 30)
            c._execute(tmp_path, tmp_path, task, "micro")
            row = c._receipt(tmp_path, task, "micro")
            suffix_seeds.append(row["suffix_seed"])
            if phase == "replay":
                assert row["logical_signature"] == parent["logical_signature"]
            else:
                assert (
                    len(row["predecision_state"]) == 3 and row["commits"][-1]["template_id"] == "P0"
                )
        assert len(set(suffix_seeds)) == 1 and (suffix_seeds[0] is None) == (
            phase != "independent_suffix"
        )
    changed = dict(parent, logical_signature="changed")
    original = c._receipt
    monkeypatch.setattr(
        c, "_receipt", lambda d, t, s: changed if t.phase == "diag" else original(d, t, s)
    )
    with pytest.raises(ValueError, match="same_stream blocked"):
        c._execute(tmp_path, tmp_path, c.Task("replay", problem_id, t.seed, "P0", 65), "micro")
