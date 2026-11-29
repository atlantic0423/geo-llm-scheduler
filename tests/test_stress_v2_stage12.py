"""Stage 1/2 contract, physical-certificate and delivery regressions."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from geo_llm_scheduler.experiments.stress_v2.anti_toy import check_grid, inspect_input
from geo_llm_scheduler.experiments.stress_v2.audit import exclusion, features, mechanism
from geo_llm_scheduler.experiments.stress_v2.contracts import contracts
from geo_llm_scheduler.experiments.stress_v2.delivery import generate, summarize
from geo_llm_scheduler.experiments.stress_v2.dev import CAPS, REGIONS, build
from geo_llm_scheduler.experiments.stress_v2.initialization import ARMS, _one
from geo_llm_scheduler.experiments.stress_v2.ledger import digest, witness
from geo_llm_scheduler.experiments.stress_v2.moves import reconcile
from geo_llm_scheduler.io.loaders import save_instance


def test_contracts(tmp_path: Path) -> None:
    checks = contracts(tmp_path)
    assert len(checks) == 28
    assert all(x["status"] == "PASS" for x in checks.values())
    assert checks["K1_3"]["input_error"] and checks["K1_4"]["genotype_error"]
    assert checks["K2_4"]["outside"]["expected"] is False
    assert checks["K2_4"]["adjacent"]["expected"] is True
    assert tuple(checks["K3_3"]["exact_peaks"]) == (0, 1)
    assert tuple(checks["K3_3"]["a8_original_peaks"]) == (0,)
    assert checks["K4_3"]["ledger"]["windows"][1][-1] == pytest.approx(0.5 / 900)
    assert "Tariff" in checks["K5_4"]["exact_error"]
    updated = checks["K6_4"]["updated"]
    assert updated["before"]["regional_tou"][2] < updated["after"]["regional_tou"][2]
    for key, expected in [("K7_1", (6.1, 4.2, 4.2, 2.1)), ("K7_2", (6.1, 7.1, 7.1, 5))]:
        assert [x["bill"] for x in checks[key]["all_signatures"]] == pytest.approx(expected)
        assert [x["flow_lb"] / 900 for x in checks[key]["attained_lower_bounds"]] == [8, 9, 11, 12]


@pytest.mark.parametrize("family", range(1, 11))
@pytest.mark.parametrize("size", [50, 100, 200])
def test_dev_grid(family: int, size: int) -> None:
    p, plans, params = build(family, size)
    assert (p, plans, params) == build(family, size)
    assert len(p.jobs) == size and len(p.regions) == REGIONS[family - 1][(50, 100, 200).index(size)]
    assert all(reg.demand_rate > 0 for reg in p.regions)
    assert p.power_model.legacy
    assert len({(m.vram, m.idle_kw, m.active_kw) for m in p.instances}) == 1
    books = {name: witness(p, g, s) for name, (g, s) in plans.items()}
    audit = features(p, params, next(iter(books.values())))
    assert all(x <= cap for x, cap in zip(audit["limits_actual"], CAPS, strict=True))
    assert audit["total_scores"] <= 40 * size
    assert int(audit["reachable_style0_os_lower_bound"]) >= 140
    proof = mechanism(family, p, books)
    a, b = list(plans)[:2]
    assert max(reconcile(p, *plans[a], *plans[b])["max_abs_errors"].values()) < 1e-8
    if family in (3, 4):
        assert (proof["fixed_decode_right_shift_s"] > 0) == (family == 3)
    if family in (9, 10):
        assert min(proof["valley_conflict"][k] for k in ("tou_saving", "extra_demand")) > 0
    row = inspect_input(p, params, books[a], proof)
    assert row["status"] == "PASS"
    if family == 9:
        bounds = [r["weighted_migration_interval"] for r in proof["rows"]]
        assert bounds[0][1] < bounds[1][0] <= bounds[1][1] < bounds[2][0]
        assert min(proof["signature_distances"]) >= 0.25
        bad = {**books, "joint": {**books["joint"], "flow": 1e8, "bill": 1e8}}
        with pytest.raises(AssertionError):
            exclusion(9, p, bad)
    if family == 10:
        assert {row["job"] for row in proof["rows"]} == set(range(size))
        assert all(row["bill_margin"] > 0 and row["flow_margin"] >= 0 for row in proof["rows"])
        assert proof["joint_bill_gain"] > 0
        assert len(proof["compact_joint_jobs"]) == 12
        assert proof["compact_joint_bill_gain"] > 0
        assert proof["max_single_q"] < proof["uniform_D"] < proof["block_sum_q"]
        assert proof["legal_moves"] == size * (size // 50) ** 2


@pytest.mark.parametrize("arm", ARMS)
def test_real_init_and_single_delta(arm: str, tmp_path: Path) -> None:
    directory = tmp_path / "dev_30"
    directory.mkdir()
    p, _, _ = build(9, 50)
    save_instance(p, directory / "F09_50.json")
    row = _one(tmp_path, "F09_50", arm, 29101)
    assert row["status"] == "PASS" and row["checked_schedules"] >= 1
    assert row["unique"] <= row["native_unique"] <= row["original"]
    assert max(row["single_step_errors"].values()) < 1e-8


def test_delivery_detects_missing_runs_and_changed_input(tmp_path: Path) -> None:
    m = generate(tmp_path)
    assert len(m["inputs"]) == 58 and len(m["dev"]) == 30
    assert {p: digest(tmp_path / p) for p in m["inputs"]} == m["inputs"]
    assert len(json.loads((tmp_path / "contract_28/receipts/verification.json").read_bytes())) == 28
    report = summarize(tmp_path)
    assert report["G3"]["status"] == "FAIL"
    assert len(report["G3"]["failed_or_stale"]) == 900
    (tmp_path / m["dev"][0]["path"]).write_text("{}", encoding="utf8")
    with pytest.raises(AssertionError):
        summarize(tmp_path)


def test_anti_toy_rejects_tariff_and_scale_regression(tmp_path: Path) -> None:
    p, plans, params = build(5, 50)
    g, s = next(iter(plans.values()))
    book = witness(p, g, s)
    flat = replace(
        p,
        regions=tuple(
            replace(r, tariffs=tuple(replace(t, price=1) for t in r.tariffs)) for r in p.regions
        ),
    )
    assert not inspect_input(flat, params, book, {})["checks"]["tou"]
    manifest = generate(tmp_path)
    rows = [d["anti_toy"].copy() for d in manifest["dev"]]
    assert check_grid(rows)["status"] == "PASS"
    rows[2]["M"] = rows[1]["M"]
    assert check_grid(rows)["status"] == "FAIL"
    rows[2]["M"] += 1
    rows[2]["median_work"] /= 4
    assert check_grid(rows)["status"] == "FAIL"
    signed = tmp_path / "contract_28/K1_1.json"
    signed.write_bytes(signed.read_bytes() + b" ")
    with pytest.raises(AssertionError, match="Stage 1"):
        generate(tmp_path)
