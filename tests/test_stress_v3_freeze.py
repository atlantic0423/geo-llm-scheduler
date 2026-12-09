"""Physical and provenance regression tests using fixtures outside the frozen Blind set."""

import json
from pathlib import Path

import pytest

from geo_llm_scheduler.experiments.stress_v2.dev import build
from geo_llm_scheduler.experiments.stress_v2.ledger import W
from geo_llm_scheduler.experiments.stress_v3 import blind, paired, trace
from geo_llm_scheduler.experiments.stress_v3.freeze import initialization, replay_panel


def test_child_stream_identity_and_failed_attempt_is_permanent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(blind, "_protect", lambda value, **kw: value)
    commit = blind.commit_seed(tmp_path, "fixture")
    assert commit["count"] == 90
    assert len({blind.derive(b"test", 1, k) for k in blind.STREAMS}) == 4
    assert blind.derive(b"test", 1, "tasks") == blind.derive(b"test", 1, "tasks")
    with pytest.raises(FileExistsError):
        blind.commit_seed(tmp_path, "fixture")

    def fail(*args: object) -> None:
        raise ValueError("simulated synthetic audit failure")

    monkeypatch.setattr(blind, "_grid", fail)
    result = blind.generate(tmp_path, set())
    assert result["status"] == "FAIL" and result["error_count"] == 1
    assert "simulated synthetic audit failure" not in (tmp_path / "blind_status.json").read_text()
    assert (tmp_path / "blind_90_sealed" / "proofs.zip.dpapi").is_file()
    with pytest.raises(FileExistsError):
        blind.generate(tmp_path, set())


def test_orthogonal_stage2_stream_defaults_are_explicit() -> None:
    for family in (2, 9, 10):
        default, _, params = build(family, 50)
        assert default == build(family, 50, task_seed=params["seed"])[0]
        assert default != build(family, 50, arrival_seed=22)[0]


def test_safe_initialization_scope(tmp_path: Path) -> None:
    with pytest.raises(AssertionError):
        initialization(tmp_path, [tmp_path / "blind_90" / "opaque.json"], 1)


def test_pairs_and_machine_diffs(tmp_path: Path) -> None:
    panel, targets = replay_panel(tmp_path, paired.generate, "paired_diff_audit.json")
    audits = json.loads((tmp_path / "paired_diff_audit.json").read_bytes())
    assert panel["count"] == 36 and len(audits) == 18 and len(targets) == 12
    assert all(r["baseline_G4"]["status"] == "PASS" and r["changes"] for r in audits)
    assert all(r["eligibility_changes"] for r in audits if r["id"].startswith(("P01", "P07")))
    assert paired.compare({"a": [1, 2]}, {"a": [1, 3]}) == [{"path": ["a", "1"], "A": 2, "B": 3}]


def test_trace_apportionment_preserves_empty_bins_and_limits() -> None:
    for n in (3, 10, 20):
        q = trace.apportion([1, 0, 19, 4], n)
        assert sum(q) == n and q[:2] == [1, 0] and 1 <= q[3] <= 4
    cfg = {**trace.DEPLOY, "vP": 1000, "vD": 100}
    rows = [(i, "fixture", float(i * 100), 1000 + i, 50 + i) for i in range(20)]
    p, meta = trace._problem(rows, 0, 12, cfg)
    assert len(p.jobs) == 12 and len(meta["bucket_counts"]) == 8
    for job, group in zip(p.jobs, meta["groups"], strict=True):
        assert job.release == group["release_s"]
        assert job.prefill.duration == cfg["prefill_overhead_s"] + group["input_tokens"] / cfg["vP"]
        assert any(row[-1] == 0 for row in group["members"])
        assert all(0 <= row[-1] < W for row in group["members"])
