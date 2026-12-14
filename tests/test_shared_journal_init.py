from pathlib import Path

import pytest
from test_ejor_tevc_baselines_2026 import public_root  # noqa: F401

from geo_llm_scheduler.experiments.component_random import arm_config, charged_initializer
from geo_llm_scheduler.utils.rng import RNGManager
from research.baselines2026._baseline_common import ExactRun, GuardedKeys
from research.baselines2026.campaign import (
    NEW_BASELINE_ARMS,
    _load_public,
    _manifest,
    _shared,
    run_baseline,
)


@pytest.fixture(scope="module")
def shared_case(public_root: Path):  # noqa: F811
    root = public_root
    p = _load_public(root, "dev_30", "F01_50", _manifest(root)["dev_30/F01_50.json"])
    cfg = arm_config("EXT_MOEAD", 29301, 600)
    evidence: dict = {}
    ref = ExactRun(p, 29301, 600, None)
    members = charged_initializer(p, cfg, "EXT_MOEAD", evidence)(ref.gateway, RNGManager(29301))
    return p, members, evidence["initial_population_sha256"]


def test_population_reference_and_key_roundtrip(shared_case):
    p, expected, digest = shared_case
    run = ExactRun(p, 29301, 600, None)
    _shared(run, 29301, digest)
    assert run.initial == expected
    keys = GuardedKeys(run, 29301)
    for item in keys._initial_keys(100):
        actual = keys.evaluate(item.genes).candidate
        assert (actual.genotype, actual.schedule, actual.evaluation) == (
            item.candidate.genotype,
            item.candidate.schedule,
            item.candidate.evaluation,
        )
    with pytest.raises(ValueError, match="fingerprint"):
        _shared(ExactRun(p, 29302, 600, None), 29302, digest)


@pytest.mark.parametrize("arm", NEW_BASELINE_ARMS)
def test_charged_shared_population(shared_case, arm: str, tmp_path: Path):
    p, _, digest = shared_case
    ledger, front = run_baseline(
        p, arm, 29301, 600, initial_hash=digest, max_steps=1, progress=tmp_path / "progress.json"
    )
    assert ledger["initialization_sha256"] == digest
    assert ledger["counts"]["exact:pure_random_initialization"] == 100
    assert ledger["raw_exact"] > 100 and ledger["seconds"]["init"] > 0
    assert ledger["raw_processed"] == 1 and front and (tmp_path / "progress.json").exists()
