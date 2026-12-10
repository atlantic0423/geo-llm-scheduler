"""Provisional default algorithm: GS4 + I05(gshare) + N7-isolated MOEAD-B-DIFF x N-PGLS + ShadowPulse/1B-LP."""

from __future__ import annotations

import json
import math
from pathlib import Path

from geo_llm_scheduler.experiments import s4_ablation, trans_runner
from geo_llm_scheduler.io.loaders import load_instance

LEGACY_DEFAULT_ALGORITHM = "GS4_GUIDED_RAND_SWITCH_D4"
LEGACY_DEFAULT_PROFILE = "working-default/v1"
PREVIOUS_DEFAULT_ALGORITHM = "GS4_I05_shadow_lp"
PREVIOUS_DEFAULT_PROFILE = "working-default/v2"
DEFAULT_ALGORITHM = "NPGLS_B11_NOVEL_PHYS_LP"
DEFAULT_PROFILE = "working-default/v3"


def run_default(
    instance: str | Path,
    output: str | Path,
    *,
    calibration: dict | None = None,
    seed: int = 1,
    seconds: float | None = None,
    algorithm: str = DEFAULT_ALGORITHM,
) -> dict:
    """Run BILL4 + MOEA/D + GS4/I05 + N7 MOEAD-B-DIFF x N-PGLS + ShadowPulse/1B-LP.

    The provisional default removes Q-learning and requires no S4 calibration.
    Historical ``working-default/v2`` and ``working-default/v1`` still require an
    explicit frozen S4 calibration record. Inclusive budgets are 600/1200/2400
    seconds for 50/100/200 Jobs; other sizes require an explicit budget.
    """
    if algorithm != DEFAULT_ALGORITHM and (
        not isinstance(calibration, dict) or not {"rho", "h", "w_cutoff"} <= calibration.keys()
    ):
        raise ValueError("Supply an explicit frozen S4 calibration record")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if seconds is None:
        size = len(load_instance(instance).jobs)
        if size not in s4_ablation.BUDGETS:
            raise ValueError("No default budget for this instance size; supply seconds explicitly")
        seconds = s4_ablation.BUDGETS[size]
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Finite positive budget required")
    return trans_runner.run_case(
        algorithm,
        Path(instance),
        Path(output),
        seed=seed,
        seconds=seconds,
        calibration=None if algorithm == DEFAULT_ALGORITHM else calibration,
    )


def run_default_config(data: dict, **overrides: object) -> dict:
    """Resolve a default-profile mapping and CLI overrides, then run the selected method.

    Supports ``working-default/v3`` (``NPGLS_B11_NOVEL_PHYS_LP``, no Q-learning),
    historical ``working-default/v2`` (``GS4_I05_shadow_lp``), and historical
    ``working-default/v1`` (``GS4_GUIDED_RAND_SWITCH_D4``).
    Calibration is optional for ``working-default/v3`` and required for v1/v2.
    """
    fields = {"profile", "instance", "output", "calibration", "calibration_key", "seed", "seconds"}
    unknown = (data.keys() | overrides.keys()) - fields
    profile = data.get("profile")
    profile_algorithms = {
        DEFAULT_PROFILE: DEFAULT_ALGORITHM,
        PREVIOUS_DEFAULT_PROFILE: PREVIOUS_DEFAULT_ALGORITHM,
        LEGACY_DEFAULT_PROFILE: LEGACY_DEFAULT_ALGORITHM,
    }
    if unknown or profile not in profile_algorithms:
        raise ValueError(f"Invalid default profile or unknown fields: {sorted(unknown)}")
    values = {**data, **{key: value for key, value in overrides.items() if value is not None}}
    required = (
        ("instance", "output")
        if profile == DEFAULT_PROFILE
        else ("instance", "output", "calibration")
    )
    for key in required:
        if not isinstance(values.get(key), (str, Path)) or not str(values[key]).strip():
            raise ValueError(f"Default algorithm requires {key}")
    calibration: dict | None = None
    cal_path = values.get("calibration")
    if isinstance(cal_path, (str, Path)) and str(cal_path).strip():
        loaded = json.loads(Path(cal_path).read_text(encoding="utf-8"))
        calibration = (
            loaded[values["calibration_key"]]
            if values.get("calibration_key") is not None
            else loaded
        )
    elif values.get("calibration_key") is not None:
        raise ValueError("calibration_key requires calibration")
    return run_default(
        values["instance"],
        values["output"],
        calibration=calibration,
        seed=values.get("seed", 1),
        seconds=values.get("seconds"),
        algorithm=profile_algorithms[str(profile)],
    )
