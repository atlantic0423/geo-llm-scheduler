"""Stage 0A outer-configuration infrastructure, bandit/AS baselines and 0B checkpoints.

Implements the frozen ``v2.1`` Stage 0A contract without altering the adopted
``B2+P1+N7+GS4`` default entry point:

- Unified :class:`PausableClock` shared across engine, local search and guided
  variation so checkpoint serialization / I/O pauses never reduce solver time.
- Strict separation of online initialization-only normalized frame (``online_frame``)
  from candidate-independent frozen reporting metrics (:func:`irace_target.score_front`).
- Separated telemetry latency buckets (idle poll vs real window decision/commit vs
  terminal handoff vs total telemetry), with empty decision counts explicitly marked
  ``status="uncovered"`` and ``S0-AS-LS1`` inference charged into inclusive budget.
- Genuine uniform 7-action ``LS-S1`` constructed from pure ``LSV2Search`` in
  :mod:`s4_ablation` with real runtime :attr:`LSV2Search.uniform_select_count` checks.
- Checkpoint identity verification (problem/calibration SHA256), clean 0B branch window
  sealing, independent suffix replicates deriving all future solver RNG streams,
  unique run checkpoint filenames, and seamless ``30% -> 65%`` continuation.
- Exact terminal-entry handoff hook (:meth:`DynamicConfigController.on_terminal_enter`)
  sealing main-phase HV and Bandit credit before the first terminal candidate evaluates.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any, Literal

import numpy as np

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.engine.run import RunResult, run
from geo_llm_scheduler.experiments import s4_ablation, s4_decouple, s4_moead
from geo_llm_scheduler.experiments.component_search_v4 import (
    BASE as V4_BASE,
)
from geo_llm_scheduler.experiments.component_search_v4 import (
    SLOTS as V4_SLOTS,
)
from geo_llm_scheduler.experiments.component_search_v4 import (
    Components,
)
from geo_llm_scheduler.experiments.component_search_v4 import (
    initializer as v4_initializer,
)
from geo_llm_scheduler.experiments.irace_target import score_front
from geo_llm_scheduler.experiments.right_shift_policies import PolishPostprocess
from geo_llm_scheduler.experiments.rl23_support import StudyPolicy
from geo_llm_scheduler.experiments.stage0b_catalog import STAGE0B_TEMPLATES, destroy_count
from geo_llm_scheduler.experiments.stage0b_telemetry import WindowMeasurements, features
from geo_llm_scheduler.lsv2.decoder_refine import DecoderRefiner
from geo_llm_scheduler.lsv2.frontier import FrozenFrame
from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation, PathRates
from geo_llm_scheduler.lsv2.moead_search import HV_MODES, MoeadMixin, with_moead
from geo_llm_scheduler.lsv2.search import LSV2Search
from geo_llm_scheduler.moead.component_selection import (
    TerminalSelector,
    mutate_cross_region,
    order_replacements,
    select_parents,
)
from geo_llm_scheduler.moead.component_variation import cross, mutate_order, mutate_within
from geo_llm_scheduler.moead.core import NormalizationContext, maximum, neighborhoods, weights
from geo_llm_scheduler.moead.variation import reproduce
from geo_llm_scheduler.utils.rng import RNGManager

STAGE0A_ARMS = ("S0-Def", "S0-77-OldLS", "S0-P0-LS1", "S0-AS-LS1", "S0-Bandit-LS1")
TRACK1_ORDER = ("P0", "P1", "P2")
TRACK2_ORDER = ("F0", "F1", "F2", "F3")
LS_S1_OPERATORS = ("A1", "A2", "A3", "A4", "A5", "P2_FLOW", "P2_MIXED")
STAGE0A_LABEL_SEED = 31001
STAGE0A_DIAG_SEEDS = (32001, 32002)
STAGE0A_BUDGETS: dict[int, float] = {50: 600.0, 100: 1200.0, 200: 2400.0}
STAGE0A_NON_INFERIORITY_EPS = 0.01
CHECKPOINT_SCHEMA_VERSION = 3

_TRACK1_SHARED: dict[str, Any] = dict(
    initialization="quality_diversity_pool",
    order_mutation="block2_insert",
    within_region_mutation="single_phase",
    replacement_order="fixed",
    terminal_target_order="crowding_first",
    crossover_probability=0.7,
    mutation_probability=0.4,
    neighborhood=10,
    ls_width=6,
    ls_depth=1,
)

TRACK1_TEMPLATES: dict[str, Components] = {
    "P0": Components(
        **_TRACK1_SHARED,
        parents="incumbent_partner",
        crossover="job_linked",
        cross_region_mutation="load_proxy",
        mutation_weights=(0.2, 0.6, 0.2),
        neighbor_probability=0.9,
        replacement_cap=2,
    ),
    "P1": Components(
        **_TRACK1_SHARED,
        parents="tournament2",
        crossover="independent_masks",
        cross_region_mutation="load_proxy",
        mutation_weights=(0.2, 0.2, 0.6),
        neighbor_probability=0.7,
        replacement_cap=3,
    ),
    "P2": Components(
        **_TRACK1_SHARED,
        parents="tournament2",
        crossover="independent_masks",
        cross_region_mutation="tou_proxy",
        mutation_weights=(0.2, 0.6, 0.2),
        neighbor_probability=1.0,
        replacement_cap=3,
    ),
}

TEMPLATE_77: Components = TRACK1_TEMPLATES["P0"]

_TRACK2_SHARED: dict[str, Any] = dict(
    initialization="current_bill4",
    parents="random_pair",
    crossover="job_linked",
    order_mutation="swap",
    within_region_mutation="single_phase",
    replacement_order="random",
    terminal_target_order="flow_ascending",
    crossover_probability=0.9,
    mutation_probability=0.2,
    neighborhood=20,
    neighbor_probability=0.9,
    replacement_cap=2,
    ls_width=3,
    ls_depth=3,
)

TRACK2_TEMPLATES: dict[str, Components] = {
    "F0": Components(
        **_TRACK2_SHARED,
        cross_region_mutation="load_proxy",
        mutation_weights=(0.2, 0.6, 0.2),
    ),
    "F1": Components(
        **_TRACK2_SHARED,
        cross_region_mutation="load_proxy",
        mutation_weights=(0.2, 0.2, 0.6),
    ),
    "F2": Components(
        **_TRACK2_SHARED,
        cross_region_mutation="tou_proxy",
        mutation_weights=(0.2, 0.6, 0.2),
    ),
    "F3": Components(
        **_TRACK2_SHARED,
        cross_region_mutation="tou_proxy",
        mutation_weights=(0.2, 0.2, 0.6),
    ),
}

STAGE0A_LABELING_INSTANCES: tuple[str, ...] = (
    "mx_n050_f01_r01",
    "mx_n050_f02_r01",
    "mx_n050_f04_r03",
    "mx_n050_f05_r01",
    "mx_n050_f06_r02",
    "mx_n050_f07_r02",
    "mx_n100_f01_r01",
    "mx_n100_f02_r01",
    "mx_n100_f04_r03",
    "mx_n100_f05_r01",
    "mx_n100_f06_r02",
    "mx_n100_f07_r02",
    "mx_n200_f01_r01",
    "mx_n200_f02_r01",
    "mx_n200_f04_r03",
    "mx_n200_f05_r01",
    "mx_n200_f06_r02",
    "mx_n200_f07_r02",
)

STAGE0A_DIAGNOSTIC_INSTANCES: tuple[str, ...] = (
    "mx_n050_f09_r02",
    "mx_n050_f10_r02",
    "mx_n100_f09_r02",
    "mx_n100_f10_r02",
    "mx_n200_f09_r02",
    "mx_n200_f10_r02",
)


# ---------------- Canonical hashing & external report metrics ----------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def probe_catalog_sha256() -> str:
    """Fingerprint the frozen Stage 0B-v2 catalogue and destroy-count policy."""
    return hashlib.sha256(
        _canonical_json_bytes(
            {
                arm: (asdict(spec), [destroy_count(arm, n) for n in (50, 100, 200)])
                for arm, spec in STAGE0B_TEMPLATES.items()
            }
        )
    ).hexdigest()


def problem_sha256(problem: ProblemInstance) -> str:
    """Compute canonical SHA256 digest of a :class:`ProblemInstance`."""
    return hashlib.sha256(_canonical_json_bytes(asdict(problem))).hexdigest()


def calibration_sha256(calibration: dict[str, Any]) -> str:
    """Compute canonical SHA256 digest of a calibration mapping."""
    return hashlib.sha256(_canonical_json_bytes(calibration)).hexdigest()


def config_sha256(config: Config) -> str:
    """Compute canonical SHA256 digest of an engine :class:`Config`."""
    return hashlib.sha256(_canonical_json_bytes(asdict(config))).hexdigest()


def instance_family(instance_id: str) -> str:
    """Extract generation family token (e.g. ``f01``) from an instance identifier."""
    for token in instance_id.split("_"):
        if token.startswith("f") and len(token) == 3 and token[1:].isdigit():
            return token
    raise ValueError(f"Cannot extract family token from {instance_id!r}")


def verify_stage0a_disjointness() -> None:
    """Assert 18 labeling and 6 diagnostic sets are disjoint by ID and by family."""
    label_set = set(STAGE0A_LABELING_INSTANCES)
    diag_set = set(STAGE0A_DIAGNOSTIC_INSTANCES)
    if len(label_set) != 18 or len(diag_set) != 6:
        raise AssertionError("Locked Stage 0A instance counts changed")
    if label_set & diag_set:
        raise AssertionError("Labeling and diagnostic instances overlap")
    label_families = {instance_family(x) for x in STAGE0A_LABELING_INSTANCES}
    diag_families = {instance_family(x) for x in STAGE0A_DIAGNOSTIC_INSTANCES}
    if label_families & diag_families:
        raise AssertionError("Labeling and diagnostic generation families overlap")


def verify_stage0a_p0_checkpoints(
    checkpoint_dir: Path, *, cases_root: Path | None = None
) -> list[Path]:
    """Verify all 12 ``S0-P0-LS1`` diagnostic runs produced distinct 30% & 65% checkpoints."""
    found: list[Path] = []
    missing: list[str] = []
    for inst_id in STAGE0A_DIAGNOSTIC_INSTANCES:
        if cases_root is not None:
            from geo_llm_scheduler.experiments.stage0_inputs import load_frozen_case

            problem, cal, _, _ = load_frozen_case(cases_root, inst_id)
        for seed in STAGE0A_DIAG_SEEDS:
            for pct in (30, 65):
                matches = sorted(Path(checkpoint_dir).rglob(f"*_{inst_id}_seed{seed}_pct{pct}.pkl"))
                if len(matches) != 1:
                    missing.append(f"{inst_id}:seed{seed}:pct{pct} (found={len(matches)})")
                else:
                    payload = load_stage0a_checkpoint(matches[0])
                    identity = payload["identity"]
                    if (identity["instance_id"], identity["seed"], payload["fraction"]) != (
                        inst_id,
                        seed,
                        pct / 100,
                    ) or payload["outer_controller"]["active"].template_id != "P0":
                        raise ValueError(f"Wrong P0 checkpoint identity: {matches[0]}")
                    if cases_root is not None:
                        budget = STAGE0A_BUDGETS[len(problem.jobs)]
                        if (
                            identity["problem_sha256"] != problem_sha256(problem)
                            or identity["calibration_sha256"] != calibration_sha256(cal)
                            or identity["config_sha256"]
                            != config_sha256(TRACK1_TEMPLATES["P0"].engine_config(seed, budget))
                            or not pct / 100 * budget
                            <= payload["engine"]["elapsed"]
                            < 0.95 * budget
                        ):
                            raise ValueError(
                                f"Checkpoint input or clock differs from sealed case: {matches[0]}"
                            )
                    found.append(matches[0])
    if missing:
        raise AssertionError(f"Stage 0A P0 checkpoint matrix incomplete: {missing}")
    return found


def compute_external_report(
    archive: Archive,
    report_metric: dict[str, Any] | None,
    *,
    external_scale: float | None = None,
) -> dict[str, Any] | None:
    """Evaluate final archive using frozen candidate-independent external metric only."""
    if report_metric is None:
        return None
    points = [c.evaluation.objectives for c in archive.members]
    pos_hv = -float(score_front(points, report_metric))
    raw_scale = report_metric.get("scale", 1.0) if external_scale is None else external_scale
    scale = float(raw_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"External scale must be finite and positive, got {scale!r}")
    return {
        "external_hv": pos_hv,
        "external_scale": scale,
        "external_score": pos_hv / scale,
        "metric_source": report_metric.get("source"),
    }


def estimate_s_floor_from_labeling(
    h_starts: Sequence[float],
    *,
    quantile: float = 0.10,
    min_positive: float = 1e-9,
) -> tuple[float, dict[str, Any]]:
    """Compute pre-registered positive reward denominator floor from 18 labeling runs."""
    if (
        not 0 <= quantile <= 1
        or not math.isfinite(min_positive)
        or min_positive <= 0
        or any(not math.isfinite(v) or v <= 0 for v in h_starts)
    ):
        raise ValueError("Invalid floor parameters or initialization HV")
    vals = sorted(float(v) for v in h_starts)
    if not vals:
        raise ValueError("Cannot derive positive s_floor without positive labeling H_start values")
    pos = quantile * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    q_val = vals[lo] * (1.0 - frac) + vals[hi] * frac
    s_floor = max(min_positive, q_val)
    return s_floor, {
        "source": "labeling18_h_start_quantile",
        "quantile": quantile,
        "count": len(vals),
        "raw_quantile": q_val,
        "s_floor": s_floor,
    }


# ---------------- Unified Pausable Clock ----------------


class PausableClock:
    """Monotonic logical clock supporting nested I/O pauses without time leakage.

    All solver components (engine loop, LS timer, guided timer, AS pre-init)
    share a :class:`PausableClock` (or linked clocks paused together) so any
    blocking serialization or disk I/O inside :meth:`paused` advances neither
    remaining search budget nor LS/Bandit clocks.
    """

    def __init__(
        self,
        base: Callable[[], float] = perf_counter,
        *,
        offset: float = 0.0,
    ) -> None:
        self._base = base
        self._origin = float(base())
        self._offset = float(offset)
        self._paused_total = 0.0
        self._pause_depth = 0
        self._pause_started_base = 0.0
        self._frozen_value = float(offset)
        self.pause_count = 0

    @property
    def paused_seconds(self) -> float:
        """Cumulative base-clock duration excluded while paused."""
        if self._pause_depth > 0:
            return self._paused_total + max(0.0, float(self._base()) - self._pause_started_base)
        return self._paused_total

    def __call__(self) -> float:
        if self._pause_depth > 0:
            return self._frozen_value
        return self._offset + (float(self._base()) - self._origin) - self._paused_total

    def pause(self) -> None:
        """Freeze logical clock progression while base clock may keep advancing."""
        if self._pause_depth == 0:
            now_base = float(self._base())
            self._frozen_value = self._offset + (now_base - self._origin) - self._paused_total
            self._pause_started_base = now_base
            self.pause_count += 1
        self._pause_depth += 1

    def resume(self) -> None:
        """Resume logical clock progression, subtracting elapsed pause interval."""
        if self._pause_depth <= 0:
            raise RuntimeError("PausableClock.resume() called without active pause")
        self._pause_depth -= 1
        if self._pause_depth == 0:
            dt = float(self._base()) - self._pause_started_base
            if dt > 0.0:
                self._paused_total += dt

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Context manager pausing clock for blocking I/O or telemetry work."""
        self.pause()
        try:
            yield
        finally:
            self.resume()


def _build_linked_clocks(
    clock: Callable[[], float] | None,
    search_timer: Callable[[], float] | None,
    guided_timer: Callable[[], float] | None,
    *,
    offset: float = 0.0,
) -> tuple[PausableClock, PausableClock, PausableClock, tuple[PausableClock, ...]]:
    """Construct shared or linked pausable clocks across engine, search and guided."""
    raw_eng = perf_counter if clock is None else clock
    raw_srch = raw_eng if search_timer is None else search_timer
    raw_guid = raw_eng if guided_timer is None else guided_timer

    eng_clk = PausableClock(raw_eng, offset=offset)
    unique: list[PausableClock] = [eng_clk]

    if raw_srch is raw_eng:
        srch_clk = eng_clk
    else:
        srch_clk = PausableClock(raw_srch, offset=offset)
        unique.append(srch_clk)

    if raw_guid is raw_eng:
        guid_clk = eng_clk
    elif raw_guid is raw_srch:
        guid_clk = srch_clk
    else:
        guid_clk = PausableClock(raw_guid, offset=offset)
        unique.append(guid_clk)

    return eng_clk, srch_clk, guid_clk, tuple(unique)


# ---------------- Genuine Uniform LS-S1 & Real Runtime Audit ----------------


def _default_archive_hv(archive: Archive, frame: FrozenFrame) -> float:
    return frame.hv([c.evaluation.objectives for c in archive.members])


def make_ls_s1_search(
    spec: Components,
    config: Config,
    calibration: dict,
    *,
    timer: Callable[[], float] = perf_counter,
) -> LSV2Search:
    """Build genuine 7-action uniform ``LS-S1`` from pure ``LSV2Search`` plus ``B2+P1+N7+GS4``.

    Never constructs the Q-learning subclass from :mod:`s4_decouple`.
    """
    search = s4_ablation.make_search("A2_RANDOM_OPERATOR", config, calibration)
    if type(search) is not LSV2Search:
        raise AssertionError(f"Expected pure LSV2Search base, got {type(search).__name__}")
    search.timer = timer
    search.uniform_select_count = 0
    settings = s4_decouple.decoupling(s4_decouple.TERMINAL)
    search.polish_reflow = bool(settings["polish_reflow"])
    search.polish_after_episode = bool(settings["polish_after_episode"])
    search.terminal_share = s4_moead.terminal_share(V4_BASE)
    ops = tuple(op for op in search.config.operators if op not in s4_moead.TIMING_OPS)
    if ops != LS_S1_OPERATORS:
        raise AssertionError(f"Unexpected LS-S1 operator pool: {ops!r}")
    search.config = replace(
        search.config,
        operators=ops,
        selector="uniform",
        budget=spec.ls_width,
        trajectory_steps=spec.ls_depth,
    )
    search.terminal_proposal_budget = 3
    search.terminal_selector = TerminalSelector(spec.terminal_target_order)
    with_moead(search, s4_moead.options(V4_BASE))
    return search


def audit_ls_s1(search: LSV2Search, streams: RNGManager | None = None) -> dict[str, Any]:
    """Verify measured uniform draw counts match executed LS steps with zero Q draws."""
    mro_names = [cls.__name__ for cls in type(search).__mro__]
    has_q_attr = (
        hasattr(search, "qtable")
        or hasattr(search, "_pending")
        or any(
            "QLearner" in name or "QTable" in name or "Eligibility" in name for name in mro_names
        )
    )
    if has_q_attr or search.config.selector != "uniform":
        raise AssertionError("LS-S1 violated pure uniform requirement")

    executed_steps = int(search.counts.get("steps", 0))
    if search.uniform_select_count is None:
        raise AssertionError("LS-S1 uniform draw audit is disabled")
    uniform_draws = search.uniform_select_count
    if uniform_draws != executed_steps:
        raise AssertionError(
            f"LS-S1 uniform selection count {uniform_draws} != executed steps {executed_steps}"
        )
    step_rules = [row.get("bandit", {}).get("rule") for row in search.steps]
    if any(rule != "uniform" for rule in step_rules):
        raise AssertionError(f"Non-uniform step rule observed in LS-S1: {step_rules!r}")

    q_select_count = sum(1 for rule in step_rules if rule != "uniform")
    q_pending_updates = 1 if hasattr(search, "_pending") and getattr(search, "_pending") else 0
    stream_names: list[str] | None = None
    if streams is not None:
        stream_names = sorted(streams._streams)
        if "lsv2:qpolicy" in streams._streams:
            raise AssertionError("Unexpected Q-policy stream created in LS-S1")
        if executed_steps > 0 and "lsv2:uniform" not in streams._streams:
            raise AssertionError("Executed LS-S1 steps missing lsv2:uniform stream")

    return {
        "uniform_select_count": uniform_draws,
        "executed_steps": executed_steps,
        "q_select_count": q_select_count,
        "q_pending_updates": q_pending_updates,
        "operators": list(search.config.operators),
        "selector": search.config.selector,
        "mro": mro_names,
        "streams_checked": stream_names is not None,
        "is_pure_uniform_ls_s1": True,
    }


# ---------------- Atomic Snapshot, Outer Policy & Bandit ----------------


@dataclass(frozen=True)
class ActiveSnapshot:
    """Atomic active configuration snapshot shared by ordinary variation, replacement and reflow."""

    version_id: int
    template_id: str
    parents: str
    crossover: str
    order_mutation: str
    within_region_mutation: str
    cross_region_mutation: str
    mutation_weights: tuple[float, ...]
    crossover_probability: float
    mutation_probability: float
    neighbor_probability: float
    replacement_cap: int
    replacement_order: str

    @classmethod
    def from_components(cls, version_id: int, template_id: str, spec: Components) -> ActiveSnapshot:
        """Create a snapshot directly from a declared :class:`Components` template."""
        return cls(
            version_id=version_id,
            template_id=template_id,
            parents=spec.parents,
            crossover=spec.crossover,
            order_mutation=spec.order_mutation,
            within_region_mutation=spec.within_region_mutation,
            cross_region_mutation=spec.cross_region_mutation,
            mutation_weights=tuple(spec.mutation_weights),
            crossover_probability=spec.crossover_probability,
            mutation_probability=spec.mutation_probability,
            neighbor_probability=spec.neighbor_probability,
            replacement_cap=spec.replacement_cap,
            replacement_order=spec.replacement_order,
        )


class OuterPolicy:
    """Protocol for Stage 0A outer configuration policies evaluated at window boundaries."""

    def select_initial(self) -> str:
        """Return initial template identifier before slot 0."""
        raise NotImplementedError

    def should_switch(self, window_index: int, window_elapsed: float, window_slots: int) -> bool:
        """Whether dwell requirements are met to close the current window."""
        raise NotImplementedError

    def choose_next(
        self,
        window_index: int,
        closed_template: str,
        gain: float,
        duration_seconds: float,
        streams: RNGManager,
    ) -> str:
        """Record finished window outcome and return template identifier for next window."""
        raise NotImplementedError


class StaticTemplatePolicy(OuterPolicy):
    """Fixed single-template outer policy used by ``S0-P0-LS1`` and ``S0-AS-LS1``."""

    def __init__(self, template_id: str) -> None:
        if template_id not in TRACK1_TEMPLATES:
            raise ValueError(f"Unknown Track I template: {template_id!r}")
        self.template_id = template_id

    def select_initial(self) -> str:
        return self.template_id

    def should_switch(self, window_index: int, window_elapsed: float, window_slots: int) -> bool:
        return False

    def choose_next(
        self,
        window_index: int,
        closed_template: str,
        gain: float,
        duration_seconds: float,
        streams: RNGManager,
    ) -> str:
        return self.template_id


class ScriptedSwitchPolicy(OuterPolicy):
    """Deterministic switch schedule used by equivalence tests (e.g. ``P0 -> P1 -> P0``)."""

    def __init__(
        self,
        schedule: Sequence[str],
        *,
        tau_min: float = 0.0,
        min_slots: int = 1,
        probe: bool = False,
    ) -> None:
        templates = STAGE0B_TEMPLATES if probe else TRACK1_TEMPLATES
        if not schedule or any(t not in templates for t in schedule):
            raise ValueError("ScriptedSwitchPolicy requires valid Track I templates")
        self.schedule = tuple(schedule)
        self.tau_min = tau_min
        self.min_slots = min_slots
        self.first_window = 0

    def select_initial(self) -> str:
        return self.schedule[0]

    def should_switch(self, window_index: int, window_elapsed: float, window_slots: int) -> bool:
        next_idx = window_index - self.first_window + 1
        return (
            next_idx < len(self.schedule)
            and window_elapsed >= self.tau_min
            and window_slots >= self.min_slots
        )

    def choose_next(
        self,
        window_index: int,
        closed_template: str,
        gain: float,
        duration_seconds: float,
        streams: RNGManager,
    ) -> str:
        next_idx = min(window_index - self.first_window + 1, len(self.schedule) - 1)
        return self.schedule[next_idx]


class OuterRateBandit(OuterPolicy):
    """Frozen ``S0-Bandit-LS1`` 3-arm cumulative normalized-HV-rate bandit.

    Uses dimensionless budget-share denominator ``u = dt / budget_seconds`` per
    ``v2.1`` §3.2, with warm-up order ``P0 -> P1 -> P2``, exploration ``eps=0.15``
    on stream ``outer_bandit``, and tie-break priority ``P0 > P1 > P2``.
    """

    arms: tuple[str, ...] = TRACK1_ORDER
    rng_stream_name: str = "outer_bandit"

    def __init__(
        self,
        *,
        tau_min: float = 15.0,
        epsilon: float = 0.15,
        budget_seconds: float = 600.0,
    ) -> None:
        if tau_min < 0 or not 0.0 <= epsilon <= 1.0 or budget_seconds <= 0.0:
            raise ValueError("Invalid bandit tau_min, epsilon or budget_seconds")
        self.tau_min = float(tau_min)
        self.epsilon = float(epsilon)
        self.budget_seconds = float(budget_seconds)
        self.gain_sums: dict[str, float] = {a: 0.0 for a in self.arms}
        self.budget_share_sums: dict[str, float] = {a: 0.0 for a in self.arms}
        self.time_sums_s: dict[str, float] = {a: 0.0 for a in self.arms}
        self.pulls: dict[str, int] = {a: 0 for a in self.arms}

    def select_initial(self) -> str:
        return self.arms[0]

    def should_switch(self, window_index: int, window_elapsed: float, window_slots: int) -> bool:
        return window_elapsed >= self.tau_min and window_slots >= 1

    def rates(self) -> dict[str, float]:
        """Cumulative normalized HV gain per cumulative budget share ``u = dt / B``."""
        return {a: self.gain_sums[a] / max(self.budget_share_sums[a], 1e-9) for a in self.arms}

    def observe_window(self, arm: str, gain: float, duration_seconds: float) -> None:
        """Credit one closed window's signed normalized HV gain and budget share to ``arm``."""
        dur = max(0.0, float(duration_seconds))
        self.gain_sums[arm] += float(gain)
        self.time_sums_s[arm] += dur
        self.budget_share_sums[arm] += dur / self.budget_seconds
        self.pulls[arm] += 1

    def choose_next(
        self,
        window_index: int,
        closed_template: str,
        gain: float,
        duration_seconds: float,
        streams: RNGManager,
    ) -> str:
        """Settle closed window ``window_index`` and select arm for window ``window_index + 1``."""
        self.observe_window(closed_template, gain, duration_seconds)
        next_window = window_index + 1
        if next_window < len(self.arms):
            return self.arms[next_window]
        rng = streams.stream(self.rng_stream_name)
        if rng.random() < self.epsilon:
            return self.arms[rng.randrange(len(self.arms))]
        rates = self.rates()
        best_rate = max(rates.values())
        for arm in self.arms:
            if rates[arm] == best_rate:
                return arm
        return self.arms[0]


def _latency_stats(samples_s: Sequence[float]) -> dict[str, Any]:
    """Summarize wall-clock telemetry samples in ms, flagging empty sets ``uncovered``."""
    if not samples_s:
        return {
            "count": 0,
            "status": "uncovered",
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "total_ms": 0.0,
        }
    vals = sorted(float(v) * 1000.0 for v in samples_s)

    def pct(q: float) -> float:
        if len(vals) == 1:
            return vals[0]
        pos = q * (len(vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        return vals[lo] * (1.0 - (pos - lo)) + vals[hi] * (pos - lo)

    return {
        "count": len(vals),
        "status": "measured",
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": vals[-1],
        "total_ms": sum(vals),
    }


class DynamicConfigController:
    """Manages atomic snapshots, init-only online HV accounting and 0B checkpointing."""

    def __init__(
        self,
        policy: OuterPolicy,
        search: LSV2Search,
        base_config: Config,
        *,
        s_floor: float = 1e-6,
        s_floor_source: str = "default_fallback",
        linked_clocks: tuple[PausableClock, ...] = (),
        checkpoint_dir: Path | None = None,
        checkpoint_fractions: tuple[float, ...] = (),
        checkpoint_tag: str = "s0_p0_ls1",
        instance_id: str = "instance",
        calibration_hash: str = "",
        problem_hash: str = "",
        config_hash: str = "",
        study_policy: StudyPolicy | None = None,
        probe_jobs: int | None = None,
        stop_at_last_checkpoint: bool = False,
    ) -> None:
        self.policy = policy
        self.search = search
        self.base_config = base_config
        self.streams: RNGManager | None = None
        init_template = policy.select_initial()
        self.probe_jobs = probe_jobs
        self.stop_at_last_checkpoint = stop_at_last_checkpoint
        self.templates = STAGE0B_TEMPLATES if probe_jobs is not None else TRACK1_TEMPLATES
        self.probe_measurements = WindowMeasurements()
        self.probe_marks: dict[str, Any] = {}
        self.probe_recent: tuple[float, dict[str, Any]] | None = None
        self.probe_start: dict[str, Any] | None = None
        self.probe_end: dict[str, Any] | None = None
        self.probe_end_front: list[tuple[float, float]] | None = None
        self._tables: dict[int, tuple[tuple[int, ...], ...]] = {}
        if probe_jobs is not None:
            assert isinstance(search, MoeadMixin)
            if search.moead.continuation != "fixed" or search.moead.static_wide:
                raise ValueError("Probe requires fixed LS trajectories")
            max_table = neighborhoods(search.lambdas, 30)
            self._tables = {t: tuple(row[:t] for row in max_table) for t in (10, 20, 30)}
        self.active = ActiveSnapshot.from_components(
            0, init_template, self.templates[init_template]
        )
        self.search.engine_config = replace(
            self.search.engine_config, replacement_cap=self.active.replacement_cap
        )
        # Strictly frozen from THIS run's post-initialization Archive; never externally supplied.
        self.online_frame: FrozenFrame | None = None
        self.s_floor = float(s_floor)
        self.s_floor_source = s_floor_source
        self.h_start: float | None = None
        self.denom: float | None = None
        self.window_index: int = 0
        self.window_start_elapsed: float | None = None
        self.window_start_hv: float = 0.0
        self.window_slots: int = 0
        self.main_settled: bool = False
        self.final_settled: bool = False
        self.main_end_hv: float | None = None
        self.final_hv: float | None = None
        self.windows: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = [
            {
                "version_id": self.active.version_id,
                "template_id": self.active.template_id,
                "replacement_cap": self.active.replacement_cap,
                "elapsed": 0.0,
                "reason": "init",
            }
        ]
        # Separated telemetry timing buckets (seconds)
        self.poll_latencies_s: list[float] = []
        self.decision_latencies_s: list[float] = []
        self.handoff_latencies_s: list[float] = []
        self.init_frame_seconds: float = 0.0
        self.final_settle_seconds: float = 0.0
        self.checkpoint_io_wall_seconds: float = 0.0

        self.linked_clocks = linked_clocks
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self.checkpoint_fractions = tuple(sorted(checkpoint_fractions))
        self.checkpoint_tag = checkpoint_tag
        self.instance_id = instance_id
        self.calibration_hash = calibration_hash
        self.problem_hash = problem_hash
        self.config_hash = config_hash
        self.saved_checkpoints: dict[float, Path] = {}
        self.saved_fractions: set[float] = set()
        self.study_policy = study_policy
        self._resumed_guard: tuple[int, int] | None = None
        if self.probe_jobs is not None:
            self.install_probe_fields()

    def install_probe_fields(self) -> None:
        """Bind one prepared probe treatment at a legal slot boundary."""
        assert self.probe_jobs is not None
        spec = self.templates[self.active.template_id]
        table = self._tables[spec.neighborhood]
        ls_config = replace(
            self.search.config, budget=spec.ls_width, trajectory_steps=spec.ls_depth
        )
        guided: GuidedVariation = getattr(self.search, "guided")
        options = replace(
            guided.options, destroy_count=destroy_count(self.active.template_id, self.probe_jobs)
        )
        self.search.neighbors = table
        self.search.config = ls_config
        guided.options = options

    def current_neighborhoods(self) -> tuple[tuple[int, ...], ...]:
        """Return the same table used for LS reflow in this slot."""
        return self.search.neighbors

    def probe_event(self, event: str, data: dict[str, Any]) -> None:
        """Record probe-only telemetry without changing random streams."""
        if event == "candidate":
            if self.probe_recent is not None or self.probe_start is not None:
                self.probe_measurements.candidate(data["candidate"], data["gateway"].problem)
        elif event == "offspring":
            self.probe_measurements.slot(data)

    def bind_streams(self, streams: RNGManager) -> None:
        """Bind explicit run ``RNGManager`` once available."""
        self.streams = streams

    @contextmanager
    def pause_clocks(self) -> Iterator[None]:
        """Pause all linked logical clocks simultaneously during checkpoint I/O."""
        wall0 = perf_counter()
        with ExitStack() as stack:
            for clk in self.linked_clocks:
                stack.enter_context(clk.paused())
            try:
                yield
            finally:
                self.checkpoint_io_wall_seconds += perf_counter() - wall0

    def initialize_frame(self, gateway: EvaluationGateway, elapsed: float | None = None) -> None:
        """Freeze online frame exclusively from post-initialization ``gateway.archive``."""
        t0 = perf_counter()
        if self.online_frame is None:
            points = [c.evaluation.objectives for c in gateway.archive.members]
            self.online_frame = FrozenFrame.of(points)
        self.h_start = _default_archive_hv(gateway.archive, self.online_frame)
        self.denom = max(self.h_start, self.s_floor)
        if elapsed is not None:
            self.window_start_elapsed = elapsed
        self.window_start_hv = self.h_start
        self.init_frame_seconds += perf_counter() - t0

    def current_replacement_cap(self) -> int:
        """Active replacement cap read by :func:`engine.run.run`."""
        return self.active.replacement_cap

    def current_hv(self, gateway: EvaluationGateway) -> float:
        """Exact archive HV in the run's post-initialization ``online_frame``."""
        assert self.online_frame is not None
        return _default_archive_hv(gateway.archive, self.online_frame)

    def _close_current_window(
        self, gateway: EvaluationGateway, elapsed: float, reason: str
    ) -> tuple[float, float, float]:
        assert self.denom is not None
        start_elapsed = 0.0 if self.window_start_elapsed is None else self.window_start_elapsed
        hv_now = self.current_hv(gateway)
        gain = (hv_now - self.window_start_hv) / self.denom
        duration = max(0.0, elapsed - start_elapsed)
        self.windows.append(
            {
                "window_index": self.window_index,
                "template_id": self.active.template_id,
                "version_id": self.active.version_id,
                "start_elapsed": start_elapsed,
                "end_elapsed": elapsed,
                "duration": duration,
                "slots": self.window_slots,
                "hv_before": self.window_start_hv,
                "hv_after": hv_now,
                "normalized_gain": gain,
                "reason": reason,
            }
        )
        return gain, duration, hv_now

    def commit_snapshot(self, template_id: str, elapsed: float, reason: str) -> ActiveSnapshot:
        """Atomically commit next snapshot and synchronize both ``replacement_cap`` locations."""
        spec = self.templates[template_id]
        nxt = ActiveSnapshot.from_components(self.active.version_id + 1, template_id, spec)
        self.active = nxt
        self.search.engine_config = replace(
            self.search.engine_config, replacement_cap=nxt.replacement_cap
        )
        if self.probe_jobs is not None:
            self.install_probe_fields()
        self.commits.append(
            {
                "version_id": nxt.version_id,
                "template_id": nxt.template_id,
                "replacement_cap": nxt.replacement_cap,
                "elapsed": elapsed,
                "reason": reason,
            }
        )
        return nxt

    def make_offspring_factory(self) -> Callable[..., Candidate]:
        """Build a dynamic ordinary offspring callback reading the committed snapshot."""
        controller = self

        def offspring(
            population: list[Candidate],
            birth: int,
            neighbors: tuple[int, ...],
            config: Config,
            gateway: EvaluationGateway,
            streams: RNGManager,
            *,
            observer: Callable[[str, dict], None] | None = None,
            global_pool: tuple[int, ...] | None = None,
        ) -> Candidate:
            snap = controller.active
            active_cfg = replace(
                config,
                neighbor_probability=snap.neighbor_probability,
                crossover_probability=snap.crossover_probability,
                mutation_probability=snap.mutation_probability,
                mutation_weights=snap.mutation_weights,
            )
            legacy = all(
                getattr(snap, name) == V4_SLOTS[name][0]
                for name in (
                    "crossover",
                    "order_mutation",
                    "within_region_mutation",
                    "cross_region_mutation",
                )
            )
            rng = streams.stream("variation")
            pool = (
                neighbors
                if rng.random() < active_cfg.neighbor_probability
                else (tuple(range(len(population))) if global_pool is None else global_pool)
            )
            context = NormalizationContext(gateway.ideal, maximum(population))
            a, b = select_parents(
                population,
                birth,
                pool,
                snap.parents,
                context,
                weights(active_cfg.population)[birth],
                rng,
            )
            left, right = population[a].genotype, population[b].genotype
            if legacy:
                target = reproduce(gateway.problem, left, right, active_cfg, rng)
            else:
                target = (
                    cross(left, right, snap.crossover, rng)
                    if (rng.random() < active_cfg.crossover_probability)
                    else rng.choice((left, right))
                )
                if gateway.problem.jobs and rng.random() < active_cfg.mutation_probability:
                    kind = rng.choices(range(3), weights=active_cfg.mutation_weights)[0]
                    if kind == 0:
                        target = mutate_order(target, snap.order_mutation, rng)
                    elif kind == 1:
                        target = mutate_within(
                            gateway.problem, target, snap.within_region_mutation, rng
                        )
                    else:
                        target = mutate_cross_region(
                            gateway.problem, target, snap.cross_region_mutation, rng
                        )
            if observer is not None:
                observer(
                    "structure",
                    {
                        "source": population[a],
                        "target": target,
                        "path": "variation",
                        "parents": (a, b),
                    },
                )
            return gateway.evaluate(target)

        return offspring

    def make_replacement_sorter(self) -> Callable[..., tuple[int, ...]]:
        """Build a dynamic replacement sorter reading ``replacement_order`` on every call."""
        controller = self

        def sort_replacements(
            pop: list[Candidate],
            child: Candidate,
            neighbors: tuple[int, ...],
            lambdas: tuple[tuple[float, float], ...],
            context: NormalizationContext,
        ) -> tuple[int, ...]:
            rule = controller.active.replacement_order
            rng = None
            if rule == "random":
                assert controller.streams is not None
                rng = controller.streams.stream("P2:replacement")
            return order_replacements(pop, child, neighbors, lambdas, context, rule, rng)

        return sort_replacements

    def on_slot_complete(self) -> None:
        """Record completion of one full subproblem slot."""
        self.window_slots += 1

    def on_terminal_enter(self, gateway: EvaluationGateway, elapsed: float) -> None:
        """Seal main-phase HV and Bandit credit right before the first terminal candidate."""
        if self.main_settled or self.final_settled:
            return
        t0 = perf_counter()
        if not self.main_settled and not self.final_settled:
            if self.online_frame is None or self.denom is None:
                self.initialize_frame(gateway, elapsed)
            gain, duration, boundary_hv = self._close_current_window(
                gateway, elapsed, "terminal_handoff"
            )
            if isinstance(self.policy, OuterRateBandit):
                self.policy.observe_window(self.active.template_id, gain, duration)
            self.main_settled = True
            self.main_end_hv = boundary_hv
            self.window_index += 1
            self.window_start_elapsed = elapsed
            self.window_start_hv = self.main_end_hv
            self.window_slots = 0
        self.handoff_latencies_s.append(perf_counter() - t0)

    def pre_interleave(self, state: dict[str, Any]) -> bool | None:
        """Run window decision, atomic snapshot commit and pausable-clock checkpointing."""
        gen = int(state["generation"])
        cursor = int(state["cursor"])
        if self._resumed_guard is not None and (gen, cursor) == self._resumed_guard:
            self._resumed_guard = None
            return None
        t0 = perf_counter()
        elapsed = float(state["elapsed"])
        gateway: EvaluationGateway = state["gateway"]
        streams: RNGManager = state["streams"]
        self.bind_streams(streams)
        if self.online_frame is None or self.denom is None:
            self.initialize_frame(gateway, elapsed)
        if self.window_start_elapsed is None:
            self.window_start_elapsed = elapsed

        seconds = self.base_config.seconds
        share = self.search.terminal_share or 0.0
        in_terminal = (
            seconds is not None and share > 0.0 and elapsed >= (1.0 - share) * seconds
        ) or bool(self.search.terminal_started is not None)

        if in_terminal:
            self.poll_latencies_s.append(perf_counter() - t0)
        else:
            window_elapsed = elapsed - self.window_start_elapsed
            if self.policy.should_switch(self.window_index, window_elapsed, self.window_slots):
                gain, duration, boundary_hv = self._close_current_window(
                    gateway, elapsed, "dwell_switch"
                )
                nxt_template = self.policy.choose_next(
                    self.window_index, self.active.template_id, gain, duration, streams
                )
                self.commit_snapshot(nxt_template, elapsed, "dwell_switch")
                self.window_index += 1
                self.window_start_elapsed = elapsed
                self.window_start_hv = boundary_hv
                if self.probe_jobs is not None and self.probe_start is not None:
                    self.probe_end = self.probe_measurements.read(gateway, self.search)
                    self.probe_end_front = [
                        c.evaluation.objectives for c in gateway.archive.members
                    ]
                self.window_slots = 0
                self.decision_latencies_s.append(perf_counter() - t0)
            else:
                self.poll_latencies_s.append(perf_counter() - t0)

        if self.checkpoint_dir is not None and seconds is not None:
            for frac in self.checkpoint_fractions:
                if frac in self.saved_fractions:
                    continue
                if (
                    self.probe_jobs is not None
                    and self.probe_recent is None
                    and elapsed >= (frac - 0.025) * seconds
                ):
                    self.probe_recent = (
                        elapsed,
                        self.probe_measurements.read(gateway, self.search),
                    )
                if elapsed >= frac * seconds:
                    if self.probe_jobs is not None:
                        if in_terminal:
                            raise ValueError("Probe checkpoint reached terminal phase")
                        assert self.online_frame is not None and self.probe_recent is not None
                        start, baseline = self.probe_recent
                        now = self.probe_measurements.read(gateway, self.search)
                        diff = {k: v - baseline[k] for k, v in now.items()}
                        points = [c.evaluation.objectives for c in gateway.archive.members]
                        self.probe_marks[str(round(frac * 100))] = {
                            **features(
                                points,
                                self.online_frame,
                                elapsed,
                                seconds,
                                diff,
                                self.probe_measurements.latest_improvement,
                            ),
                            "window_start": start,
                            "window_end": elapsed,
                            "metrics": diff,
                            "T": self.templates[self.active.template_id].neighborhood,
                            "width": self.search.config.budget,
                            "depth": self.search.config.trajectory_steps,
                        }
                        self.probe_recent = None
                    with self.pause_clocks():
                        self.saved_fractions.add(frac)
                        pct = int(round(frac * 100))
                        fname = f"{self.checkpoint_tag}_{self.instance_id}_seed{streams.seed}_pct{pct}.pkl"
                        ckpt_path = self.checkpoint_dir / fname
                        self.saved_checkpoints[frac] = ckpt_path
                        save_stage0a_checkpoint(
                            ckpt_path, {**state, "elapsed": state["budget_elapsed"]()}, self, frac
                        )

        return (
            True
            if self.stop_at_last_checkpoint
            and self.saved_fractions.issuperset(self.checkpoint_fractions)
            else None
        )

    def settle_final(self, gateway: EvaluationGateway, final_elapsed: float) -> None:
        """Settle final open window at run termination without dropping trailing activity."""
        t0 = perf_counter()
        if self.final_settled:
            return
        if self.online_frame is None or self.denom is None:
            self.initialize_frame(gateway, final_elapsed)
        if self.window_start_elapsed is None:
            self.window_start_elapsed = 0.0
        reason = "terminal_end" if self.main_settled else "main_or_cap_end"
        has_unsettled = (
            self.window_slots > 0 or final_elapsed > self.window_start_elapsed or not self.windows
        )
        if has_unsettled:
            gain, duration, boundary_hv = self._close_current_window(gateway, final_elapsed, reason)
            if not self.main_settled and isinstance(self.policy, OuterRateBandit):
                self.policy.observe_window(self.active.template_id, gain, duration)
        self.final_hv = boundary_hv if has_unsettled else self.current_hv(gateway)
        if self.main_end_hv is None:
            self.main_end_hv = self.final_hv
        self.final_settled = True
        self.final_settle_seconds += perf_counter() - t0

    def summary(self) -> dict[str, Any]:
        """JSON-ready outer controller summary with separated real-decision latencies."""
        decision_stats = _latency_stats(self.decision_latencies_s)
        poll_stats = _latency_stats(self.poll_latencies_s)
        handoff_stats = _latency_stats(self.handoff_latencies_s)
        total_telemetry_s = (
            sum(self.decision_latencies_s)
            + sum(self.poll_latencies_s)
            + sum(self.handoff_latencies_s)
            + self.init_frame_seconds
            + self.final_settle_seconds
        )
        out: dict[str, Any] = {
            "active_snapshot": asdict(self.active),
            "online_frame": (
                None
                if self.online_frame is None
                else {"ideal": self.online_frame.ideal, "nadir": self.online_frame.nadir}
            ),
            "h_start": self.h_start,
            "s_floor": self.s_floor,
            "s_floor_source": self.s_floor_source,
            "denom": self.denom,
            "main_end_hv": self.main_end_hv,
            "final_hv": self.final_hv,
            "windows": self.windows,
            "commits": self.commits,
            "decision_samples_ms": [value * 1000 for value in self.decision_latencies_s],
            "decision_latency_ms": decision_stats,
            "poll_latency_ms": poll_stats,
            "handoff_latency_ms": handoff_stats,
            "init_frame_ms": self.init_frame_seconds * 1000.0,
            "final_settle_ms": self.final_settle_seconds * 1000.0,
            "total_telemetry_ms": total_telemetry_s * 1000.0,
            "checkpoints": {str(k): str(v) for k, v in sorted(self.saved_checkpoints.items())},
        }
        if isinstance(self.policy, OuterRateBandit):
            out["outer_bandit"] = {
                "tau_min": self.policy.tau_min,
                "epsilon": self.policy.epsilon,
                "budget_seconds": self.policy.budget_seconds,
                "gain_sums": dict(self.policy.gain_sums),
                "budget_share_sums": dict(self.policy.budget_share_sums),
                "time_sums_s": dict(self.policy.time_sums_s),
                "pulls": dict(self.policy.pulls),
                "rates": self.policy.rates(),
            }
        return out


# ---------------- Static instance feature extractor & AS selector ----------------

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "n_jobs",
    "log_n_jobs",
    "n_regions",
    "n_instances",
    "release_span",
    "release_mean",
    "release_std",
    "tou_mean",
    "tou_std",
    "tou_peak_valley_ratio",
    "tou_region_mean_std",
    "demand_rate_mean",
    "demand_rate_max",
    "kv_to_duration_ratio",
    "compute_load_ratio",
    "vram_load_ratio",
    "duration_cv",
)


def extract_static_instance_features(problem: ProblemInstance) -> dict[str, float]:
    """Extract purely pre-initialization static features from ``ProblemInstance``."""
    n_jobs = len(problem.jobs)
    n_regions = len(problem.regions)
    n_instances = len(problem.instances)
    releases = [j.release for j in problem.jobs] or [0.0]
    r_mean = float(np.mean(releases))
    r_std = float(np.std(releases))
    r_span = float(max(releases) - min(releases))

    durations = [op.duration for j in problem.jobs for op in (j.prefill, j.decode)] or [1.0]
    dur_mean = float(np.mean(durations))
    dur_std = float(np.std(durations))
    dur_cv = dur_std / max(dur_mean, 1e-9)

    kv_delays = [j.kv_delay for j in problem.jobs] or [0.0]
    kv_ratio = float(np.mean(kv_delays)) / max(dur_mean, 1e-9)

    prices = [t.price for reg in problem.regions for t in reg.tariffs] or [0.0]
    reg_means = [
        float(np.mean([t.price for t in reg.tariffs])) if reg.tariffs else 0.0
        for reg in problem.regions
    ] or [0.0]
    min_price = min(prices)
    max_price = max(prices)
    tou_pv = max_price / max(min_price, 1e-9)

    demand_rates = [reg.demand_rate for reg in problem.regions] or [0.0]
    total_vram = sum(inst.vram for inst in problem.instances) or 1.0
    total_comp_work = sum(
        op.duration * op.compute for j in problem.jobs for op in (j.prefill, j.decode)
    )
    total_vram_work = sum(
        op.duration * op.vram for j in problem.jobs for op in (j.prefill, j.decode)
    )
    compute_load_ratio = total_comp_work / max(n_instances * max(dur_mean, 1e-9), 1e-9)
    vram_load_ratio = total_vram_work / max(total_vram * max(dur_mean, 1e-9), 1e-9)

    return {
        "n_jobs": float(n_jobs),
        "log_n_jobs": math.log(max(n_jobs, 1)),
        "n_regions": float(n_regions),
        "n_instances": float(n_instances),
        "release_span": r_span,
        "release_mean": r_mean,
        "release_std": r_std,
        "tou_mean": float(np.mean(prices)),
        "tou_std": float(np.std(prices)),
        "tou_peak_valley_ratio": float(tou_pv),
        "tou_region_mean_std": float(np.std(reg_means)),
        "demand_rate_mean": float(np.mean(demand_rates)),
        "demand_rate_max": float(max(demand_rates)),
        "kv_to_duration_ratio": float(kv_ratio),
        "compute_load_ratio": float(compute_load_ratio),
        "vram_load_ratio": float(vram_load_ratio),
        "duration_cv": float(dur_cv),
    }


def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xs = (X - x_mean) / x_std
    y_mean = Y.mean(axis=0)
    Yc = Y - y_mean
    d = Xs.shape[1]
    coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(d), Xs.T @ Yc)
    return np.vstack([x_mean, x_std]), np.vstack([y_mean[None, :], coef])


def _predict_ridge(X: np.ndarray, scaler: np.ndarray, model: np.ndarray) -> np.ndarray:
    x_mean, x_std = scaler[0], scaler[1]
    y_mean, coef = model[0], model[1:]
    Xs = (X - x_mean) / x_std
    return y_mean[None, :] + Xs @ coef


class Stage0AInstanceSelector:
    """Regularized multi-output Ridge per-instance selector over Track I ``{P0, P1, P2}``."""

    arms: tuple[str, ...] = TRACK1_ORDER

    def __init__(self, alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)) -> None:
        self.alphas = tuple(alphas)
        self.best_alpha: float | None = None
        self.scaler: np.ndarray | None = None
        self.model: np.ndarray | None = None
        self.best_constant_arm: str = self.arms[0]
        self.best_by_scale: dict[int, str] = {}
        self.cv_mse_by_alpha: dict[float, float] = {}
        self.formal_provenance: dict[str, Any] | None = None

    def fit(
        self,
        problems: Sequence[ProblemInstance],
        scores_by_arm: Sequence[dict[str, float]],
    ) -> Stage0AInstanceSelector:
        """Fit multi-output Ridge with LOO cross-validation on labeling instances."""
        if len(problems) != len(scores_by_arm) or len(problems) < 2:
            raise ValueError("Selector fit requires at least 2 paired training instances")
        features = [extract_static_instance_features(p) for p in problems]
        X = np.array(
            [[row[k] for k in STATIC_FEATURE_NAMES] for row in features],
            dtype=float,
        )
        Y = np.array([[row[a] for a in self.arms] for row in scores_by_arm], dtype=float)

        arm_means = Y.mean(axis=0)
        best_const_val = float(arm_means.max())
        for idx, arm in enumerate(self.arms):
            if float(arm_means[idx]) == best_const_val:
                self.best_constant_arm = arm
                break

        scales: dict[int, list[int]] = {}
        for i, prob in enumerate(problems):
            scales.setdefault(len(prob.jobs), []).append(i)
        self.best_by_scale = {}
        for scale, idxs in scales.items():
            sub_mean = Y[idxs].mean(axis=0)
            top = float(sub_mean.max())
            for k, arm in enumerate(self.arms):
                if float(sub_mean[k]) == top:
                    self.best_by_scale[scale] = arm
                    break

        n = len(problems)
        best_mse = float("inf")
        best_alpha = self.alphas[0]
        self.cv_mse_by_alpha = {}
        for alpha in self.alphas:
            errs = []
            for hold in range(n):
                mask = np.ones(n, dtype=bool)
                mask[hold] = False
                sc, mdl = _fit_ridge(X[mask], Y[mask], alpha)
                pred = _predict_ridge(X[hold : hold + 1], sc, mdl)[0]
                errs.append(float(np.mean((pred - Y[hold]) ** 2)))
            mse = float(np.mean(errs))
            self.cv_mse_by_alpha[alpha] = mse
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha

        self.best_alpha = best_alpha
        self.scaler, self.model = _fit_ridge(X, Y, best_alpha)
        return self

    @classmethod
    def fit_formal_stage0a_records(
        cls,
        records: Sequence[dict[str, Any]],
        cases_root: Path,
        *,
        alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
    ) -> tuple[Stage0AInstanceSelector, float, dict[str, Any]]:
        """Validate all 54 formal Stage 0A labeling records and fit AS + ``s_floor``.

        Rejects any missing/duplicate `(instance_id, arm)` pairs, wrong seed,
        diagnostic-set leakage, non-LS-S1 records, or invalid normalization bounds.
        """
        verify_stage0a_disjointness()
        expected_ids = set(STAGE0A_LABELING_INSTANCES)
        diag_ids = set(STAGE0A_DIAGNOSTIC_INSTANCES)
        if len(records) != 54:
            raise ValueError(
                f"Formal Stage 0A AS fit requires exactly 54 records, got {len(records)}"
            )

        from geo_llm_scheduler.experiments.stage0_inputs import CASE_SHA256, load_frozen_case

        inputs = {i: load_frozen_case(cases_root, i) for i in expected_ids}
        grouped: dict[str, dict[str, float]] = {}
        starts: dict[str, float] = {}
        seen_keys: set[tuple[str, str]] = set()
        for row in records:
            inst_id = str(row["instance_id"])
            arm = str(row["arm"])
            if inst_id in diag_ids or inst_id not in expected_ids:
                raise ValueError(f"Disallowed or leaked instance in AS labeling data: {inst_id!r}")
            if arm not in TRACK1_ORDER:
                raise ValueError(f"Invalid Track I arm in AS labeling data: {arm!r}")
            if int(row.get("seed", -1)) != STAGE0A_LABEL_SEED:
                raise ValueError(
                    f"AS labeling record must use seed={STAGE0A_LABEL_SEED}, got {row.get('seed')!r}"
                )
            audit = row.get("ls_s1_audit", {})
            if (
                not audit.get("is_pure_uniform_ls_s1")
                or audit.get("q_select_count") != 0
                or audit.get("q_pending_updates") != 0
                or audit.get("selector") != "uniform"
                or tuple(audit.get("operators", ())) != LS_S1_OPERATORS
                or not audit.get("streams_checked")
                or audit.get("uniform_select_count", 0) <= 0
                or audit.get("uniform_select_count") != audit.get("executed_steps")
            ):
                raise ValueError(f"Non-LS-S1 record rejected for {inst_id}/{arm}")
            key = (inst_id, arm)
            if key in seen_keys:
                raise ValueError(f"Duplicate Stage 0A labeling key: {key!r}")
            seen_keys.add(key)
            problem, _, metric, scale = inputs[inst_id]
            norm_score = float(row["normalized_score"])
            if (
                row.get("case_sha256") != CASE_SHA256[inst_id]
                or row.get("chosen") != arm
                or row.get("seconds") != STAGE0A_BUDGETS[len(problem.jobs)]
                or row.get("external_scale") != scale
                or -score_front(row["front"], metric) / scale != norm_score
            ):
                raise ValueError(f"Unverified label score or identity: {inst_id}/{arm}")
            if not math.isfinite(norm_score) or norm_score < 0.0:
                raise ValueError(f"Invalid normalized score for {key!r}: {norm_score!r}")
            h_start = float(row["h_start"])
            if not math.isfinite(h_start) or h_start <= 0.0:
                raise ValueError(f"Invalid h_start for {key!r}: {h_start!r}")
            if starts.setdefault(inst_id, h_start) != h_start:
                raise ValueError(
                    f"Common initialization H_start differs across templates for {inst_id}"
                )
            grouped.setdefault(inst_id, {})[arm] = norm_score

        if len(seen_keys) != 54:
            raise ValueError("Incomplete 18 x 3 labeling matrix")
        for inst_id in STAGE0A_LABELING_INSTANCES:
            if set(grouped.get(inst_id, ())) != set(TRACK1_ORDER):
                raise ValueError(f"Missing Track I arms for {inst_id!r}")

        problems = [inputs[i][0] for i in STAGE0A_LABELING_INSTANCES]
        scores = [grouped[i] for i in STAGE0A_LABELING_INSTANCES]
        selector = cls(alphas=alphas).fit(problems, scores)
        s_floor, floor_prov = estimate_s_floor_from_labeling(list(starts.values()))
        selector.formal_provenance = {
            "seed": STAGE0A_LABEL_SEED,
            "record_count": len(records),
            "instances": list(STAGE0A_LABELING_INSTANCES),
            "s_floor_provenance": floor_prov,
        }
        return selector, s_floor, floor_prov

    def predict_scores(self, problem: ProblemInstance) -> dict[str, float]:
        """Predict normalized HV score for each Track I template before search starts."""
        if self.scaler is None or self.model is None:
            raise RuntimeError("Stage0AInstanceSelector must be fitted before prediction")
        feats = extract_static_instance_features(problem)
        x = np.array([[feats[k] for k in STATIC_FEATURE_NAMES]], dtype=float)
        preds = _predict_ridge(x, self.scaler, self.model)[0]
        return {arm: float(preds[i]) for i, arm in enumerate(self.arms)}

    def select_arm(self, problem: ProblemInstance) -> str:
        """Select predicted best template with deterministic tie-break ``P0 > P1 > P2``."""
        scores = self.predict_scores(problem)
        best = max(scores.values())
        for arm in self.arms:
            if scores[arm] == best:
                return arm
        return self.arms[0]


# ---------------- Full checkpoint serialization & restore ----------------


def _serialize_search_state(search: LSV2Search) -> dict[str, Any]:
    """Extract all pickle-safe state from a ``MoeadLSV2Search`` instance."""
    assert isinstance(search, MoeadMixin)
    return {
        "search_config": search.config,
        "engine_config": search.engine_config,
        "search_start": search.search_start,
        "ls_seconds": search.ls_seconds,
        "polish_seconds": search.polish_seconds,
        "trajectories": search.trajectories,
        "frame": search.frame,
        "frame_id": search.frame_id,
        "steps_since_frame": search.steps_since_frame,
        "steps": list(search.steps),
        "polish_steps": list(search.polish_steps),
        "polish_reflow": search.polish_reflow,
        "polish_after_episode": search.polish_after_episode,
        "terminal_share": search.terminal_share,
        "terminal_seconds": search.terminal_seconds,
        "terminal_started": search.terminal_started,
        "_terminal_done": set(search._terminal_done),
        "_terminal_signature": search._terminal_signature,
        "terminal_proposal_budget": search.terminal_proposal_budget,
        "terminal_selector_rule": (
            search.terminal_selector.rule
            if isinstance(search.terminal_selector, TerminalSelector)
            else None
        ),
        "terminal_selector_high_next": (
            search.terminal_selector.high_next
            if isinstance(search.terminal_selector, TerminalSelector)
            else False
        ),
        "counts": dict(search.counts),
        "uniform_select_count": search.uniform_select_count,
        "sampler_failures": dict(search.sampler.failures) if search.sampler is not None else None,
        "bandit_window": list(search.bandit.window),
        "bandit_pulls": dict(search.bandit.pulls),
        "bandit_reward_sum": dict(search.bandit.reward_sum),
        "gate_history": {k: list(v) for k, v in search.gate.history.items()},
        "gate_skipped": dict(search.gate.skipped),
        "polish_selector": search.polish_selector,
        "reused_polish": search.reused_polish,
        "opportunity_selector": search.opportunity_selector,
        "moead": search.moead,
        "_ready": search._ready,
        "_extend_rng_active": search._extend_rng is not None,
        "_target_weight": search._target_weight,
        "_base_config": search._base_config,
        "_rate": {k: list(v) for k, v in search._rate.items()},
        "_rate_time": dict(search._rate_time),
        "_rate_clock": search._rate_clock,
        "_rate_ls_seconds": search._rate_ls_seconds,
        "_last_insertions": search._last_insertions,
        "moead_counts": dict(search.moead_counts),
        "_last_wide": search._last_wide,
        "_clock_offset": search._clock_offset,
        "_hv_frame_is_frame": search._hv_frame is search.frame,
        "_hv_frame": None if search._hv_frame is search.frame else search._hv_frame,
        "_hv_last": search._hv_last,
        "_trace": dict(search._trace),
        "_trace_rates": dict(search._trace_rates),
        "_trace_ls_seconds": dict(search._trace_ls_seconds),
        "_bandit_gain": list(search._bandit_gain),
        "_bandit_time": list(search._bandit_time),
        "_bandit_region": search._bandit_region,
        "_bandit_clock": search._bandit_clock,
        "_bandit_mark": search._bandit_mark,
        "_share": search._share,
        "_allow": search._allow,
        "_allow_clock": search._allow_clock,
        "_mgain": dict(search._mgain),
        "_mtime": dict(search._mtime),
        "_mclock": search._mclock,
        "_mmark": search._mmark,
        "_share_trace": dict(search._share_trace),
        "_field": search._field,
        "_scale": search._scale,
        "_traj": None if search._traj is None else dict(search._traj),
        "_launches": list(search._launches),
        "_launch_version": search._launch_version,
        "_z_cache": search._z_cache,
        "_field_lams": list(search._field_lams),
        "_field_obs": list(search._field_obs),
        "_field_trace": dict(search._field_trace),
        "_cont_steps": search._cont_steps,
        "_cont_gains": search._cont_gains,
        "_last_gain": search._last_gain,
        "terminal_gate_state": (
            {"policy": search.moead.terminal_gate, "counts": dict(search.terminal_gate.counts)}
            if search.terminal_gate is not None
            else None
        ),
        "saved_search_timer_now": float(search.timer()),
    }


def _restore_search_state(search: LSV2Search, state: dict[str, Any], streams: RNGManager) -> None:
    """Restore ``LSV2Search`` and ``MoeadMixin`` internal fields into ``search``."""
    assert isinstance(search, MoeadMixin)
    search.config = state["search_config"]
    search.engine_config = state["engine_config"]
    search.search_start = state["search_start"]
    search.ls_seconds = state["ls_seconds"]
    search.polish_seconds = state["polish_seconds"]
    search.trajectories = state["trajectories"]
    search.frame = state["frame"]
    search.frame_id = state["frame_id"]
    search.steps_since_frame = state["steps_since_frame"]
    search.steps = list(state["steps"])
    search.polish_steps = list(state["polish_steps"])
    search.polish_reflow = state["polish_reflow"]
    search.polish_after_episode = state["polish_after_episode"]
    search.terminal_share = state["terminal_share"]
    search.terminal_seconds = state["terminal_seconds"]
    search.terminal_started = state["terminal_started"]
    search._terminal_done = set(state["_terminal_done"])
    search._terminal_signature = state["_terminal_signature"]
    search.terminal_proposal_budget = state["terminal_proposal_budget"]
    if state["terminal_selector_rule"] is not None:
        search.terminal_selector = TerminalSelector(state["terminal_selector_rule"])
        search.terminal_selector.high_next = bool(state["terminal_selector_high_next"])
    search.counts = dict(state["counts"])
    search.uniform_select_count = int(state["uniform_select_count"])
    if state["sampler_failures"] is not None:
        from geo_llm_scheduler.lsv2.frontier import SeedSampler

        search.sampler = SeedSampler(
            search.config.seed_rule,
            streams.stream("lsv2:seed"),
            discount=search.config.seed_discount,
            shares=search.config.flow_end_shares,
            failures=dict(state["sampler_failures"]),
        )
    search.bandit.window.clear()
    search.bandit.window.extend(state["bandit_window"])
    search.bandit.pulls = dict(state["bandit_pulls"])
    search.bandit.reward_sum = dict(state["bandit_reward_sum"])
    search.gate.history.clear()
    for seg, hist in state["gate_history"].items():
        search.gate.history[seg] = deque(hist, maxlen=search.gate.window)
    search.gate.skipped = dict(state["gate_skipped"])
    search.polish_selector = state["polish_selector"]
    search.reused_polish = state["reused_polish"]
    search.opportunity_selector = state["opportunity_selector"]

    search.moead = state["moead"]
    search._ready = bool(state["_ready"])
    search._rng = streams.stream("lsv2:moead") if search._ready else None
    if (search.moead.continuation == "random_extend" and search._ready) or state.get(
        "_extend_rng_active", False
    ):
        search._extend_rng = streams.stream("lsv2:extend")
    search._target_weight = state["_target_weight"]
    search._base_config = state["_base_config"]
    search._rate = {k: list(v) for k, v in state["_rate"].items()}
    search._rate_time = dict(state["_rate_time"])
    search._rate_clock = state["_rate_clock"]
    search._rate_ls_seconds = state["_rate_ls_seconds"]
    search._last_insertions = state["_last_insertions"]
    search.moead_counts = dict(state["moead_counts"])
    search._last_wide = state["_last_wide"]
    search._clock_offset = state["_clock_offset"]
    if state["_hv_frame_is_frame"] and search.frame is not None:
        search._hv_frame = search.frame
    else:
        search._hv_frame = state["_hv_frame"]
    search._hv_last = state["_hv_last"]
    search._trace = dict(state["_trace"])
    search._trace_rates = dict(state["_trace_rates"])
    search._trace_ls_seconds = dict(state["_trace_ls_seconds"])
    search._bandit_gain = list(state["_bandit_gain"])
    search._bandit_time = list(state["_bandit_time"])
    search._bandit_region = state["_bandit_region"]
    search._bandit_clock = state["_bandit_clock"]
    search._bandit_mark = state["_bandit_mark"]
    search._share = state["_share"]
    search._allow = state["_allow"]
    search._allow_clock = state["_allow_clock"]
    search._mgain = dict(state["_mgain"])
    search._mtime = dict(state["_mtime"])
    search._mclock = state["_mclock"]
    search._mmark = state["_mmark"]
    search._share_trace = dict(state["_share_trace"])
    search._field = state["_field"]
    search._scale = state["_scale"]
    search._traj = None if state["_traj"] is None else dict(state["_traj"])
    search._launches = list(state["_launches"])
    search._launch_version = state["_launch_version"]
    search._z_cache = state["_z_cache"]
    search._field_lams = list(state["_field_lams"])
    search._field_obs = list(state["_field_obs"])
    search._field_trace = dict(state["_field_trace"])
    search._cont_steps = state["_cont_steps"]
    search._cont_gains = state["_cont_gains"]
    search._last_gain = state["_last_gain"]
    if search.terminal_gate is not None and state["terminal_gate_state"] is not None:
        search.terminal_gate.counts.clear()
        search.terminal_gate.counts.update(state["terminal_gate_state"]["counts"])


def save_stage0a_checkpoint(
    path: Path,
    engine_state: dict[str, Any],
    controller: DynamicConfigController,
    fraction: float,
) -> Path:
    """Persist a complete verified restorable Stage 0A / Stage 0B mid-run snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gateway: EvaluationGateway = engine_state["gateway"]
    streams: RNGManager = engine_state["streams"]
    guided: GuidedVariation | None = getattr(controller.search, "guided", None)
    guided_state: dict[str, Any] | None = None
    if guided is not None:
        guided_now = guided.timer() if guided.options.timed else 0.0
        guided_state = {
            "options": guided.options,
            "slots": guided.slots,
            "cells": dict(guided.cells),
            "guided_bins": list(guided.guided_bins),
            "ordinary_bins": list(guided.ordinary_bins),
            "trace": dict(guided.trace),
            "rates_tau": guided.rates.tau,
            "rates_gain": dict(guided.rates.gain),
            "rates_seconds": dict(guided.rates.seconds),
            "rates_stamp": guided.rates.stamp,
            "saved_guided_elapsed": guided_now - guided.t0 if guided.options.timed else 0.0,
        }

    study_state: dict[str, Any] | None = None
    if controller.study_policy is not None:
        sp = controller.study_policy
        study_state = {
            "arm": sp.arm,
            "reference_seconds": sp.reference_seconds,
            "initial_context": sp.initial_context,
            "controller": sp.controller,
        }

    p_hash = controller.problem_hash or problem_sha256(gateway.problem)
    c_hash = controller.config_hash or config_sha256(controller.base_config)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "fraction": float(fraction),
        "identity": {
            "instance_id": controller.instance_id,
            "seed": int(streams.seed),
            "problem_sha256": p_hash,
            "calibration_sha256": controller.calibration_hash,
            "config_sha256": c_hash,
        },
        "base_config": controller.base_config,
        "seed": streams.seed,
        "rng_states": {name: rng.getstate() for name, rng in streams._streams.items()},
        "engine": {
            "generation": int(engine_state["generation"]),
            "cursor": int(engine_state["cursor"]),
            "order": list(engine_state["order"]),
            "processed": int(engine_state["processed"]),
            "stagnation": list(engine_state["stagnation"]),
            "elapsed": float(engine_state["elapsed"]),
            "observer_seconds": float(engine_state["observer_seconds"]),
            "population": list(engine_state["population"]),
            "controller": engine_state["controller"],
            "adaptive": engine_state["adaptive"],
            "trace": list(engine_state["trace"]),
        },
        "gateway": {
            "ideal": gateway.ideal,
            "counts": dict(gateway.counts),
            "seconds": dict(gateway.seconds),
            "exact_cap": gateway.exact_cap,
            "decode_cache_size": gateway.decode_cache_size,
            "audit_decode_cache": gateway.audit_decode_cache,
            "refine_class": gateway.refine_class,
            "refine_scales": getattr(gateway.refine, "scales", None) if gateway.refine else None,
            "decoded_items": list(gateway._decoded.items()),
            "archive_members": list(gateway.archive.members),
            "archive_attempts": gateway.archive.attempts,
            "archive_insertions": gateway.archive.insertions,
            "archive_peak_size": gateway.archive.peak_size,
        },
        "search": _serialize_search_state(controller.search),
        "guided": guided_state,
        "study": study_state,
        "outer_controller": {
            "active": controller.active,
            "policy": controller.policy,
            "online_frame": controller.online_frame,
            "s_floor": controller.s_floor,
            "s_floor_source": controller.s_floor_source,
            "h_start": controller.h_start,
            "denom": controller.denom,
            "window_index": controller.window_index,
            "window_start_elapsed": controller.window_start_elapsed,
            "window_start_hv": controller.window_start_hv,
            "window_slots": controller.window_slots,
            "main_settled": controller.main_settled,
            "final_settled": controller.final_settled,
            "main_end_hv": controller.main_end_hv,
            "final_hv": controller.final_hv,
            "windows": list(controller.windows),
            "commits": list(controller.commits),
            "poll_latencies_s": list(controller.poll_latencies_s),
            "decision_latencies_s": list(controller.decision_latencies_s),
            "handoff_latencies_s": list(controller.handoff_latencies_s),
            "init_frame_seconds": controller.init_frame_seconds,
            "final_settle_seconds": controller.final_settle_seconds,
            "checkpoint_dir": (
                str(controller.checkpoint_dir) if controller.checkpoint_dir is not None else None
            ),
            "checkpoint_fractions": list(controller.checkpoint_fractions),
            "checkpoint_tag": controller.checkpoint_tag,
            "instance_id": controller.instance_id,
            "saved_fractions": set(controller.saved_fractions),
            "saved_checkpoints": {k: str(v) for k, v in controller.saved_checkpoints.items()},
        },
    }
    if controller.probe_jobs is not None:
        payload["probe"] = {
            "catalog_sha256": probe_catalog_sha256(),
            "jobs": controller.probe_jobs,
            "measurements": controller.probe_measurements,
            "marks": controller.probe_marks,
        }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(path)
    from geo_llm_scheduler.experiments.campaign.support import atomic_json

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    atomic_json(path.with_suffix(".sha256.json"), {"sha256": digest})
    return path


def load_stage0a_checkpoint(path: Path) -> dict[str, Any]:
    """Load and validate schema version and identity block of a Stage 0A checkpoint."""
    with Path(path).open("rb") as fh:
        expected = json.loads(path.with_suffix(".sha256.json").read_text(encoding="utf-8"))[
            "sha256"
        ]
        if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
            raise ValueError("Checkpoint SHA256 mismatch")
        fh.seek(0)
        payload = pickle.load(fh)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Incompatible Stage 0A checkpoint schema version")
    if "identity" not in payload:
        raise ValueError("Checkpoint missing required identity block")
    ident = payload["identity"]
    config = payload["base_config"]
    if config_sha256(config) != ident["config_sha256"] or payload["seed"] != ident["seed"]:
        raise ValueError("Checkpoint internal config or seed mismatch")
    return payload


def resume_stage0a_from_checkpoint(
    problem: ProblemInstance,
    checkpoint_path: Path,
    calibration: dict,
    evidence: dict,
    *,
    instance_id: str | None = None,
    policy_override: OuterPolicy | None = None,
    suffix_replicate_seed: int | None = None,
    report_metric: dict[str, Any] | None = None,
    external_scale: float | None = None,
    clock: Callable[[], float] | None = None,
    search_timer: Callable[[], float] | None = None,
    guided_timer: Callable[[], float] | None = None,
    observer: Callable[[str, dict], None] | None = None,
    search_sink: Callable[[LSV2Search], None] | None = None,
    controller_sink: Callable[[DynamicConfigController], None] | None = None,
    save_future_checkpoints: bool = False,
    checkpoint_dir_override: Path | None = None,
    expected_seed: int | None = None,
    expected_fraction: float | None = None,
    expected_config_sha: str | None = None,
    probe: bool = False,
    stop_at_last_checkpoint: bool = False,
) -> RunResult:
    """Resume execution seamlessly from a saved Stage 0A / Stage 0B checkpoint.

    Verifies problem/calibration/instance identity before constructing solver objects,
    restores LRU/frame/RNG state with linked pausable clocks, cleanly seals and
    re-anchors windows on ``policy_override`` branching, and supports deriving fresh
    independent paired solver streams via ``suffix_replicate_seed``.
    """
    wall_resume_start = perf_counter()
    payload = load_stage0a_checkpoint(checkpoint_path)
    probe_data = payload.get("probe")
    if probe != (probe_data is not None) or (
        probe_data is not None
        and (
            probe_data["catalog_sha256"] != probe_catalog_sha256()
            or probe_data["jobs"] != len(problem.jobs)
        )
    ):
        raise ValueError("Checkpoint action catalogue mismatch")
    if stop_at_last_checkpoint and not (probe and save_future_checkpoints):
        raise ValueError("Stopping requires probe prefix continuation")
    templates = STAGE0B_TEMPLATES if probe else TRACK1_TEMPLATES
    if expected_seed is not None and expected_seed != payload["identity"]["seed"]:
        raise ValueError("Checkpoint parent seed mismatch")
    if expected_fraction is not None and expected_fraction != payload["fraction"]:
        raise ValueError("Checkpoint fraction mismatch")
    if (
        expected_config_sha is not None
        and expected_config_sha != payload["identity"]["config_sha256"]
    ):
        raise ValueError("Checkpoint config SHA mismatch")
    ident = payload["identity"]
    if problem_sha256(problem) != ident["problem_sha256"]:
        raise ValueError("Checkpoint identity mismatch: problem instance SHA256 does not match")
    if calibration_sha256(calibration) != ident["calibration_sha256"]:
        raise ValueError("Checkpoint identity mismatch: calibration SHA256 does not match")
    if instance_id is not None and instance_id != ident["instance_id"]:
        raise ValueError(
            f"Checkpoint identity mismatch: expected instance_id={instance_id!r}, got {ident['instance_id']!r}"
        )

    base_config: Config = payload["base_config"]
    srch_data = payload["search"]
    eng_data = payload["engine"]
    oc_data = payload["outer_controller"]

    if save_future_checkpoints and (
        suffix_replicate_seed is not None or policy_override is not None
    ):
        raise ValueError("Future prefix checkpoints require unbranched continuation")
    if suffix_replicate_seed is None:
        streams = RNGManager(int(payload["seed"]))
        for name, st in payload["rng_states"].items():
            rng = Random(0)
            rng.setstate(st)
            streams._streams[name] = rng
    else:
        streams = RNGManager(suffix_replicate_seed)
        # Pre-populate the saved stream names deterministically from suffix_replicate_seed
        # while any new lazily created streams derive from the same suffix seed.
        for name in sorted(payload["rng_states"]):
            streams.stream(name)
        streams.stream("outer_bandit")

    gw_data = payload["gateway"]
    archive = Archive()
    archive.members = list(gw_data["archive_members"])
    archive.attempts = int(gw_data["archive_attempts"])
    archive.insertions = int(gw_data["archive_insertions"])
    archive.peak_size = int(gw_data["archive_peak_size"])
    archive._reconcile_identities()

    gateway = EvaluationGateway(
        problem,
        archive,
        gw_data["exact_cap"],
        gw_data["decode_cache_size"],
    )
    gateway.ideal = gw_data["ideal"]
    gateway.counts.update(gw_data["counts"])
    gateway.seconds.update(gw_data["seconds"])
    gateway.audit_decode_cache = bool(gw_data["audit_decode_cache"])
    gateway.refine_class = int(gw_data["refine_class"])
    gateway._decoded = OrderedDict(gw_data["decoded_items"])

    eng_clk, srch_clk, guid_clk, linked_clocks = _build_linked_clocks(
        clock,
        search_timer,
        guided_timer,
        offset=float(eng_data["elapsed"]),
    )
    for linked in linked_clocks:
        linked.pause()

    restore_overhead = 0.0

    def ready() -> None:
        nonlocal restore_overhead
        for linked in linked_clocks:
            linked.resume()
        restore_overhead = eng_clk.paused_seconds

    srch_delta = float(srch_data["saved_search_timer_now"]) - srch_clk()

    def _srch_timer() -> float:
        return srch_clk() + srch_delta

    effective_srch_timer: Callable[[], float] = srch_clk if srch_delta == 0.0 else _srch_timer

    active_snap: ActiveSnapshot = oc_data["active"]
    base_spec = templates[active_snap.template_id]
    search = make_ls_s1_search(base_spec, base_config, calibration, timer=effective_srch_timer)
    _restore_search_state(search, srch_data, streams)
    assert isinstance(search, MoeadMixin)
    moead_search: MoeadMixin = search
    if moead_search.moead.refine is not None and gw_data["refine_scales"] is not None:
        gateway.refine = DecoderRefiner(
            problem, moead_search.moead.refine, gw_data["refine_scales"]
        )
    search.timer = effective_srch_timer
    if search_sink is not None:
        search_sink(search)

    guided: GuidedVariation | None = None
    g_data = payload["guided"]
    if g_data is not None:
        guided = GuidedVariation(
            base_config,
            g_data["options"],
            gain_probe=search.last_gain,
            terminal_probe=search.in_terminal,
            timer=guid_clk,
        )
        if guided.options.timed:
            guided.t0 = float(guid_clk()) - float(g_data["saved_guided_elapsed"])
        guided.slots = int(g_data["slots"])
        guided.cells = dict(g_data["cells"])
        guided.guided_bins = list(g_data["guided_bins"])
        guided.ordinary_bins = list(g_data["ordinary_bins"])
        guided.trace = dict(g_data["trace"])
        guided.rates = PathRates(
            tau=float(g_data["rates_tau"]),
            gain=dict(g_data["rates_gain"]),
            seconds=dict(g_data["rates_seconds"]),
            stamp=float(g_data["rates_stamp"]),
        )
        guided._gateway = gateway
        search.guided = guided  # type: ignore[attr-defined]

    study: StudyPolicy | None = None
    st_data = payload["study"]
    if st_data is not None:
        study = StudyPolicy(st_data["arm"], float(st_data["reference_seconds"]))
        study.initial_context = st_data["initial_context"]
        study.controller = st_data["controller"]
        if study.controller is not None:
            exported = eng_data["controller"]
            for field_name in ("q", "visits", "updates", "selections"):
                setattr(exported, field_name, getattr(study.controller, field_name))

    policy: OuterPolicy = policy_override if policy_override is not None else oc_data["policy"]
    ckpt_dir = (
        checkpoint_dir_override
        if checkpoint_dir_override is not None
        else (
            Path(oc_data["checkpoint_dir"])
            if save_future_checkpoints and oc_data.get("checkpoint_dir") is not None
            else None
        )
    )
    ckpt_fracs = (
        tuple(float(f) for f in oc_data.get("checkpoint_fractions", ()))
        if save_future_checkpoints
        else ()
    )
    controller = DynamicConfigController(
        policy,
        search,
        base_config,
        s_floor=float(oc_data["s_floor"]),
        s_floor_source=str(oc_data.get("s_floor_source", "checkpoint")),
        linked_clocks=linked_clocks,
        checkpoint_dir=ckpt_dir,
        checkpoint_fractions=ckpt_fracs,
        checkpoint_tag=str(oc_data.get("checkpoint_tag", "s0_p0_ls1")),
        instance_id=str(ident["instance_id"]),
        calibration_hash=str(ident["calibration_sha256"]),
        problem_hash=str(ident["problem_sha256"]),
        config_hash=str(ident["config_sha256"]),
        study_policy=study,
        probe_jobs=len(problem.jobs) if probe else None,
        stop_at_last_checkpoint=stop_at_last_checkpoint,
    )
    controller.active = active_snap
    controller.search.engine_config = replace(
        controller.search.engine_config, replacement_cap=controller.active.replacement_cap
    )
    if probe:
        controller.install_probe_fields()
        assert probe_data is not None
        controller.probe_measurements = probe_data["measurements"]
        controller.probe_marks = probe_data["marks"]
    controller.online_frame = oc_data["online_frame"]
    controller.h_start = oc_data["h_start"]
    controller.denom = oc_data["denom"]
    controller.window_index = int(oc_data["window_index"])
    controller.window_start_elapsed = (
        None if oc_data["window_start_elapsed"] is None else float(oc_data["window_start_elapsed"])
    )
    controller.window_start_hv = float(oc_data["window_start_hv"])
    controller.window_slots = int(oc_data["window_slots"])
    controller.main_settled = bool(oc_data["main_settled"])
    controller.final_settled = bool(oc_data["final_settled"])
    controller.main_end_hv = oc_data["main_end_hv"]
    controller.final_hv = oc_data["final_hv"]
    controller.windows = list(oc_data["windows"])
    controller.commits = list(oc_data["commits"])
    controller.poll_latencies_s = list(oc_data.get("poll_latencies_s", []))
    controller.decision_latencies_s = list(oc_data.get("decision_latencies_s", []))
    controller.handoff_latencies_s = list(oc_data.get("handoff_latencies_s", []))
    controller.init_frame_seconds = float(oc_data.get("init_frame_seconds", 0.0))
    controller.final_settle_seconds = float(oc_data.get("final_settle_seconds", 0.0))
    controller.saved_fractions = (
        set(oc_data["saved_fractions"]) if save_future_checkpoints else set()
    )
    controller.saved_checkpoints = (
        {float(k): Path(v) for k, v in oc_data.get("saved_checkpoints", {}).items()}
        if save_future_checkpoints
        else {}
    )
    controller.bind_streams(streams)

    if policy_override is not None:
        branch_elapsed = float(eng_data["elapsed"])
        if controller.online_frame is not None and controller.denom is not None:
            start_el = (
                0.0 if controller.window_start_elapsed is None else controller.window_start_elapsed
            )
            if controller.window_slots > 0 or branch_elapsed > start_el:
                _, _, branch_hv = controller._close_current_window(
                    gateway, branch_elapsed, "branch_seal"
                )
                controller.window_index += 1
            else:
                branch_hv = controller.current_hv(gateway)
            controller.window_start_elapsed = branch_elapsed
            controller.window_start_hv = branch_hv
            controller.window_slots = 0
            controller.main_settled = False
            controller.final_settled = False
        if isinstance(policy_override, ScriptedSwitchPolicy):
            policy_override.first_window = controller.window_index
        nxt_tpl = policy_override.select_initial()
        controller.commit_snapshot(nxt_tpl, branch_elapsed, "branch_start")
        if probe:
            controller.probe_start = controller.probe_measurements.read(gateway, search)

    controller._resumed_guard = (int(eng_data["generation"]), int(eng_data["cursor"]))
    search.on_terminal_enter = controller.on_terminal_enter

    if controller_sink is not None:
        controller_sink(controller)

    def rebind_candidate_sink(
        observe_candidate: Callable[[Candidate], None] | None,
    ) -> Callable[[Candidate], None] | None:
        needs_moead_sink = (
            moead_search.moead.seed_mode in HV_MODES
            or moead_search.moead.trace
            or moead_search.moead.share_mode == "equimarginal"
        )
        if not moead_search._ready or not needs_moead_sink:
            return observe_candidate

        def combined_sink(candidate: Candidate) -> None:
            moead_search._on_candidate(candidate, gateway)
            if observe_candidate is not None:
                observe_candidate(candidate)

        return combined_sink

    def observe(event: str, data: dict) -> None:
        if event == "offspring":
            controller.on_slot_complete()
        if probe:
            controller.probe_event(event, data)
        if observer is not None:
            observer(event, data)

    resume_bundle: dict[str, Any] = {
        **eng_data,
        "on_ready": ready,
        "streams": streams,
        "gateway": gateway,
        "rebind_candidate_sink": rebind_candidate_sink,
    }
    result = run(
        problem,
        base_config,
        observer=observe,
        retain_trace=False,
        trajectory_override=study,
        offspring_transform=PolishPostprocess("BILL_MOEAD"),
        interleave=search,
        guided_offspring=guided,
        ordinary_path=guided.ordinary if guided is not None else None,
        offspring_factory=controller.make_offspring_factory(),
        replacement_sorter=controller.make_replacement_sorter(),
        clock=eng_clk,
        pre_interleave=controller.pre_interleave,
        replacement_cap_provider=controller.current_replacement_cap,
        slot_neighborhoods=controller.current_neighborhoods if probe else None,
        resume_state=resume_bundle,
    )
    controller.settle_final(result.gateway, result.elapsed)
    wall_resume_total = perf_counter() - wall_resume_start
    ext_report = compute_external_report(
        result.archive, report_metric, external_scale=external_scale
    )
    evidence.update(
        final_rng_sha256=hashlib.sha256(_canonical_json_bytes(streams.snapshot())).hexdigest(),
        resumed_from=str(checkpoint_path),
        resumed_fraction=payload["fraction"],
        checkpoint_identity=ident,
        suffix_replicate_seed=suffix_replicate_seed,
        outer_controller=controller.summary(),
        **(
            {
                "probe_start": controller.probe_start,
                "probe_end": controller.probe_end,
                "probe_end_front": controller.probe_end_front,
            }
            if probe
            else {}
        ),
        external_report=ext_report,
        timing={
            "solver_seconds": result.elapsed,
            "checkpoint_io_clock_seconds": eng_clk.paused_seconds - restore_overhead,
            "checkpoint_io_wall_seconds": controller.checkpoint_io_wall_seconds,
            "wall_seconds_since_resume": wall_resume_total,
            "suffix_solver_seconds": result.elapsed - float(eng_data["elapsed"]),
            "restore_setup_clock_seconds": restore_overhead,
        },
        ls_s1_audit=audit_ls_s1(search, streams),
        status="local_execution",
    )
    return result


# ---------------- Unified Stage 0A & reference runners ----------------


def run_static_ls_s1_reference(
    problem: ProblemInstance,
    template_id: str,
    seed: int,
    seconds: float,
    calibration: dict,
    evidence: dict,
    *,
    report_metric: dict[str, Any] | None = None,
    external_scale: float | None = None,
    observer: Callable[[str, dict], None] | None = None,
    search_sink: Callable[[LSV2Search], None] | None = None,
    generations: int | None = None,
    clock: Callable[[], float] | None = None,
    search_timer: Callable[[], float] | None = None,
    guided_timer: Callable[[], float] | None = None,
) -> RunResult:
    """Static ``LS-S1`` reference runner for locked ``P0 / P1 / P2`` (equivalence ground truth)."""
    if template_id not in TRACK1_TEMPLATES:
        raise ValueError(f"Unknown Track I template: {template_id!r}")
    spec = TRACK1_TEMPLATES[template_id]
    config = spec.engine_config(seed, seconds)
    if generations is not None:
        config = replace(config, generations=generations)
    eng_clk, srch_clk, guid_clk, _ = _build_linked_clocks(clock, search_timer, guided_timer)
    search = make_ls_s1_search(spec, config, calibration, timer=srch_clk)
    assert isinstance(search, MoeadMixin)
    if search_sink is not None:
        search_sink(search)
    options = s4_moead.guided_options(V4_BASE)
    assert options is not None
    guided = GuidedVariation(
        config,
        options,
        gain_probe=search.last_gain,
        terminal_probe=search.in_terminal,
        timer=guid_clk,
    )
    search.guided = guided  # type: ignore[attr-defined]
    study = StudyPolicy("BILL_PERMUTED", 1.0)
    factory = v4_initializer(problem, config, spec, evidence)

    def initialize(gateway: EvaluationGateway, streams: RNGManager) -> list[Candidate]:
        members = factory(gateway, streams)
        study.initial_context = NormalizationContext(gateway.ideal, maximum(members))
        return members

    ref_streams: list[RNGManager] = []

    def observe(event: str, data: dict) -> None:
        if event == "initialization":
            ref_streams.append(data["streams"])
            study.learner(data["controller"], config)
        if observer is not None:
            observer(event, data)

    def sort_replacements(
        pop: list[Candidate],
        child: Candidate,
        neighbors: tuple[int, ...],
        lambdas: tuple[tuple[float, float], ...],
        context: NormalizationContext,
    ) -> tuple[int, ...]:
        return order_replacements(pop, child, neighbors, lambdas, context, spec.replacement_order)

    def static_offspring(
        population: list[Candidate],
        birth: int,
        neighbors: tuple[int, ...],
        cfg: Config,
        gateway: EvaluationGateway,
        streams: RNGManager,
        *,
        observer: Callable[[str, dict], None] | None = None,
        global_pool: tuple[int, ...] | None = None,
    ) -> Candidate:
        from geo_llm_scheduler.experiments.component_search_v4 import offspring_factory

        return offspring_factory(spec)(
            population,
            birth,
            neighbors,
            cfg,
            gateway,
            streams,
            observer=observer,
            global_pool=global_pool,
        )

    result = run(
        problem,
        config,
        initializer=initialize,
        observer=observe,
        retain_trace=False,
        trajectory_override=study,
        offspring_transform=PolishPostprocess("BILL_MOEAD"),
        interleave=search,
        guided_offspring=guided,
        ordinary_path=guided.ordinary,
        offspring_factory=static_offspring,
        replacement_sorter=None if spec.replacement_order == "random" else sort_replacements,
        clock=eng_clk,
    )
    ext_report = compute_external_report(
        result.archive, report_metric, external_scale=external_scale
    )
    evidence.update(
        template_id=template_id,
        components=asdict(spec),
        external_report=ext_report,
        ls_s1_audit=audit_ls_s1(search, ref_streams[0] if ref_streams else None),
        status="local_execution",
    )
    return result


def run_stage0a_arm(
    problem: ProblemInstance,
    arm: Literal["S0-Def", "S0-77-OldLS", "S0-P0-LS1", "S0-AS-LS1", "S0-Bandit-LS1"] | str,
    seed: int,
    seconds: float,
    calibration: dict,
    evidence: dict,
    *,
    instance_id: str = "instance",
    selector: Stage0AInstanceSelector | None = None,
    policy_override: OuterPolicy | None = None,
    report_metric: dict[str, Any] | None = None,
    external_scale: float | None = None,
    s_floor: float = 1e-6,
    s_floor_source: str = "default_fallback",
    tau_min: float = 15.0,
    checkpoint_dir: Path | None = None,
    checkpoint_fractions: tuple[float, ...] = (),
    checkpoint_tag: str = "s0_p0_ls1",
    generations: int | None = None,
    clock: Callable[[], float] | None = None,
    search_timer: Callable[[], float] | None = None,
    guided_timer: Callable[[], float] | None = None,
    observer: Callable[[str, dict], None] | None = None,
    search_sink: Callable[[LSV2Search], None] | None = None,
    controller_sink: Callable[[DynamicConfigController], None] | None = None,
    probe: bool = False,
    stop_at_last_checkpoint: bool = False,
    initialization_override: str | None = None,
    guided_attempt_observer: Callable[..., None] | None = None,
) -> RunResult:
    """Execute any declared Stage 0A arm locally under unified ``LS-S1``/``Q1`` boundaries."""
    if arm not in STAGE0A_ARMS:
        raise ValueError(f"Unknown Stage 0A arm: {arm!r}")

    if probe and (arm != "S0-P0-LS1" or policy_override is None):
        raise ValueError("Probe requires the explicit LS-S1 scripted arm")
    if stop_at_last_checkpoint and not (probe and checkpoint_dir and checkpoint_fractions):
        raise ValueError("Stopping requires sealed probe checkpoints")
    eng_clk, srch_clk, guid_clk, linked_clocks = _build_linked_clocks(
        clock, search_timer, guided_timer
    )
    wall_start = perf_counter()

    if arm in ("S0-Def", "S0-77-OldLS"):
        spec = Components() if arm == "S0-Def" else TEMPLATE_77
        config = spec.engine_config(seed, seconds)
        if generations is not None:
            config = replace(config, generations=generations)
        search = s4_moead.make_search(V4_BASE, config, calibration)
        assert isinstance(search, MoeadMixin)
        search.timer = srch_clk
        search.config = replace(search.config, budget=spec.ls_width, trajectory_steps=spec.ls_depth)
        search.terminal_proposal_budget = 3
        search.terminal_selector = TerminalSelector(spec.terminal_target_order)
        if search_sink is not None:
            search_sink(search)
        options = s4_moead.guided_options(V4_BASE)
        assert options is not None
        guided = GuidedVariation(
            config,
            options,
            gain_probe=search.last_gain,
            terminal_probe=search.in_terminal,
            timer=guid_clk,
        )
        search.guided = guided  # type: ignore[attr-defined]
        study = StudyPolicy("BILL_PERMUTED", 1.0)
        factory = v4_initializer(problem, config, spec, evidence)

        def initialize_legacy(gateway: EvaluationGateway, streams: RNGManager) -> list[Candidate]:
            members = factory(gateway, streams)
            study.initial_context = NormalizationContext(gateway.ideal, maximum(members))
            return members

        def observe_legacy(event: str, data: dict) -> None:
            if event == "initialization":
                study.learner(data["controller"], config)
            if observer is not None:
                observer(event, data)

        from geo_llm_scheduler.experiments.component_search_v4 import offspring_factory

        def sort_legacy(
            pop: list[Candidate],
            child: Candidate,
            neighbors: tuple[int, ...],
            lambdas: tuple[tuple[float, float], ...],
            context: NormalizationContext,
        ) -> tuple[int, ...]:
            return order_replacements(
                pop, child, neighbors, lambdas, context, spec.replacement_order
            )

        result = run(
            problem,
            config,
            initializer=initialize_legacy,
            observer=observe_legacy,
            retain_trace=False,
            trajectory_override=study,
            offspring_transform=PolishPostprocess("BILL_MOEAD"),
            interleave=search,
            guided_offspring=guided,
            ordinary_path=guided.ordinary,
            offspring_factory=offspring_factory(spec),
            replacement_sorter=None if spec.replacement_order == "random" else sort_legacy,
            clock=eng_clk,
        )
        wall_total = perf_counter() - wall_start
        ext_report = compute_external_report(
            result.archive, report_metric, external_scale=external_scale
        )
        evidence.update(
            arm=arm,
            instance_id=instance_id,
            components=asdict(spec),
            external_report=ext_report,
            timing={
                "solver_seconds": result.elapsed,
                "checkpoint_io_clock_seconds": 0.0,
                "checkpoint_io_wall_seconds": 0.0,
                "wall_seconds_total": wall_total,
            },
            status="local_execution",
        )
        return result

    # LS-S1 arms: S0-P0-LS1, S0-AS-LS1, S0-Bandit-LS1
    as_meta: dict[str, Any] | None = None
    initial_elapsed = 0.0
    if policy_override is not None:
        policy = policy_override
    elif arm == "S0-P0-LS1":
        policy = StaticTemplatePolicy("P0")
    elif arm == "S0-AS-LS1":
        if selector is None:
            raise ValueError("S0-AS-LS1 requires a fitted Stage0AInstanceSelector")
        t_as_wall0 = perf_counter()
        t_as_clk0 = eng_clk()
        chosen = selector.select_arm(problem)
        as_clk_s = max(0.0, eng_clk() - t_as_clk0)
        as_wall_s = perf_counter() - t_as_wall0
        initial_elapsed = as_clk_s
        as_meta = {
            "selected_template": chosen,
            "inference_clock_seconds": as_clk_s,
            "inference_wall_seconds": as_wall_s,
        }
        policy = StaticTemplatePolicy(chosen)
    else:
        policy = OuterRateBandit(tau_min=tau_min, epsilon=0.15, budget_seconds=seconds)

    init_tpl = policy.select_initial()
    templates = STAGE0B_TEMPLATES if probe else TRACK1_TEMPLATES
    init_spec = templates[init_tpl]
    base_config = init_spec.engine_config(seed, seconds)
    if generations is not None:
        base_config = replace(base_config, generations=generations)
    search = make_ls_s1_search(init_spec, base_config, calibration, timer=srch_clk)
    assert isinstance(search, MoeadMixin)
    if search_sink is not None:
        search_sink(search)
    options = s4_moead.guided_options(V4_BASE)
    assert options is not None
    guided = GuidedVariation(
        base_config,
        options,
        gain_probe=search.last_gain,
        terminal_probe=search.in_terminal,
        timer=guid_clk,
    )
    search.guided = guided  # type: ignore[attr-defined]
    guided.attempt_observer = guided_attempt_observer
    study = StudyPolicy("BILL_PERMUTED", 1.0)
    controller = DynamicConfigController(
        policy,
        search,
        base_config,
        s_floor=s_floor,
        s_floor_source=s_floor_source,
        linked_clocks=linked_clocks,
        checkpoint_dir=checkpoint_dir,
        checkpoint_fractions=checkpoint_fractions,
        checkpoint_tag=checkpoint_tag,
        instance_id=instance_id,
        calibration_hash=calibration_sha256(calibration),
        problem_hash=problem_sha256(problem),
        config_hash=config_sha256(base_config),
        study_policy=study,
        probe_jobs=len(problem.jobs) if probe else None,
        stop_at_last_checkpoint=stop_at_last_checkpoint,
    )
    search.on_terminal_enter = controller.on_terminal_enter
    if controller_sink is not None:
        controller_sink(controller)
    init_recipe = (
        replace(init_spec, initialization="current_bill4")
        if initialization_override == "current_bill4"
        else init_spec
    )
    if initialization_override not in (None, "current_bill4"):
        raise ValueError("Unknown research initialization override")
    factory = v4_initializer(problem, base_config, init_recipe, evidence)

    def initialize(gateway: EvaluationGateway, streams: RNGManager) -> list[Candidate]:
        controller.bind_streams(streams)
        members = factory(gateway, streams)
        study.initial_context = NormalizationContext(gateway.ideal, maximum(members))
        controller.initialize_frame(gateway)
        return members

    run_streams: list[RNGManager] = []

    def observe(event: str, data: dict) -> None:
        if event == "initialization":
            run_streams.append(data["streams"])
            study.learner(data["controller"], base_config)
        elif event == "offspring":
            controller.on_slot_complete()
        if probe:
            controller.probe_event(event, data)
        if observer is not None:
            observer(event, data)

    result = run(
        problem,
        base_config,
        initializer=initialize,
        observer=observe,
        retain_trace=False,
        trajectory_override=study,
        offspring_transform=PolishPostprocess("BILL_MOEAD"),
        interleave=search,
        guided_offspring=guided,
        ordinary_path=guided.ordinary,
        offspring_factory=controller.make_offspring_factory(),
        replacement_sorter=controller.make_replacement_sorter(),
        clock=eng_clk,
        pre_interleave=controller.pre_interleave,
        replacement_cap_provider=controller.current_replacement_cap,
        slot_neighborhoods=controller.current_neighborhoods if probe else None,
        initial_elapsed=initial_elapsed,
    )
    controller.settle_final(result.gateway, result.elapsed)
    wall_total = perf_counter() - wall_start
    ext_report = compute_external_report(
        result.archive, report_metric, external_scale=external_scale
    )
    summary = controller.summary()
    if as_meta is not None:
        summary["total_telemetry_ms"] += as_meta["inference_wall_seconds"] * 1000
    evidence.update(
        arm=arm,
        instance_id=instance_id,
        final_rng_sha256=hashlib.sha256(
            _canonical_json_bytes(run_streams[0].snapshot())
        ).hexdigest(),
        selected_initial_template=init_tpl,
        as_selection=as_meta,
        outer_controller=summary,
        external_report=ext_report,
        timing={
            "solver_seconds": result.elapsed,
            "checkpoint_io_clock_seconds": eng_clk.paused_seconds,
            "checkpoint_io_wall_seconds": controller.checkpoint_io_wall_seconds,
            "wall_seconds_total": wall_total,
        },
        ls_s1_audit=audit_ls_s1(search, run_streams[0] if run_streams else None),
        status="local_execution",
    )
    return result


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "LS_S1_OPERATORS",
    "STAGE0A_ARMS",
    "STAGE0A_BUDGETS",
    "STAGE0A_DIAGNOSTIC_INSTANCES",
    "STAGE0A_DIAG_SEEDS",
    "STAGE0A_LABELING_INSTANCES",
    "STAGE0A_LABEL_SEED",
    "STAGE0A_NON_INFERIORITY_EPS",
    "STATIC_FEATURE_NAMES",
    "TEMPLATE_77",
    "TRACK1_ORDER",
    "TRACK1_TEMPLATES",
    "TRACK2_ORDER",
    "TRACK2_TEMPLATES",
    "ActiveSnapshot",
    "DynamicConfigController",
    "OuterPolicy",
    "OuterRateBandit",
    "PausableClock",
    "ScriptedSwitchPolicy",
    "Stage0AInstanceSelector",
    "StaticTemplatePolicy",
    "audit_ls_s1",
    "calibration_sha256",
    "compute_external_report",
    "config_sha256",
    "estimate_s_floor_from_labeling",
    "extract_static_instance_features",
    "instance_family",
    "load_stage0a_checkpoint",
    "make_ls_s1_search",
    "problem_sha256",
    "resume_stage0a_from_checkpoint",
    "run_stage0a_arm",
    "run_static_ls_s1_reference",
    "save_stage0a_checkpoint",
    "verify_stage0a_disjointness",
    "verify_stage0a_p0_checkpoints",
]
