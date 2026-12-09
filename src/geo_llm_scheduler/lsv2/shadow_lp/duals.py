"""Signed local dual extraction for certified fixed-order 1B event cells."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any

from geo_llm_scheduler.domain.models import EvaluationResult
from geo_llm_scheduler.evaluation.exact import tied_peaks


@dataclass(frozen=True)
class DualMap:
    """Signed local RHS derivatives from one certified event cell."""

    peak_duals: Mapping[tuple[int, int], float]
    peak_residuals: Mapping[tuple[int, int], float]
    active_peaks: tuple[tuple[int, int], ...]
    slack_zero_windows: tuple[tuple[int, int], ...]
    flow_dual: float
    flow_residual: float
    is_timing_saturated: bool
    trust_flags: frozenset[str]

    def as_dict(self) -> dict[str, Any]:
        """Return a portable, JSON-compatible diagnostic."""
        return {
            "peak_rows": [
                [r, w, v, self.peak_residuals[r, w]] for (r, w), v in self.peak_duals.items()
            ],
            "active_peaks": self.active_peaks,
            "slack_zero_windows": self.slack_zero_windows,
            "flow_dual": self.flow_dual,
            "flow_residual": self.flow_residual,
            "is_timing_saturated": self.is_timing_saturated,
            "trust_flags": sorted(self.trust_flags),
        }


def extract_duals(
    fit: Any,
    labels: Sequence[tuple[Hashable, ...]],
    evaluation: EvaluationResult,
    bill_gain: float,
    corner: str | None = None,
) -> DualMap:
    """Read the existing solver result, using exact peaks to exclude padded windows."""
    rows: dict[tuple[int, int], float] = {}
    residuals: dict[tuple[int, int], float] = {}
    active: set[tuple[int, int]] = set()
    slack: list[tuple[int, int]] = []
    flow: float | None = None
    flow_residual: float | None = None
    flags = {corner} if corner is not None else set()
    for r, window_row in enumerate(evaluation.windows):
        if not window_row:
            continue
        peaks = tied_peaks(window_row)
        active.update((r, w) for w in peaks)
        if len(peaks) > 1:
            flags.add("tied_peak")
    for label, marginal, residual in zip(
        labels, fit.ineqlin.marginals, fit.ineqlin.residual, strict=True
    ):
        value, gap = float(marginal), float(residual)
        if not isfinite(value) or not isfinite(gap):
            raise ValueError("Non-finite LP diagnostic")
        if label[0] == "IV_peak":
            key = int(str(label[1])), int(str(label[2]))
            rows[key] = value
            residuals[key] = gap
            if abs(value) <= 1e-9 and gap > 1e-8:
                slack.append(key)
        elif label == ("flow",):
            flow, flow_residual = value, gap
    if flow is None or flow_residual is None:
        raise ValueError("LP has no labeled Flow row")
    return DualMap(
        MappingProxyType(rows),
        MappingProxyType(residuals),
        tuple(sorted(active)),
        tuple(slack),
        flow,
        flow_residual,
        abs(flow) <= 1e-9 and bill_gain <= 1e-7,
        frozenset(flags),
    )
