"""Isolated PDCS DualPulse wrapper bound to CoalitionSearch."""

from __future__ import annotations

from typing import Any

from geo_llm_scheduler.lsv2.shadow_lp.oneb import oneb
from geo_llm_scheduler.lsv2.shadow_lp.pulse import LONG_OPPORTUNITIES
from geo_llm_scheduler.lsv2.shadow_lp.pulse import DualPulse as _BaseDualPulse
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain

from ..protocol import ARMS
from .coalition import CoalitionSearch


class DualPulse(_BaseDualPulse):
    """Explicit pulse clock wired to the research CoalitionSearch constructor."""

    def _default_coalition_search(self, domain: SpatialDomain) -> CoalitionSearch:
        return CoalitionSearch(domain, self.rng)

    def _solve_oneb(self, *args: Any, **kwargs: Any) -> Any:
        return oneb(*args, **kwargs)


__all__ = ["ARMS", "DualPulse", "LONG_OPPORTUNITIES", "oneb"]
