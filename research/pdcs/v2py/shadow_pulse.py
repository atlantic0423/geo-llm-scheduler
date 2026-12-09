"""Isolated PDCS ShadowPulse wrapper bound to CoalitionSearch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from geo_llm_scheduler.domain.models import Candidate
from geo_llm_scheduler.lsv2.shadow_lp.oneb import oneb
from geo_llm_scheduler.lsv2.shadow_lp.pulse import (
    BLOCK_CORNERS,
    LONG_OPPORTUNITIES,
    Root,
    block_queue,
    witness_id,
)
from geo_llm_scheduler.lsv2.shadow_lp.pulse import ShadowPulse as _BaseShadowPulse
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain

from .coalition import CoalitionSearch
from .pulse import DualPulse


class ShadowPulse(_BaseShadowPulse, DualPulse):
    """ShadowPulse with research CoalitionSearch support and patchable module hooks."""

    def _default_coalition_search(self, domain: SpatialDomain) -> Any:
        return CoalitionSearch(domain, self.rng)

    def _build_block_queue(
        self, members: Sequence[Candidate], initial_min_flow: float, index: int
    ) -> list[Root]:
        return block_queue(members, initial_min_flow, index)

    def _solve_oneb(self, *args: Any, **kwargs: Any) -> Any:
        return oneb(*args, **kwargs)


__all__ = [
    "BLOCK_CORNERS",
    "LONG_OPPORTUNITIES",
    "CoalitionSearch",
    "DualPulse",
    "Root",
    "ShadowPulse",
    "block_queue",
    "oneb",
    "witness_id",
]
