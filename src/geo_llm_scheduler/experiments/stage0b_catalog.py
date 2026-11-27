"""Frozen Stage 0B-v2 treatments, under one M1 initialization and terminal policy."""

from dataclasses import replace
from types import MappingProxyType

from geo_llm_scheduler.experiments.component_search_v4 import Components

_BASE = Components(initialization="quality_diversity_pool", terminal_target_order="crowding_first")
_W1 = (0.6, 0.2, 0.2)
_W2 = (0.2, 0.6, 0.2)
_W3 = (0.2, 0.2, 0.6)

STAGE0B_TEMPLATES = MappingProxyType(
    {
        "M0": _BASE,
        "M1": replace(
            _BASE,
            neighborhood=10,
            neighbor_probability=1.0,
            parents="tournament2",
            crossover="independent_masks",
            crossover_probability=0.7,
            mutation_probability=0.4,
            order_mutation="block2_insert",
            cross_region_mutation="tou_proxy",
            mutation_weights=_W2,
            replacement_order="fixed",
            replacement_cap=3,
            ls_width=6,
            ls_depth=1,
        ),
        "M2": replace(
            _BASE,
            neighborhood=30,
            neighbor_probability=0.7,
            parents="diverse_partner",
            crossover="segment_fill",
            crossover_probability=1.0,
            order_mutation="insert",
            within_region_mutation="swap_job_paths",
            mutation_weights=_W1,
            replacement_order="direction_match",
            replacement_cap=1,
            ls_width=6,
            ls_depth=1,
        ),
        "M3": replace(
            _BASE,
            neighbor_probability=0.7,
            parents="diverse_partner",
            crossover="independent_masks",
            mutation_probability=0.4,
            order_mutation="block2_insert",
            within_region_mutation="paired_phases",
            cross_region_mutation="load_proxy",
            mutation_weights=_W3,
            replacement_order="improvement_first",
        ),
        "M4": replace(
            _BASE,
            neighborhood=10,
            neighbor_probability=1.0,
            parents="incumbent_partner",
            crossover_probability=0.7,
            order_mutation="insert",
            within_region_mutation="paired_phases",
            cross_region_mutation="tou_proxy",
            mutation_weights=_W3,
            replacement_order="direction_match",
            ls_width=1,
            ls_depth=5,
        ),
        "M5": replace(
            _BASE,
            neighborhood=30,
            neighbor_probability=0.7,
            parents="diverse_partner",
            crossover="precedence_merge",
            crossover_probability=1.0,
            mutation_probability=0.4,
            order_mutation="reverse4",
            within_region_mutation="swap_job_paths",
            mutation_weights=_W1,
            replacement_cap=1,
        ),
        "M6": replace(
            _BASE,
            neighborhood=30,
            parents="tournament2",
            crossover="segment_fill",
            within_region_mutation="paired_phases",
            cross_region_mutation="load_proxy",
            mutation_weights=_W3,
            replacement_order="improvement_first",
            replacement_cap=3,
        ),
        "M7": replace(
            _BASE,
            neighborhood=10,
            parents="incumbent_partner",
            crossover_probability=0.7,
            mutation_probability=0.4,
            order_mutation="block2_insert",
            mutation_weights=_W2,
            replacement_order="fixed",
            ls_width=1,
            ls_depth=5,
        ),
    }
)
CHECKPOINT_FRACTIONS = (0.20, 0.68)
DWELL_FRACTION = 0.18


def destroy_count(arm: str, jobs: int) -> int:
    """Return the frozen probe destroy bound without changing GS4 routing."""
    return min(8, max(4, (jobs + 24) // 25)) if arm == "M5" else 4
