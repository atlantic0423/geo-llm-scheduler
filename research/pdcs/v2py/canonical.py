"""Machine-label quotient for exact, within-region physical equivalence."""
from collections.abc import Sequence
from typing import TypeAlias

from geo_llm_scheduler.domain.models import ProblemInstance

Groups: TypeAlias = tuple[tuple[int, ...], ...]


def machine_groups(problem: ProblemInstance) -> Groups:
    """Group machine indices by complete, unrounded interchangeability signature."""
    groups: dict[tuple, list[int]] = {}
    for i, m in enumerate(problem.instances):
        key = (m.region, tuple(sorted(m.phases)), m.vram, m.idle_kw, m.active_kw)
        groups.setdefault(key, []).append(i)
    return tuple(tuple(group) for group in groups.values())


class CanonicalMachines:
    """Pre-index machine classes, then canonicalize an MS key by first use in O(N)."""

    def __init__(self, groups: Groups) -> None:
        self.groups = groups
        self.class_by_machine = {m: i for i, group in enumerate(groups) for m in group}

    def key(self, ms: Sequence[int]) -> tuple[int, ...]:
        """Return the canonical label sequence without changing the evaluated MS."""
        slots: dict[int, int] = {}
        mapping: dict[int, int] = {}
        for m in ms:
            if m not in mapping:
                g = self.class_by_machine[m]
                i = slots.get(g, 0)
                mapping[m] = self.groups[g][i]
                slots[g] = i + 1
        return tuple(mapping[m] for m in ms)


def canonicalize_ms(ms: Sequence[int], iso_groups: Groups) -> tuple[int, ...]:
    """Canonicalize a skeleton under the supplied machine partition."""
    return CanonicalMachines(iso_groups).key(ms)
