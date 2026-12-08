"""Pulse protocol with isolated exact timing and matched block policies."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate
from geo_llm_scheduler.neural_timing.curve_union import Point, local_front
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain

from ..duals import DualMap
from ..oneb import oneb, row
from ..protocol import physical_id
from .coalition import Block, CoalitionSearch
from .pulse import LONG_OPPORTUNITIES, DualPulse

BLOCK_CORNERS = ("cap_105", "cap_125", "cap_150", "bill_min")
Root = tuple[str, Candidate, float]


def witness_id(candidate: Candidate) -> str:
    """Identify exact physical timing independently of its OS encoding."""
    return physical_id(candidate.genotype.ms, candidate.schedule.starts)


def block_queue(raw: Sequence[Candidate], initial_min_flow: float, pulse_index: int) -> list[Root]:
    """Rotate four comparable raw-front strata and skip repeated physical witnesses."""

    def by_bill(c: Candidate) -> tuple[float, float, tuple[int, ...], tuple[float, ...]]:
        return c.evaluation.bill, c.evaluation.flow, c.genotype.ms, c.schedule.starts

    cheapest = min(raw, key=by_bill)
    index = (pulse_index - 1) % len(BLOCK_CORNERS)
    queue = []
    seen = set()
    for label in BLOCK_CORNERS[index:] + BLOCK_CORNERS[:index]:
        if label == "bill_min":
            c = cheapest
            cap = 1.02 * c.evaluation.flow
        else:
            bound = initial_min_flow * (int(label[4:]) / 100)
            eligible = min(
                (q for q in raw if q.evaluation.flow <= bound + 1e-7), key=by_bill, default=None
            )
            if eligible is None:
                continue
            c = eligible
            cap = max(c.evaluation.flow, min(bound, 1.02 * c.evaluation.flow))
        ident = (c.genotype.ms, c.schedule.starts)
        if ident not in seen:
            queue.append((label, c, cap))
            seen.add(ident)
    return queue


@dataclass
class ShadowPulse(DualPulse):
    """Keep timing witnesses out of the outer and T1 working archive."""

    lp_archive: Archive = field(default_factory=Archive, init=False)
    aligned_archive: Archive = field(default_factory=Archive, init=False)
    initial_min_flow: float | None = None
    reuse_duals: bool = True
    _dual_cache: dict[tuple[str, float], DualMap] = field(default_factory=dict, init=False)
    _clock_origin: float = field(default=0.0, init=False)
    _spatial_deadline: float = field(default=0.0, init=False)
    _root_uses: Counter[tuple[str, float]] = field(default_factory=Counter, init=False)
    _cell_saturation: Counter[tuple[str, float]] = field(default_factory=Counter, init=False)

    def front(self, raw_front: Sequence[Point]) -> list[Point]:
        """Read the exact objective union without touching any parent archive."""
        return list(
            local_front(
                [
                    *raw_front,
                    *(c.evaluation.objectives for c in self.lp_archive.members),
                    *(c.evaluation.objectives for c in self.aligned_archive.members),
                ]
            )
        )

    def archive_sizes(self, raw: Sequence[Candidate]) -> dict[str, int]:
        """Record witness counts and the number of raw MS available to T1."""
        return dict(
            raw_archive_size=len(raw),
            raw_archive_ms=len({c.genotype.ms for c in raw}),
            lp_archive_size=len(self.lp_archive.members),
            aligned_archive_size=len(self.aligned_archive.members),
        )

    def admit_timing(self, candidate: Candidate, *, aligned: bool = False) -> float | None:
        """Commit an exact witness into its own archive before the spatial boundary."""
        assert candidate.evaluation.feasible
        current = self.aligned_archive if aligned else self.lp_archive
        staged = Archive()
        staged.members = list(current.members)
        if not staged.consider(candidate):
            return None
        tick = self.clock()
        if tick >= self._spatial_deadline:
            return None
        if aligned:
            self.aligned_archive = staged
        else:
            self.lp_archive = staged
        return tick - self._clock_origin

    def run(
        self,
        label: str,
        domain: SpatialDomain,
        members: Sequence[Candidate],
        started: float,
        cutoff_s: float,
        admit: Callable[[Candidate], float | None],
        seen: Callable[[tuple[int, ...]], bool],
    ) -> tuple[tuple[Candidate, Block], ...]:
        """Use the same LP probes in all active arms and rotate eligible raw parents."""
        if not members or self.initial_min_flow is None:
            raise ValueError("A shadow pulse requires the committed initialization and raw front")
        self._clock_origin, self._spatial_deadline = started, started + cutoff_s
        index = len(self.ledger) + 1
        record: dict[str, Any] = dict(
            trigger=label,
            elapsed_s=self.clock() - started,
            roots=[],
            blocks=[],
            lp_seconds=0.0,
            pulse_index=index,
            stalled=self._stalled,
            scheduled_s=(
                cutoff_s * self.fixed_fractions[index - 1]
                if self.budget in LONG_OPPORTUNITIES
                else None
            ),
            routes=[],
            parent_attempts=[],
            parent_corner=None,
            fallback_count=0,
            dual_available=False,
            proposal_seconds=0.0,
            proposal_truncated=False,
        )
        self.ledger.append(record)
        queue = block_queue(members, self.initial_min_flow, index)
        lp_members = [*members, *self.lp_archive.members]
        fast = min(
            lp_members,
            key=lambda c: (c.evaluation.flow, c.evaluation.bill, c.genotype.ms, c.schedule.starts),
        )
        cheap = min(
            lp_members,
            key=lambda c: (c.evaluation.bill, c.evaluation.flow, c.genotype.ms, c.schedule.starts),
        )
        # The focused raw witness can supply prices to the first block attempt.
        # The cheapest joint witness remains eligible to step through adjacent event cells.
        focus, *fallbacks = queue
        roots = [
            focus,
            ("flow_min", fast, fast.evaluation.flow),
            ("bill_min", cheap, 1.02 * cheap.evaluation.flow),
        ]
        raw_objects = {id(c) for c in members}
        signals = self._probe_roots(domain, roots, raw_objects, record)
        if self.arm == "early_lp_only":
            return ()

        if self._search is None:
            self._search = CoalitionSearch(domain, self.rng)
        before_proposal = self.clock()
        deadline = min(
            self._spatial_deadline - 0.012, before_proposal + min(0.25, 0.012 * self.budget)
        )

        def allowed() -> bool:
            return self.clock() < deadline

        record["proposal_started_s"] = before_proposal - started
        result: tuple[tuple[Candidate, Block], ...] = ()
        for slot, (corner, parent, cap) in enumerate([focus, *fallbacks]):
            if not allowed():
                break
            ident = witness_id(parent)
            key = (ident, cap)
            current = signals.get(key)
            eligible = current or (self._dual_cache.get(key) if self.reuse_duals else None)
            dual_source = (
                "current" if current is not None else "cached" if eligible is not None else "none"
            )
            signal = eligible if self.arm == "pdcs_full" else None
            routes: list[dict[str, Any]] = []
            # Both arms run the same constructor. Its only treatment input is the map.
            blocks = self._search.propose(
                parent, "pdcs_full", signal, allowed, seen=seen, route_log=routes
            )
            record["routes"].extend(routes)
            record["parent_attempts"].append(
                dict(
                    corner=corner,
                    parent_id=ident,
                    cap=cap,
                    objectives=parent.evaluation.objectives,
                    price_available=eligible is not None,
                    dual_source=dual_source,
                    priced=signal is not None,
                    generated=len(blocks),
                    seen=sum(r["seen"] for r in routes),
                    outcome="proposed" if blocks else "empty" if allowed() else "deadline",
                )
            )
            record["fallback_count"] = slot
            if blocks:
                record.update(
                    parent_corner=corner,
                    parent_flow=parent.evaluation.flow,
                    parent_bill=parent.evaluation.bill,
                    dual_available=signal is not None,
                )
                result = tuple((parent, block) for block in blocks)
                break
        record["proposal_seconds"] = self.clock() - before_proposal
        record["proposal_truncated"] = not allowed() or any(
            route["ended"] == "proposal_deadline" for route in record["routes"]
        )
        return result

    def _probe_roots(
        self,
        domain: SpatialDomain,
        roots: Sequence[Root],
        raw_objects: set[int],
        record: dict[str, Any],
    ) -> dict[tuple[str, float], DualMap]:
        signals = {}
        visited = set()
        for corner, parent, cap in roots:
            ident = witness_id(parent)
            key = (ident, cap)
            if key in visited:
                continue
            visited.add(key)
            ev: dict[str, Any] = dict(
                corner=corner,
                root_id=ident,
                cap=cap,
                anchor_archive="raw" if id(parent) in raw_objects else "lp",
                outcome="repeated_local_saturation",
                admitted=False,
                dual=None,
            )
            if self._cell_saturation[key] >= 2:
                record["roots"].append(ev)
                continue
            remaining = 0.0095 * self.budget - self.lp_seconds
            reserve = max(0.034, 1.40 * self._max_lp)
            tick = self.clock()
            allowance = min(0.15, remaining - 0.006, self._spatial_deadline - tick - 0.015)
            if remaining < reserve or allowance < 0.013:
                record["lp_truncated"] = "budget" if remaining < reserve else "deadline"
                break
            prices: list[DualMap] = []
            candidate, note = oneb(
                domain.problem,
                parent,
                cap,
                deadline=tick + allowance,
                clock=self.clock,
                diagnostics=False,
                dual_out=prices,
                corner=corner,
            )
            took = self.clock() - tick
            self._max_lp = max(self._max_lp, took)
            self.lp_seconds += took
            record["lp_seconds"] += took
            ev.update(
                wall_s=took,
                outcome=note["outcome"],
                exact_checks=note.get("exact_checks", 0),
                solves=note["solves"],
                repeat_root=self._root_uses[key] > 0,
            )
            self._root_uses[key] += 1
            if candidate is not None and prices:
                price = prices[0]
                ev["dual"] = price.as_dict()
                signals[key] = price
                if self.reuse_duals:
                    # A run fixes the problem and power model. Only this physical root and cap match.
                    self._dual_cache[key] = price
                if price.is_timing_saturated:
                    self._cell_saturation[key] += 1
                else:
                    self._cell_saturation.pop(key, None)
                old, new = parent.evaluation, candidate.evaluation
                if new.bill < old.bill - 1e-7 or (
                    new.flow < old.flow - 1e-7 and new.bill <= old.bill + 1e-7
                ):
                    commit = self.admit_timing(candidate)
                    if commit is not None:
                        ev.update(
                            admitted=True,
                            archive_target="lp",
                            primal=row(candidate),
                            anchor=row(parent),
                            certificate=note,
                            committed_s=commit,
                        )
            record["roots"].append(ev)
        return signals
