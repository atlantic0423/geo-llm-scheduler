"""Budgeted event-cell feedback shared by the isolated development runner."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from random import Random
from time import perf_counter
from typing import Any

from geo_llm_scheduler.domain.models import Candidate
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain

from ..duals import DualMap
from ..oneb import oneb, row
from .coalition import Block, CoalitionSearch
from ..protocol import ARMS

LONG_OPPORTUNITIES = {600: 8, 1200: 12, 2400: 16}


@dataclass
class DualPulse:
    """Explicit pulse clock, same trigger contract across the three block arms."""

    arm: str
    budget: float
    rng: Random
    clock: Callable[[], float] = perf_counter
    milestones: tuple[float, ...] = (.2, .4, .6, .8)
    ledger: list[dict[str, Any]] = field(default_factory=list, init=False)
    lp_seconds: float = 0.0
    _next: int = 0
    _last_trigger: float = -1.
    _last_changed: float = 0.
    _change_draw: int = 0
    _index: int = -1
    _saturated: Counter = field(default_factory=Counter)
    _search: CoalitionSearch | None = None
    _stall_fired: bool = False
    _max_lp: float = 0.0
    _stalled: bool = False
    _recent_roots: dict[tuple[int, ...], int] = field(default_factory=dict)
    physical_frame: dict[str, tuple[float, float]] | None = None

    @property
    def fixed_fractions(self) -> tuple[float, ...]:
        """Return evenly spaced common long-run opportunities, leaving both ends clear."""
        count = LONG_OPPORTUNITIES.get(self.budget, 0)
        return tuple(i/(count+1) for i in range(1, count+1)) if self.arm != "base" else ()

    def due(self, elapsed: float, cutoff: float, draws: int, front_version: int) -> str | None:
        """Decide at a clean committed boundary without changing spatial RNG."""
        if self.arm == "base":
            return None
        if front_version != self._index:
            self._last_changed, self._change_draw, self._index = elapsed, draws, front_version
        if self.budget in LONG_OPPORTUNITIES:
            n = LONG_OPPORTUNITIES[self.budget]
            fraction = (self._next+1)/(n+1)
            if self._next < n and cutoff*fraction <= elapsed < cutoff-.15:
                self._stalled = elapsed-self._last_changed >= 30 or draws-self._change_draw >= 1200
                self._next += 1
                return f"fixed_{self._next:02d}"
            return None
        if self._last_trigger >= 0 and elapsed-self._last_trigger < max(.25, .08*cutoff):
            return None
        if cutoff-elapsed < min(.15, .03*cutoff):
            return None
        if self._next < len(self.milestones) and elapsed >= cutoff*self.milestones[self._next]:
            fraction = self.milestones[self._next]
            self._next+=1
            self._last_trigger=elapsed
            return f"milestone_{fraction:.2f}"
        stalled = elapsed-self._last_changed >= min(30., .14*cutoff) or draws-self._change_draw>=1200
        if stalled and not self._stall_fired and .1*cutoff < elapsed < .86*cutoff:
            self._stall_fired=True
            self._last_trigger=elapsed
            return "stagnation"
        return None

    def run(
        self, label: str, domain: SpatialDomain, members: Sequence[Candidate],
        started: float, cutoff_s: float, admit: Callable[[Candidate], float | None],
        seen: Callable[[tuple[int, ...]], bool],
    ) -> tuple[tuple[Candidate,Block], ...]:
        """Read local duals and prepare one directed block batch under the run clock."""
        if not members:
            return ()
        if self._search is None:
            self._search=CoalitionSearch(domain,self.rng)
        tick=self.clock()
        cutoff=started+cutoff_s
        record: dict[str,Any]=dict(trigger=label,elapsed_s=tick-started,roots=[],blocks=[],lp_seconds=0.)
        self.ledger.append(record)
        fixed = self.budget in LONG_OPPORTUNITIES
        record["pulse_index"] = len(self.ledger)
        record["stalled"] = self._stalled
        record["scheduled_s"] = (cutoff_s*self.fixed_fractions[self._next-1]
                                 if fixed and self._next else None)
        front=sorted(members,key=lambda c:(*c.evaluation.objectives,c.genotype.ms,c.schedule.starts))
        tight=front[0]
        cheap=min(front,key=lambda c:(c.evaluation.bill,c.evaluation.flow,c.genotype.ms))
        anchors=[("flow_min",tight),("middle",front[len(front)//2]),("bill_min",cheap)]
        unique={}
        for corner,c in anchors:
            unique.setdefault(c.genotype.ms,(corner,c))
        parent=front[len(front)//2]
        pairs: list[tuple[Candidate,DualMap]]=[]
        if fixed and self._stalled and len(unique) > 1:
            parent = min(unique.values(), key=lambda x: self._recent_roots.get(x[1].genotype.ms, 0))[1]
        if self.arm=="pdcs_full":
            for corner, c in sorted(unique.values(), key=lambda item:(
                self._saturated[item[1].genotype.ms],
                self._recent_roots.get(item[1].genotype.ms, 0) if fixed and self._stalled else 0,
            )):
                if self._saturated[c.genotype.ms] >= 2 and len(unique) > 1:
                    record["roots"].append(dict(corner=corner,outcome="repeated_local_saturation"))
                    continue
                remaining=.0095*self.budget-self.lp_seconds
                reserve = max(.034, 1.40*self._max_lp)
                allowance=min(.15,remaining-.006,cutoff-self.clock()-.015)
                if remaining < reserve or allowance < .013:
                    record["lp_truncated"] = "budget" if remaining < reserve else "deadline"
                    break
                duals: list[DualMap]=[]
                t=self.clock()
                cap=c.evaluation.flow * (1.0 if corner=="flow_min" else 1.02)
                v,note=oneb(domain.problem,c,cap,deadline=t+allowance,clock=self.clock,
                             diagnostics=False,dual_out=duals,corner=corner if corner!="middle" else None)
                dt=self.clock()-t
                self._max_lp = max(self._max_lp, dt)
                self.lp_seconds+=dt
                record["lp_seconds"]+=dt
                ev=dict(corner=corner,cap=cap,wall_s=dt,outcome=note["outcome"],
                        exact_checks=note.get("exact_checks", 0), solves=note["solves"],admitted=False,dual=None)
                if fixed:
                    ev["repeat_root"] = c.genotype.ms in self._recent_roots
                    self._recent_roots[c.genotype.ms] = len(self.ledger)
                if v is not None and duals:
                    dual=duals[0]
                    ev["dual"]=dual.as_dict()
                    if dual.is_timing_saturated:
                        self._saturated[c.genotype.ms]+=1
                    else:
                        self._saturated.pop(c.genotype.ms,None)
                    pairs.append((c,dual))
                    if v.evaluation.bill < c.evaluation.bill-1e-7 or (
                        v.evaluation.flow < c.evaluation.flow-1e-7
                        and v.evaluation.bill <= c.evaluation.bill+1e-7
                    ):
                        committed = admit(v)
                        if committed is not None:
                            ev.update(admitted=True, primal=row(v), anchor=row(c),
                                      certificate=note, committed_s=committed)
                record["roots"].append(ev)
        if pairs:
            parent,signal=max(pairs,key=lambda item:(
                self._saturated[item[0].genotype.ms] >= 2,
                max((abs(v) for v in item[1].peak_duals.values()),default=0.),
                item[1].is_timing_saturated, item[0].evaluation.bill,
            ))
        else:
            signal=None
        record["dual_available"]=signal is not None
        record["parent_flow"],record["parent_bill"]=parent.evaluation.objectives
        record["proposal_started_s"]=self.clock()-started
        proposal_deadline=min(cutoff-.012,self.clock()+min(.25,.012*self.budget))
        record["routes"] = []
        result = self._search.propose(parent, self.arm, signal, lambda: self.clock() < proposal_deadline,
                                      seen=seen, route_log=record["routes"])
        if fixed and self.arm != "pdcs_full":
            self._recent_roots[parent.genotype.ms] = len(self.ledger)
        record["proposal_seconds"]=self.clock()-started-record["proposal_started_s"]
        record["proposal_truncated"] = (self.clock() >= proposal_deadline or any(
            route["ended"] == "proposal_deadline" for route in record["routes"]))
        return tuple((parent,b) for b in result)

