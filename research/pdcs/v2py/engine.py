"""Frozen T1 feature view and exact-certified continuous-time batch expansion."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike

from geo_llm_scheduler.domain.models import (
    Candidate,
    EvaluationResult,
    Genotype,
    ProblemInstance,
    Schedule,
)
from geo_llm_scheduler.evaluation.exact import evaluate, tied_peaks
from geo_llm_scheduler.neural_timing.batch import _compare
from geo_llm_scheduler.neural_timing.decoder import reserve
from geo_llm_scheduler.scheduling.resources import union_length
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL

from .prefix import CachedWitness as PrefixWitness
from .prefix import Mode
from .prefix import PythonBatchEngine as PrefixEngine


class ExpansionDeadline(Exception):
    """A tail-specific expansion reached its cooperative admission deadline."""


@dataclass(frozen=True)
class CachedWitness(PrefixWitness):
    """EST winner with compiled read-only arrays and optional feature values."""
    static: Mapping[str, np.ndarray]
    features: dict[str, Any] = field(default_factory=dict)

    @property
    def payload(self) -> dict[str, Any]:
        return super().payload | self.features


class CertifiedBatch(dict[str, Any]):
    """Compatible batch mapping with per-call exact results bound to physical identity."""

    def __init__(self, engine: PythonBatchEngine, group: PrefixWitness) -> None:
        super().__init__()
        self._engine = engine
        self._group = group
        self._by_start: dict[tuple[float, ...], EvaluationResult] = {}

    def score_for(self, problem: ProblemInstance, genotype: Genotype,
                  schedule: Schedule) -> EvaluationResult | None:
        """Reuse only the identical problem, genotype and exact starts within the batch."""
        if problem is self._group.problem and genotype == self._group.genotype:
            hit = self._by_start.get(schedule.starts)
            if hit is not None:
                self._engine.counters["terminal_exact_reused"] += 1
            return hit
        return None


class PythonBatchEngine(PrefixEngine):
    """Python EST prefix and T1 feature/expand engine for a frozen v8 problem."""

    def __init__(self, problem: ProblemInstance, *, witness_mode: Mode = "two_est") -> None:
        super().__init__(problem, witness_mode=witness_mode)
        self._static: Mapping[str, np.ndarray] | None = None
        self.expansion_allowed: Callable[[], bool] | None = None

    def _static_view(self) -> Mapping[str, np.ndarray]:
        if self._static is None:
            p = self.problem
            profiles = [p.profile(o) for o in range(p.operation_count)]
            data = {
                "operations": np.array([(q.duration,q.compute,q.vram) for q in profiles],dtype=np.float64).reshape(-1,3),
                "release": np.asarray(self.releases,dtype=np.float64),
                "kv": np.asarray(self.kv,dtype=np.float64),
                "home": np.array([m.region for m in p.instances],dtype=np.int64),
                "machine": np.array([(m.vram,m.idle_kw,m.active_kw,0 in m.phases,1 in m.phases)
                                     for m in p.instances],dtype=np.float64),
            }
            for a in data.values():
                a.flags.writeable = False
            self._static = MappingProxyType(data)
        return self._static

    def build_witnesses(self, ms: Sequence[int], *, features: bool = False,
                        extra_os: bool = False, paired_os: bool = False, single_os: bool = False,
                        work_metrics: bool = False) -> PrefixWitness | CachedWitness:
        """Retain the certified fastest-only prefix and lazily form the T1 view."""
        begin = perf_counter()
        g = super().build_witnesses(ms,extra_os=extra_os,paired_os=paired_os,
                                    single_os=single_os,work_metrics=work_metrics)
        if not features:
            return g
        static = self._static_view()
        ready: list[float] = []
        waits: list[float] = []
        loads: list[list[float]] = []
        gaps: list[float] = []
        if g.candidate is not None:
            c = g.candidate
            starts = c.schedule.starts
            key = g.genotype.ms
            ready = [(starts[o-1]+self.duration[o-1])+(self.kv[o//2] if key[o]!=key[o-1] else 0.)
                     if o%2 else self.releases[o//2] for o in range(len(key))]
            waits = list(refresh_diagnostics(self.problem,g.genotype,c.schedule).resource_wait)
            intervals: list[list[tuple[float,float]]] = [[] for _ in self.problem.instances]
            loads = [[0.,0.,0.] for _ in self.problem.instances]
            for o,m in enumerate(key):
                duration = self.duration[o]
                profile = self.problem.profile(o)
                loads[m][0] += duration*profile.compute
                loads[m][1] += duration*profile.vram
                intervals[m].append((starts[o],starts[o]+duration))
            for m,items in enumerate(intervals):
                loads[m][2] = union_length(items)
            for row in c.evaluation.windows:
                top = sorted(row,reverse=True)[:2]
                gaps.append(top[0]-(top[1] if len(top)>1 else 0.) if top else 0.)
        self.seconds["features"] += perf_counter()-begin
        self.counters["feature_calls"] += 1
        return CachedWitness(g.problem,g.genotype,g.fastest,g.candidate,static,
                             dict(ready=ready,resource_wait=waits,machine_load=loads,peak_gap=gaps))

    def extract_est_features(self, ms: Sequence[int]) -> CachedWitness:
        """Build the EST feature view consumed by catalogue and feature collation."""
        w = self.build_witnesses(ms,features=True)
        assert isinstance(w,CachedWitness)
        return w

    def expand(self, witnesses: PrefixWitness, offsets: ArrayLike, *, workers: int = 1,
               windows: bool = False, verify: str | Iterable[int] = "none", profile: bool = False,
               anchors: ArrayLike | None = None, endpoint: bool = False) -> dict[str, Any]:
        """Reserve and certify [K,2N] target offsets with one exact per distinct physical row."""
        actions = np.ascontiguousarray(offsets,dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != self.problem.operation_count:
            raise ValueError("Expected a [K, 2N] offset matrix")
        if witnesses.problem is not self.problem:
            raise ValueError("Fallback witnesses belong to a different input")
        if workers < 1:
            raise ValueError("workers must be positive")
        k,n = actions.shape
        if isinstance(verify,str):
            if verify not in ("none","all"):
                raise ValueError("verify must be 'none', 'all', or row indices")
            checked = tuple(range(k)) if verify=="all" else ()
        else:
            checked = tuple(verify)
        if any(not 0<=i<k for i in checked):
            raise ValueError("Verification index out of range")
        absolute = None if anchors is None else np.ascontiguousarray(anchors,dtype=np.float64)
        if absolute is not None and (absolute.shape != actions.shape or not np.isfinite(absolute).all()
                                     or (absolute < -1).any()):
            raise ValueError("Invalid absolute anchor matrix")
        if not np.isfinite(actions).all() or (actions < 0).any():
            raise ValueError("Offsets must be finite and nonnegative")
        if witnesses.candidate is None:
            return dict(feasible=np.zeros(k,dtype=bool),fell_back=np.zeros(k,dtype=bool),
                        reason="no_feasible_witness",verified=[])
        fallback = witnesses.candidate
        result = CertifiedBatch(self,witnesses)
        cache = result._by_start
        cache[fallback.schedule.starts] = fallback.evaluation
        out_starts = np.empty((k,n))
        order = np.empty((k,n),dtype=np.int32)
        demands = np.empty((k,len(self.problem.regions)))
        flow,bill,tou,horizon,decode_s,bill_s = (np.zeros(k) for _ in range(6))
        fell_back = np.zeros(k,dtype=bool)
        out_windows = []
        ms = witnesses.genotype.ms
        best = witnesses.fastest
        assert best is not None
        for slot in range(k):
            if self.expansion_allowed is not None and not self.expansion_allowed():
                self.counters["expansion_deadline_stops"] += 1
                raise ExpansionDeadline
            tick = perf_counter()
            fixed = endpoint and slot==0
            decoded = None if fixed else self._decode(ms,"zero_target",tuple(map(float,actions[slot])),
                                      None if absolute is None else tuple(map(float,absolute[slot])))
            fell_back[slot] = decoded is None and not fixed
            starts,commit = ((fallback.schedule.starts,best["order"]) if decoded is None
                             else (decoded.starts,decoded.order))
            decoded_s = perf_counter()-tick
            self.seconds["expand_decode"] += decoded_s
            if self.expansion_allowed is not None and not self.expansion_allowed():
                self.counters["expansion_deadline_stops"] += 1
                raise ExpansionDeadline
            tick = perf_counter()
            score = cache.get(starts)
            if score is None:
                score = evaluate(self.problem,witnesses.genotype,Schedule(starts))
                self.counters["expand_exact_checks"] += 1
                if not score.feasible:
                    raise AssertionError(f"Expanded row failed exact: {score.violations}")
                cache[starts] = score
            else:
                self.counters["expand_exact_reused"] += 1
            score_s = perf_counter()-tick
            self.seconds["expand_exact"] += score_s
            self.counters["expand_slots"] += 1
            out_starts[slot],order[slot],demands[slot] = starts,commit,score.demand
            flow[slot],bill[slot],tou[slot] = score.flow,score.bill,score.tou
            horizon[slot] = max((starts[o]+self.duration[o] for o in range(1,n,2)),default=0.)
            if profile:
                decode_s[slot],bill_s[slot] = decoded_s,score_s
            if windows or checked:
                out_windows.append([list(w) for w in score.windows])
        result.update(starts=out_starts,commit_orders=order,flows=flow,bills=bill,tous=tou,demands=demands,
                      horizons=horizon,decode_seconds=decode_s,bill_seconds=bill_s,fell_back=fell_back,
                      feasible=np.ones(k,dtype=bool),reason=None,verified=[])
        if checked:
            result["verified"] = [self._verify_row(witnesses,result,i,actions,absolute,endpoint,out_windows)
                                  for i in checked]
        if windows:
            result["windows"] = out_windows
        return result

    def _verify_row(self, w: PrefixWitness, result: CertifiedBatch, i: int, actions: np.ndarray,
                    anchors: np.ndarray | None, endpoint: bool, windows: list) -> dict[str, Any]:
        default = w.fastest
        assert default is not None
        fixed = endpoint and i==0
        reference = None if fixed else reserve(self.problem,w.genotype.ms,actions[i],
                                              anchors=None if anchors is None else anchors[i])
        fallback = reference is not None and reference.reason is not None
        starts,order = ((tuple(default["starts"]),default["order"]) if reference is None or fallback
                        else (reference.starts,reference.commit_order))
        assert tuple(result["commit_orders"][i]) == order and bool(result["fell_back"][i]) == fallback
        schedule = Schedule(starts)
        ref = evaluate(self.problem,w.genotype,schedule)
        self.counters["verify_exact_checks"] += 1
        assert ref.feasible
        out = windows[i]
        assert [tied_peaks(tuple(row)) for row in out] == [tied_peaks(row) for row in ref.windows]
        errors = dict(starts=_compare("starts",result["starts"][i],starts,TOL.time),
                      flow=_compare("flow",[result["flows"][i]],[ref.flow],TOL.time),
                      horizon=_compare("horizon",[result["horizons"][i]],[schedule.horizon(self.problem)],TOL.time),
                      tou=_compare("tou",[result["tous"][i]],[ref.tou],TOL.cost),
                      demand=_compare("demand",result["demands"][i],ref.demand,TOL.cost),
                      bill=_compare("bill",[result["bills"][i]],[ref.bill],TOL.cost),
                      windows=_compare("windows",[p for row in out for p in row],
                                       [p for row in ref.windows for p in row],TOL.power))
        return dict(row=i,fallback=fallback,window_counts=list(map(len,out)),errors=errors)

    def certify_row(self, witnesses: PrefixWitness, batch: dict[str, Any], row: int, *,
                    diagnostics: bool = True, serial_order: bool = False) -> Candidate:
        """Reuse a bound exact row or delegate to the frozen prefix witness contract."""
        if not isinstance(batch,CertifiedBatch):
            return super().certify_row(witnesses,batch,row,diagnostics=diagnostics,serial_order=serial_order)
        if batch._engine is not self or batch._group is not witnesses or not 0<=row<len(batch["feasible"]):
            raise ValueError("Batch certificate identity mismatch")
        schedule = Schedule(tuple(map(float,batch["starts"][row])))
        score = batch.score_for(self.problem,witnesses.genotype,schedule)
        if score is None or not batch["feasible"][row]:
            raise ValueError("No certificate for this physical row")
        g = witnesses.genotype if not serial_order else Genotype(witnesses.genotype.ms,
                tuple(int(o)//2 for o in batch["commit_orders"][row]))
        if diagnostics:
            schedule = refresh_diagnostics(self.problem,g,schedule)
        origin = "target_cpp_fallback" if batch["fell_back"][row] else "target_cpp"
        return Candidate(g,schedule,score,origin)
