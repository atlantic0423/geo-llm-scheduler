"""Prototype 2: targeted destroy plus greedy best-position reconstruction (replaces A3/A6).

Destroy picks about 8% of Jobs by a mode score (Flow wait, KV, TOU exposure, peak
window share, Region load, or a rank mix), plus a random share for diversity.
Reconstruction works in schedule space: every kept operation stays frozen, and each
removed Job is placed, one at a time, on the best of a few legal P/D paths and
resource-feasible slots, scored by a Tchebycheff of its Flow and incremental Bill.
The resulting timetable is committed as a genotype (MS from the placement, OS by
start time); the gateway then SSGS-decodes and exact-evaluates it as usual. SSGS
starts are never later than the timetable, so decoded Flow cannot exceed it.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.lsv2.billing import WINDOW, PowerProfile
from geo_llm_scheduler.moead.variation import paths
from geo_llm_scheduler.operators.base import Proposal, ProposalBatch
from geo_llm_scheduler.scheduling.resources import ResourceCalendar, calendar_fits

MODES = ("FLOW", "KV", "TOU", "PEAK", "REGION", "MIXED")


def job_scores(problem: ProblemInstance, candidate: Candidate, mode: str) -> list[float]:
    """Per-Job destroy priority for one mode; larger means more worth rebuilding."""
    if mode not in MODES:
        raise ValueError("Unknown destroy mode")
    g, s = candidate.genotype, candidate.schedule
    n = len(problem.jobs)
    if mode == "MIXED":
        parts = [job_scores(problem, candidate, m) for m in ("FLOW", "TOU", "PEAK")]
        ranks = []
        for part in parts:
            order = sorted(range(n), key=lambda j: part[j])
            rank = [0.0] * n
            for r, j in enumerate(order):
                rank[j] = r / max(1, n - 1)
            ranks.append(rank)
        return [sum(r[j] for r in ranks) / len(ranks) for j in range(n)]
    out = []
    windows = candidate.evaluation.windows
    peaks = [max(range(len(w)), key=w.__getitem__) if w else -1 for w in windows]
    loads = [0.0] * len(problem.regions)
    for o in range(problem.operation_count):
        loads[problem.instances[g.ms[o]].region] += problem.profile(o).duration
    for j, job in enumerate(problem.jobs):
        P, D = 2 * j, 2 * j + 1
        sep = g.ms[P] != g.ms[D]
        if mode == "FLOW":
            pf = s.starts[P] - job.release
            df = s.starts[D] - (s.end(problem, P) + job.kv_delay * sep)
            out.append(max(0.0, pf) + max(0.0, df))
        elif mode == "KV":
            out.append(job.kv_delay * sep)
        elif mode == "TOU":
            value = 0.0
            for o in (P, D):
                server = problem.instances[g.ms[o]]
                a, b = s.starts[o], s.end(problem, o)
                for t in problem.regions[server.region].tariffs:
                    value += (
                        (server.active_kw - server.idle_kw)
                        * max(0.0, min(b, t.end) - max(a, t.start))
                        * t.price
                    )
            out.append(value)
        elif mode == "PEAK":
            value = 0.0
            for o in (P, D):
                server = problem.instances[g.ms[o]]
                w = peaks[server.region]
                if w < 0:
                    continue
                a, b = s.starts[o], s.end(problem, o)
                overlap = max(0.0, min(b, (w + 1) * WINDOW) - max(a, w * WINDOW))
                value += (
                    problem.regions[server.region].demand_rate
                    * (server.active_kw - server.idle_kw)
                    * overlap
                    / WINDOW
                )
            out.append(value)
        else:  # REGION
            out.append(loads[problem.instances[g.ms[P]].region])
    return out


def _machine_load(problem: ProblemInstance, items: list[tuple[int, float, float]]) -> float:
    """Duration-weighted compute of one machine's committed items, in calendar order."""
    return sum(problem.profile(o).duration * problem.profile(o).compute for o, _, _ in items)


@dataclass
class TargetedDestroyRepair:
    """IG-style destroy-repair with objective-aware schedule-space reinsertion.

    Three opt-in extras serve the guided-variation study (all default off, so the
    default proposals, random draws and diagnostics are unchanged):

    ``extra_paths`` maps a Job index to an ordered list of additional (Prefill,
    Decode) instance pairs, for example the paths neighbouring subproblems use;
    at most ``extra_limit`` of them that are legal for the Job and not already
    among the candidate paths are added. ``record_timetable`` appends, per
    returned proposal, the designed timetable's Flow and incremental-profile Bill
    to ``batch.instrumentation["timetable"]``.
    """

    mode: str = "MIXED"
    weight: tuple[float, float] = (0.5, 0.5)
    scale: tuple[float, float] | None = None
    destroy_ratio: float = 0.08
    min_destroy: int = 2
    random_share: float = 0.2
    paths_k: int = 4
    slots_k: int = 3
    second_best: float = 0.15
    action: int = 102
    extra_paths: Callable[[int], Sequence[tuple[int, int]]] | None = None
    extra_limit: int = 2
    record_timetable: bool = False
    record_timetable_schedule: bool = False
    targets: tuple[int, ...] | None = None
    bounded_paths: bool = False
    preferred_paths: Mapping[int, tuple[int, int]] | None = None
    preferred_p_start: Mapping[int, float] | None = None
    damage: Callable[[int, int, int, float, float], float] | None = None

    def _slots(
        self, cal: ResourceCalendar, machine: int, operation: int, est: float
    ) -> list[float]:
        """First few distinct feasible starts: from EST and from later completion events.

        ``earliest(e)`` is the first fitting point at or after ``e`` in the same sorted
        event list, so scanning that list once and keeping fitting points returns
        exactly the values of the original per-event ``earliest`` loop.
        """
        found: list[float] = []
        others = [item for item in cal.items[machine] if item[0] != operation]
        events = sorted({est} | {b for _, _, b in others if b >= est})
        for t in events:
            if not calendar_fits(cal, machine, operation, t, others):
                continue
            if not found or all(abs(t - x) > 1e-9 for x in found):
                found.append(t)
            if len(found) >= self.slots_k:
                break
        return found

    def add_extra(
        self, job: int, options: list[tuple[int, int]], chosen: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Append up to ``extra_limit`` offered paths that are legal and not yet chosen.

        ``options`` are the Job's legal same-Region (Prefill, Decode) pairs; offers
        outside it, and duplicates of ``chosen``, are skipped. Mutates and returns
        ``chosen``; does nothing when ``extra_paths`` is unset.
        """
        if self.extra_paths is None:
            return chosen
        legal, added = set(options), 0
        for pd in self.extra_paths(job):
            if added >= self.extra_limit:
                break
            if pd in legal and pd not in chosen:
                chosen.append(pd)
                added += 1
        return chosen

    def propose(
        self,
        problem: ProblemInstance,
        incumbent: Candidate,
        budget: int,
        config: Config,
        rng: random.Random,
    ) -> ProposalBatch:
        """Return up to ``budget`` distinct structural proposals from one frozen incumbent."""
        n = len(problem.jobs)
        scores = job_scores(problem, incumbent, self.mode) if self.targets is None else [0.0] * n
        d = min(n, max(self.min_destroy, round(self.destroy_ratio * n)))
        d_rand = max(0, min(d - 1, round(self.random_share * d)))
        if self.targets is not None and (
            not 2 <= len(self.targets) <= 4
            or len(set(self.targets)) != len(self.targets)
            or any(not 0 <= j < n for j in self.targets)
        ):
            raise ValueError("Invalid specialist destroy targets")
        ranked = sorted(range(n), key=lambda j: -scores[j])
        fs, bs = self.scale or incumbent.evaluation.objectives
        fs, bs = max(fs, 1e-12), max(bs, 1e-12)
        wf, wb = self.weight
        batch = ProposalBatch()
        seen = set()
        for _ in range(max(1, budget)):
            core = ranked[: d - d_rand]
            rest = ranked[d - d_rand :]
            removed = (
                core + (rng.sample(rest, d_rand) if d_rand and rest else [])
                if self.targets is None
                else list(self.targets)
            )
            removed_ops = {o for j in removed for o in (2 * j, 2 * j + 1)}
            ms = list(incumbent.genotype.ms)
            starts = [
                -1.0 if o in removed_ops else t for o, t in enumerate(incumbent.schedule.starts)
            ]
            cal = ResourceCalendar(problem)
            for o, t in enumerate(starts):
                if t >= 0:
                    cal.commit(ms[o], o, t)
            profile = PowerProfile(problem, ms, starts)
            order = (
                removed if self.targets is not None else sorted(removed, key=lambda j: -scores[j])
            )
            # Per-machine load in calendar (operation-index) order; only the two
            # machines touched by a placement are re-summed, in the same order.
            load = [_machine_load(problem, items) for items in cal.items]
            for j in order:
                P, D = 2 * j, 2 * j + 1
                job = problem.jobs[j]
                base_bill = profile.bill()
                longer_by_end: dict[float, tuple[PowerProfile, float]] = {}
                options = paths(problem, j)
                current = (incumbent.genotype.ms[P], incumbent.genotype.ms[D])
                options.sort(
                    key=lambda pd: load[pd[0]] + load[pd[1]] + job.kv_delay * (pd[0] != pd[1])
                )
                chosen = options[: self.paths_k]
                if current in options and current not in chosen:
                    chosen.append(current)
                if self.mode == "REGION":
                    here = problem.instances[current[0]].region
                    away = [pd for pd in options if problem.instances[pd[0]].region != here]
                    for pd in away[:2]:
                        if pd not in chosen:
                            chosen.append(pd)
                if self.extra_paths is not None:
                    self.add_extra(j, options, chosen)
                if self.bounded_paths:
                    preferred = (self.preferred_paths or {}).get(j)
                    if preferred is not None and preferred not in options:
                        raise ValueError("Invalid bounded repair path")
                    chosen = list(
                        dict.fromkeys(
                            path for path in (current, preferred, *chosen) if path is not None
                        )
                    )[: self.paths_k]
                    if self.preferred_paths is not None and preferred is None:
                        # Specialists keep all destroyed Jobs inside their own Region.
                        chosen = [current]
                pP, pD = problem.profile(P).duration, problem.profile(D).duration
                evaluated = []
                for mp, md in chosen:
                    starts_p = self._slots(cal, mp, P, job.release)
                    suggested = (self.preferred_p_start or {}).get(j)
                    if (
                        suggested is not None
                        and (mp, md) == (self.preferred_paths or {}).get(j)
                        and suggested >= job.release
                        and suggested not in starts_p
                        and calendar_fits(cal, mp, P, suggested, cal.items[mp])
                    ):
                        starts_p = starts_p[: self.slots_k - 1] + [suggested]
                    for tp in starts_p:
                        est_d = tp + pP + job.kv_delay * (mp != md)
                        temp = (P, tp, tp + pP) if md == mp else None
                        try:
                            td = cal.earliest(md, D, est_d, temporary=temp)
                        except ValueError:
                            continue
                        flow = td + pD - job.release
                        changes = {mp: {P: (tp, tp + pP)}}
                        changes.setdefault(md, {})[D] = (td, td + pD)
                        end = td + pD
                        if end > profile.horizon:
                            if end not in longer_by_end:
                                longer = profile.with_horizon(end)
                                longer_by_end[end] = (longer, longer.bill() - base_bill)
                            longer, extension = longer_by_end[end]
                            bill = extension + longer.delta_for(changes)
                        else:
                            bill = profile.delta_for(changes)
                        if self.damage is not None:
                            flow += self.damage(j, mp, md, tp, td)
                        score = max(wf * flow / fs, wb * bill / bs)
                        evaluated.append((score, bill, flow, mp, md, tp, td))
                if not evaluated:
                    raise ValueError("Removed Job has no feasible reinsertion")
                evaluated.sort()
                pick = (
                    evaluated[1]
                    if len(evaluated) > 1 and rng.random() < self.second_best
                    else evaluated[0]
                )
                _, _, _, mp, md, tp, td = pick
                end = td + pD
                if end > profile.horizon:
                    profile = longer_by_end[end][0]
                changes = {mp: {P: (tp, tp + pP)}}
                changes.setdefault(md, {})[D] = (td, td + pD)
                profile.apply(changes)
                cal.commit(mp, P, tp)
                cal.commit(md, D, td)
                for m in {mp, md}:
                    load[m] = _machine_load(problem, cal.items[m])
                ms[P], ms[D] = mp, md
                starts[P], starts[D] = tp, td
            ops = sorted(range(problem.operation_count), key=lambda o: (starts[o], o))
            genotype = Genotype(tuple(ms), tuple(o // 2 for o in ops))
            if genotype not in seen and genotype != incumbent.genotype:
                seen.add(genotype)
                batch.proposals.append(Proposal(genotype))
                if self.record_timetable:
                    flow = sum(
                        starts[2 * k + 1] + problem.profile(2 * k + 1).duration - job.release
                        for k, job in enumerate(problem.jobs)
                    )
                    batch.instrumentation.setdefault("timetable", []).append(
                        dict(
                            flow=flow,
                            bill=profile.bill(),
                            **(
                                {
                                    "starts": tuple(starts),
                                    "tou": profile.tou,
                                    "demand": profile.demand(),
                                    "active_union": sum(
                                        b - a for union in profile.unions for a, b in union
                                    ),
                                }
                                if self.record_timetable_schedule
                                else {}
                            ),
                        )
                    )
            batch.attempts += 1
        batch.diagnostics = dict(
            mode=self.mode,
            destroyed=len(self.targets) if self.targets is not None else d,
            random=0 if self.targets is not None else d_rand,
            proposals=len(batch.proposals),
        )
        return batch


__all__ = ["MODES", "TargetedDestroyRepair", "job_scores"]
