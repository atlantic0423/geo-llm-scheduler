"""Charged M253 initialization with separate random streams for the ten guide seats."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable
from time import perf_counter

from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.experiments.initial_bill_benchmark import traced_original
from geo_llm_scheduler.experiments.initial_bill_index import ResourceCalendar, TariffIndex
from geo_llm_scheduler.experiments.initial_bill_mixture import PrefixPower, retain_original
from geo_llm_scheduler.experiments.runner import digest, solution
from geo_llm_scheduler.moead.variation import paths
from geo_llm_scheduler.utils.rng import RNGManager

SEATS = ("K4", "K4", "BC70", "B70", "B70", "BC70", "B70", "B70", "B70", "BC70")
_BIAS = {2: 0.85 * 0.70, 5: -0.80 * 0.70, 9: -0.50 * 0.70}
_Path = tuple[int, int]


def _norm(values: list[float]) -> list[float]:
    low = min(values)
    width = max(values) - low or 1.0
    return [(x - low) / width for x in values]


def _compose(
    p: ProblemInstance,
    rng: random.Random,
    seed: int,
    legal_by_job: list[list[_Path]],
    prices: list[float],
    regions: list[int],
    inc: list[list[float]],
    slot: int,
    attempt: int,
) -> tuple[Genotype, tuple[float, ...], tuple, int]:
    n = len(p.jobs)
    order = list(range(n))
    style = rng.randrange(3)
    tie = [rng.random() for _ in order]
    order.sort(
        key=lambda j: (
            p.jobs[j].release,
            (0, 1, -1)[style] * (p.jobs[j].prefill.duration + p.jobs[j].decode.duration),
            tie[j],
        )
    )
    osj = tuple(j for j in order for _ in (0, 1))
    ms = [0] * (2 * n)
    cal = ResourceCalendar(p)
    starts = [-1.0] * (2 * n)
    meter = PrefixPower(p, index=TariffIndex(p))
    aux = random.Random(f"directions:{seed}:{slot}:{attempt}")
    w = (0.0, 0.1, 0.25, 0.5)[slot % 4]
    bias = _BIAS.get(slot, 0.0)
    load = [0.0] * len(p.instances)
    cheap = 0
    for pos, j in enumerate(order):
        rows = []
        pc: dict[int, float] = {}
        job = p.jobs[j]
        i = j * 2
        legal = legal_by_job[j]
        aux.random()  # Preserve the disabled region draw of the original experiment.
        up = aux.random()
        coarse = SEATS[slot] != "K4" and (pos // 8 + slot) % 10 in (0, 3, 6)
        if abs(bias) > up and len(legal) > 1:
            if bias > 0:
                coloc = [(x, y) for x, y in legal if x == y]
                if coloc:
                    legal = coloc
            else:

                def burden(t: _Path) -> float:
                    x, y = t
                    if x == y:
                        return load[x] + inc[i][x] + inc[i + 1][y]
                    return max(load[x] + inc[i][x], load[y] + inc[i + 1][y])

                q = sorted(burden(t) for t in legal)[(len(legal) - 1) // 3]
                legal = [t for t in legal if burden(t) <= q]
        if len(legal) > 4:
            legal = rng.sample(legal, 4)
        if coarse:
            cheap += 1
            price = _norm([prices[regions[x]] for x, y in legal])
            pressure = _norm([load[x] + load[y] for x, y in legal])
            kv = _norm([job.kv_delay * (x != y) for x, y in legal])
            scores = [0.4 * a + 0.45 * b + 0.15 * c for a, b, c in zip(price, pressure, kv)]
            cut = min(scores) + 0.05 * (max(scores) - min(scores)) + 1e-12
            legal = [rng.choice([ab for ab, score in zip(legal, scores) if score <= cut])]
        for x, y in legal:
            if x not in pc:
                pc[x] = cal.earliest(x, i, job.release)
            a = pc[x]
            b = a + job.prefill.duration
            c = cal.earliest(y, i + 1, b + (x != y) * job.kv_delay, (i, a, b) if x == y else None)
            d = c + job.decode.duration
            adds = {x: [(a, b)]}
            adds.setdefault(y, []).append((c, d))
            trial = meter.trial(
                adds,
                max(d, meter.horizon),
                ((x, a, b, p.load_kw(i, x)), (y, c, d, p.load_kw(i + 1, y))),
            )
            rows.append((trial[0] + trial[1], d - job.release, x, y, a, c, trial))
        if coarse:
            chosen = rows[0]
        else:
            u = min(t[0] for t in rows)
            v = min(t[1] for t in rows)
            h = max(t[0] for t in rows)
            g = max(t[1] for t in rows)
            scores = [
                (1 - w) * (t[0] - u) / (h - u or 1.0) + w * (t[1] - v) / (g - v or 1.0)
                for t in rows
            ]
            thr = min(scores) + 0.05 * (max(scores) - min(scores)) + 1e-12
            chosen = rng.choice([t for t, s in zip(rows, scores) if s <= thr])
        _, _, x, y, a, c, trial = chosen
        ms[i : i + 2] = x, y
        starts[i : i + 2] = a, c
        meter.commit(trial)
        cal.commit(x, i, a)
        cal.commit(y, i + 1, c)
        for op, m in ((i, x), (i + 1, y)):
            load[m] += inc[op][m]
    return Genotype(tuple(ms), osj), tuple(starts), meter.trial({}, meter.horizon)[:2], cheap


def _hash(c: Candidate) -> str:
    return hashlib.sha256(
        repr((c.genotype.ms, c.genotype.os, c.schedule.starts)).encode()
    ).hexdigest()


def m253_factory(
    p: ProblemInstance, config: Config, evidence: dict
) -> Callable[[EvaluationGateway, RNGManager], list[Candidate]]:
    """Generate 100 original and 10 split-stream guides, retaining 90 plus all guides."""

    def initialize(gateway: EvaluationGateway, streams: RNGManager) -> list[Candidate]:
        start = perf_counter()
        before = gateway.counts["exact"]
        n = len(p.jobs)
        legal = [paths(p, j) for j in range(n)]
        prices = [
            sum((t.end - t.start) * t.price for t in z.tariffs) / z.tariffs[-1].end
            for z in p.regions
        ]
        regions = [m.region for m in p.instances]
        inc = [
            [v.duration * max(v.compute, v.vram / m.vram) for m in p.instances]
            for v in (p.profile(i) for i in range(2 * n))
        ]
        base = traced_original(p, config, evaluator=gateway.evaluate)
        members = retain_original(base, 10)
        seen = {c.genotype for c in base}
        cheap_counts = []
        for slot in range(10):
            rng = random.Random(config.seed + 100000 + slot)
            for attempt in range(100):
                gene, starts, cost, cheap = _compose(
                    p, rng, config.seed, legal, prices, regions, inc, slot, attempt
                )
                if gene not in seen:
                    break
            else:
                raise ValueError("M253 guide did not yield a unique genotype")
            seen.add(gene)
            candidate = gateway.evaluate(gene, origin=f"M253_{slot}")
            ev = candidate.evaluation
            if (
                not ev.feasible
                or candidate.schedule.starts != starts
                or max(abs(cost[0] - ev.tou), abs(cost[1] - sum(ev.demand))) > 1e-8
            ):
                raise AssertionError("M253 prefix disagrees with exact evaluation")
            members.append(candidate)
            cheap_counts.append(cheap)
        all_candidates = base + members[90:]
        if len(members) != 100 or len(seen) != 110 or gateway.counts["exact"] - before != 110:
            raise AssertionError("Invalid M253 population or exact count")
        index = {c.genotype: i for i, c in enumerate(all_candidates)}
        evidence.update(
            policy="M253_SPLIT",
            accepted_count=100,
            exact_count=110,
            cheap_counts=cheap_counts,
            base_hash=hashlib.sha256("".join(map(_hash, base)).encode()).hexdigest(),
            hashes=[_hash(c) for c in members[90:]],
            arc=[index[c.genotype] for c in gateway.archive.members],
            initial_population_sha256=digest([solution(c) for c in members]),
            initial_archive_sha256=digest([solution(c) for c in gateway.archive.members]),
            initialization_seconds=perf_counter() - start,
        )
        return members

    return initialize
