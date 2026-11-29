"""Deterministic Dev recipes. Timings are constructed without any optimization feedback."""

from __future__ import annotations

from dataclasses import replace
from random import Random

from geo_llm_scheduler.domain.models import (
    Genotype,
    Job,
    ProblemInstance,
    Profile,
    Region,
    Schedule,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.scheduling.ssgs import decode

from .ledger import W

REGIONS = (2, 4, 3, 3, 5, 2, 6, 4, 2, 2)
CAPS = (16, 48, 40, 48, 256)
SEEDS = (29101, 29102, 29103)
Plan = tuple[Genotype, Schedule]


def build(f: int, n: int) -> tuple[ProblemInstance, dict[str, Plan], dict]:
    """Return the unique predeclared Dev input, complete witnesses and recipe coordinates."""
    if not 1 <= f <= 10 or n not in (50, 100, 200):
        raise ValueError("Dev grid only")
    count = REGIONS[f - 1]
    seed = 2026112900 + n * 100 + f
    rng = Random(seed)
    roles: list[list[tuple[int, ...]]] = [[(0, 1)] for _ in range(count)]
    if f == 1:
        roles = [[(0, 1)] * (n // 50) for _ in range(count)]
    if f in (3, 4):
        abundant = 0 if f == 3 else 1
        roles = [
            [(0, 1), (abundant,)],
            [(1 - abundant,), (abundant,), (abundant,)],
            [(1 - abundant,), (abundant,), (abundant,)],
        ]
    if f in (5, 6):
        roles[0] = [(0, 1), (0, 1)]
    if f >= 9:
        roles = [[(0, 1)], [(0,), (1,)]]
    idle = 0.0 if f >= 9 else 0.6 if f == 8 else 0.05
    machines = tuple(
        ServingInstance(f"r{r}m{k}", r, 16, idle, 1, ph)
        for r, group in enumerate(roles)
        for k, ph in enumerate(group)
    )
    jobs: list[Job] = []

    def job(
        p: float,
        d: float,
        c: float = 0.5,
        v: float = 4,
        dc: float | None = None,
        dv: float | None = None,
        r: float = 0,
        kv: float = 0,
    ) -> None:
        jobs.append(
            Job(
                f"j{len(jobs)}",
                r,
                Profile(p, c, v),
                Profile(d, c if dc is None else dc, v if dv is None else dv),
                kv,
            )
        )

    raw: dict[str, tuple[list[int], list[float]]] = {}
    observations = 4 * W
    if f == 1:
        observations = W
        for j in range(n):
            heavy = j < n // 5
            base = rng.choice((15, 16, 17)) * (8 if heavy else 1)
            job(base, base, 1 if heavy else 0.125, 16 if heavy else 2)
    if f == 2:
        observations = 3 * W * n // 50
        # Paired equal-length P and D; reserve a fixed last task to isolate busy energy.
        for j in range(n - 1):
            if j % 2 == 0:
                duration = rng.choice((30, 45, 60))
            c = 0.15 if j % 2 and j < int(0.8 * n) else 0.85
            job(duration, duration, c, 16 * (1 - c))
        job(10, 10, r=2 * sum(x.prefill.duration for x in jobs) + 100)
    if f in (3, 4):
        observations = int(5.3 * W * (n / 50))
        for j in range(n):
            long = j < n // 10
            duration = rng.choice((4050, 4500, 4950)) if long else rng.choice((30, 45, 60))
            short = duration // 12 if long else 20
            if f == 3:
                job(short, duration, 0.60, 3, 0.25, 12.8, kv=short // 2)
            else:
                job(duration, short, 0.84, 12.8, 0.2, 4, kv=short // 2)
    if f in (5, 6):
        observations = W
        k = (n - 2) // 2
        span = 900 if f == 5 else 1080
        for side in range(2):
            for j in range(k):
                stage_span = (j + 1) * span // k - j * span // k
                # Random stage split preserves the exact cohort area/peak certificate.
                prefill = rng.randint(max(1, stage_span // 3), max(1, 2 * stage_span // 3))
                job(prefill, stage_span - prefill, 1, 16)
        job(20, 20, r=2050)
        job(20, 20, r=2400)
        for label, delay in (("concentrated", 0), ("split", 450), ("dispersed", 900)):
            ms: list[int] = []
            starts: list[float] = []
            for side in range(2):
                t: float = delay if side else 0
                for j in range(k):
                    x = jobs[side * k + j]
                    ms.extend((side, side))
                    starts.extend((t, t + x.prefill.duration))
                    t += x.prefill.duration + x.decode.duration
            ms.extend((2, 2, 2, 2))
            starts.extend((2050, 2070, 2400, 2420))
            raw[label] = (ms, starts)
    if f in (7, 8):
        observations = 3 * W * n // 50
        for j in range(n - 1):
            job(rng.choice((8, 12, 16)), rng.choice((6, 10, 12)), 0.5, 8, r=0)
        background_duration = sum(x.prefill.duration + x.decode.duration for x in jobs)
        tail = round(background_duration / 9) if f == 8 else 300
        job(2 * tail // 5, tail - 2 * tail // 5, 0.75, 10, r=600)
    if f >= 9:
        observations = 16 * W
        # Two long exclusive anchors. Parallel complementary cohorts in the same
        # orthogonal packing pattern make the all-A energy lower bound tight.
        job(1800, 1800, 1, 16, kv=1620)
        job(1800, 1800, 1, 16, r=9000, kv=2700)
        t = 4 * W
        while len(jobs) < n:
            remaining = n - len(jobs)
            paired = remaining >= 2 and len(jobs) % 4 == 2
            length = rng.choice((3, 4, 5))
            if paired:
                for c in (0.125, 0.875):
                    job(length, length, c, 16 * (1 - c), r=t, kv=length)
            else:
                job(length, length, 1, 16, r=t, kv=length)
            t += 2 * length
        for mask in range(4):
            ms = []
            starts = []
            for j, x in enumerate(jobs):
                split = j < 2 and bool(mask & (1 << j))
                ms.extend((1, 2) if split else (0, 0))
                starts.extend(
                    (x.release, x.release + x.prefill.duration + (x.kv_delay if split else 0))
                )
            raw[f"signature_{mask}"] = (ms, starts)
        # Fix both anchors on A and the first complementary pair on B.
        # Only the timing of the second background job differs across the pair.
        for label, prefill_start in (
            ("valley_concentrated", 4 * W + 2 * jobs[2].prefill.duration),
            ("valley_dispersed", 6 * W),
        ):
            base_ms, base_starts = raw["signature_0"]
            ms, starts = base_ms.copy(), base_starts.copy()
            for j, ps in ((2, 4 * W), (3, prefill_start)):
                ms[2 * j : 2 * j + 2] = [1, 2]
                starts[2 * j : 2 * j + 2] = [ps, ps + jobs[j].prefill.duration + jobs[j].kv_delay]
            raw[label] = (ms, starts)
    horizon = (
        max(x.release for x in jobs)
        + sum(x.prefill.duration + x.decode.duration + x.kv_delay for x in jobs)
        + 10 * W
    )
    regions = []
    for r in range(count):
        tariff: tuple[Tariff, ...] = (Tariff(0, horizon, 1.0),)
        rate = 0.1
        if f == 5:
            rate = 0.8
        if f == 6 and r == 0:
            tariff = (Tariff(0, W, 0.1), Tariff(W, horizon, 1.0))
        if f == 7:
            tariff = (Tariff(0, 600, 2.0), Tariff(600, horizon, 0.1))
        if f >= 9:
            if r == 0:
                tariff = (Tariff(0, horizon, 3.0),)
            else:
                tariff = (
                    Tariff(0, 4 * W, 1.15),
                    Tariff(4 * W, 5 * W, 0.9),
                    Tariff(5 * W, horizon, 1.15),
                )
                rate = 0.35 if f == 9 else 3.0
        regions.append(Region(f"r{r}", tariff, rate))
    p = ProblemInstance(tuple(jobs), tuple(regions), machines)
    order = list(range(n))
    os = tuple(i for i in order for _ in (0, 1))
    plans = {key: (Genotype(tuple(ms), os), Schedule(tuple(t))) for key, (ms, t) in raw.items()}

    def serial(key: str, path: list[int], seq: list[int]) -> None:
        g = Genotype(tuple(path), tuple(seq))
        plans[key] = (g, decode(p, g))

    if f == 1:
        path = [(j % len(machines)) for j in order for _ in (0, 1)]
        for key, seq in (
            ("roadblocks_first", order),
            ("short_first", order[n // 5 :] + order[: n // 5]),
        ):
            serial(key, path, [j for j in seq for _ in (0, 1)])
    if f == 2:
        for key, pack in (("serial", False), ("paired", True)):
            ms = []
            starts = []
            t = 0.0
            for j, x in enumerate(jobs):
                if j == n - 1:
                    t = x.release
                ms.extend((0, 0))
                starts.extend((t, t + x.prefill.duration))
                if not (pack and j % 2 == 0 and j + 1 < int(0.8 * n)):
                    t += 2 * x.prefill.duration
            plans[key] = (Genotype(tuple(ms), os), Schedule(tuple(starts)))
    if f in (3, 4):
        path = []
        for j in order:
            r = j % 3
            a = p.eligible(2 * j, r)
            b = p.eligible(2 * j + 1, r)
            path.extend((a[j // 3 % len(a)], b[j // 3 % len(b)]))
        serial("queued", path, order + order)
        # Hold the blocker and every other operation fixed. The target either
        # queues on the dual machine or pays KV to use the free dedicated pool.
        target, blocker = jobs[:2]
        release_machine = blocker.prefill.duration + blocker.decode.duration
        cp = blocker.prefill.duration if f == 3 else release_machine
        cd = max(cp + target.prefill.duration, release_machine)
        sd = target.prefill.duration + target.kv_delay
        ready = max(cd, sd) + target.decode.duration
        rest: list[float] = []
        for background in jobs[2:]:
            rest.extend((ready, ready + background.prefill.duration))
            ready += background.prefill.duration + background.decode.duration
        for key, pair, ps, ds in (
            ("colocated", (0, 0), cp, cd),
            ("separated", (p.eligible(0, 1)[0], p.eligible(1, 1)[0]), 0, sd),
        ):
            plans[key] = (
                Genotype((*pair, *([0] * (2 * n - 2))), os),
                Schedule((ps, ds, 0, blocker.prefill.duration, *rest)),
            )
        route, timing = plans["colocated"]
        latest = (cd - target.prefill.duration, *timing.starts[1:])
        plans["latest_same_decode"] = (route, Schedule(latest))
    if f in (7, 8):
        ms = []
        starts = []
        lanes = count if f == 7 else count - 1
        clock = [0.0] * lanes
        for j, x in enumerate(jobs):
            m = j % lanes
            t = max(clock[m], x.release)
            ms.extend((m, m))
            starts.extend((t, t + x.prefill.duration))
            clock[m] = t + x.prefill.duration + x.decode.duration
        g = Genotype(tuple(ms), os)
        if f == 7:
            early = starts.copy()
            # Hold D of a specified job; use an otherwise empty machine for its P/D.
            m = count - 1
            ms = [v % (count - 1) for v in ms]
            # Give every background job a serial at-release feasible path.
            serial("background", ms, list(os))
            bg_g, bg = plans.pop("background")
            early = list(bg.starts)
            ms = list(bg_g.ms)
            ms[:2] = [m, m]
            early[:2] = [0, 650]
            g = Genotype(tuple(ms), os)
            late = early.copy()
            late[0] = 600
            plans["early"] = (g, Schedule(tuple(early)))
            plans["right_shift"] = (g, Schedule(tuple(late)))
            waiting = [v + 600 for v in early]
            plans["delay_batch"] = (g, Schedule(tuple(waiting)))
        else:
            end = max(t + x.decode.duration for t, x in zip(starts[1::2], jobs, strict=True))
            elongated = starts.copy()
            elongated[-2:] = [
                end + 450 - jobs[-1].decode.duration - jobs[-1].prefill.duration,
                end + 450 - jobs[-1].decode.duration,
            ]
            plans["compact"] = (g, Schedule(tuple(starts)))
            plans["elongated"] = (g, Schedule(tuple(elongated)))
    params = dict(
        family=f,
        jobs=n,
        seed=seed,
        region_count=count,
        roles=roles,
        observation_s=observations,
        template_revision=1,
    )
    if f == 6:
        from .ledger import ledger

        b1, b2 = [ledger(p, plans[k][0].ms, plans[k][1].starts) for k in ("concentrated", "split")]
        cross = (b2["tou"] - b1["tou"]) / (max(b1["windows"][0]) - max(b2["windows"][0]))
        assert cross > 0
        regions[0] = replace(regions[0], demand_rate=1.4 * cross)
        p = replace(p, regions=tuple(regions))
        params.update(lambda_star=cross, lambda_ratio=1.4)
    return p, plans, params
