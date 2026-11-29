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

from .blocks import H, block_instance
from .ledger import W

REGIONS = (
    (2, 3, 6),
    (2, 3, 6),
    (2, 4, 4),
    (2, 4, 4),
    (2, 4, 6),
    (2, 4, 6),
    (2, 3, 6),
    (2, 3, 6),
    (2, 2, 2),
    (2, 2, 2),
)
CAPS = (16, 48, 40, 48, 256)
SEEDS = (29101, 29102, 29103)
Plan = tuple[Genotype, Schedule]


def build(
    f: int, n: int, *, task_seed: int | None = None, arrival_seed: int | None = None
) -> tuple[ProblemInstance, dict[str, Plan], dict]:
    """Return the unique predeclared Dev input, complete witnesses and recipe coordinates."""
    if not 1 <= f <= 10 or n not in (50, 100, 200):
        raise ValueError("Dev grid only")
    size = (50, 100, 200).index(n)
    count = REGIONS[f - 1][size]
    seed = 2026112900 + n * 100 + f if task_seed is None else task_seed
    rng = Random(seed)
    arrivals = Random(arrival_seed) if arrival_seed is not None else None
    if f >= 9:
        p, plans, core = block_instance(f, n, rng, arrivals)
        return (
            p,
            plans,
            dict(
                family=f,
                jobs=n,
                seed=seed,
                region_count=2,
                observation_s=H,
                roles=[[m.phases for m in p.instances if m.region == r] for r in range(2)],
                core_jobs=core,
                template_revision=3,
            ),
        )
    # Size profiles preserve local route choice. Regional replication keeps
    # global Cartesian enumeration inside the measured initializer's envelope.
    roles: list[list[tuple[int, ...]]] = [[(0, 1), (0, 1)] for _ in range(count)]
    if f in (1, 2, 7, 8) and size == 0:
        roles[-1].pop()
    if f in (3, 4):
        abundant = 0 if f == 3 else 1
        unit: list[list[tuple[int, ...]]] = [
            [(0, 1), (abundant,)],
            [(1 - abundant,), (abundant,), (abundant,)],
        ]
        roles = [unit[r % 2] * (2 if n == 200 else 1) for r in range(count)]
    if f in (5, 6) and n == 200:
        roles[0] *= 2
    idle = 0.6 if f == 8 else 0.08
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
        observations = 1600
        for j in range(n):
            heavy = j < n // 5
            base = rng.choice((260, 290, 320)) if heavy else rng.choice((60, 68, 76))
            job(base, base, 1 if heavy else 0.125, 16 if heavy else 2, kv=rng.randint(30, 75))
    if f == 2:
        observations = 4 * W
        # Paired equal-length P and D; reserve a fixed last task to isolate busy energy.
        for j in range(n - 1):
            if j % 2 == 0:
                duration = rng.choice((100, 135, 165))
            c = 0.15 if j % 2 and j < int(0.8 * n) else 0.85
            job(duration, duration, c, 16 * (1 - c), kv=rng.randint(25, 70))
        lane_load = [0.0] * len(machines)
        for i, x in enumerate(jobs):
            lane_load[(i // 2) % len(machines)] += x.prefill.duration + x.decode.duration
        job(
            100,
            90,
            r=max(lane_load) + (120 if arrivals is None else arrivals.randrange(120, 181)),
            kv=45,
        )
    if f in (3, 4):
        observations = 9000
        for j in range(n):
            long = j < n // 10
            duration = rng.choice((4050, 4500, 4950)) if long else rng.choice((150, 180, 210))
            short = duration // 12 if long else 60
            if f == 3:
                job(short, duration, 0.60, 3, 0.25, 12.8, kv=rng.randint(30, 80))
            else:
                job(duration, short, 0.84, 12.8, 0.2, 4, kv=rng.randint(30, 80))
    if f in (5, 6):
        observations = 3 * W
        lanes = len(roles[0])
        dense = 6 * lanes
        for index in range(n):
            if index % 2 == 0:
                length = 300 if index < dense else rng.choice((210, 240, 300, 330))
                split = rng.randint(length // 3, 2 * length // 3)
                c = rng.choice((0.2, 0.8))
            resource = c if index % 2 == 0 else 1 - c
            job(split, length - split, resource, 16 * (1 - resource), kv=rng.randint(20, 85))
        for label, delay in (("concentrated", 0), ("split", 450), ("dispersed", 900)):
            ms: list[int] = []
            starts: list[float] = []
            clocks = [float(2 * W) for m in machines]
            for i, x in enumerate(jobs):
                if i < dense:
                    m = i // 6
                    ps: float = (i % 6 // 2) * 300 + (delay if m % 2 else 0)
                else:
                    m = lanes + ((i - dense) // 2) % (len(machines) - lanes)
                    ps = clocks[m]
                    if i % 2:
                        clocks[m] += x.prefill.duration + x.decode.duration
                ms.extend((m, m))
                starts.extend((ps, ps + x.prefill.duration))
            raw[label] = (ms, starts)
    if f in (7, 8):
        observations = 4 * W
        for j in range(n):
            job(
                rng.choice((100, 120, 140)),
                rng.choice((90, 110, 130)),
                0.6 if j % 2 else 0.4,
                16 * (0.4 if j % 2 else 0.6),
                kv=rng.randint(20, 80),
            )
    horizon = (
        max(x.release for x in jobs)
        + sum(x.prefill.duration + x.decode.duration + x.kv_delay for x in jobs)
        + 10 * W
    )
    regions = []
    for r in range(count):
        cut = 600 + 45 * r
        if f == 1:
            cut = 480 + 35 * r
        factor = 1 + 0.08 * r
        prices = (1.2, 0.65, 1.5)
        if f == 6:
            cut = W + 45 * r
            prices = (0.16, 2.4, 1.1)
        if f == 7:
            prices = (2.4, 0.16, 0.8)
        if f == 5:
            prices = (1.0, 1.02, 0.49)
        edge = cut + (570 if f == 6 else W)
        tariff = (
            Tariff(0, cut, prices[0] * factor),
            Tariff(cut, edge, prices[1] * factor),
            Tariff(edge, horizon, prices[2] * factor),
        )
        rate = (0.55 if f == 5 else 0.4) * (1 + 0.14 * r)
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
            clocks = [0.0] * len(machines)
            for j, x in enumerate(jobs):
                m = (j // 2) % len(machines)
                t = max(x.release, clocks[m])
                ms.extend((m, m))
                starts.extend((t, t + x.prefill.duration))
                if not (pack and j % 2 == 0 and j + 1 < int(0.8 * n)):
                    clocks[m] = t + 2 * x.prefill.duration
            plans[key] = (Genotype(tuple(ms), os), Schedule(tuple(starts)))
    if f in (3, 4):
        path = []
        for j in order:
            r = j % count
            a = p.eligible(2 * j, r)
            b = p.eligible(2 * j + 1, r)
            path.extend((a[j // count % len(a)], b[j // count % len(b)]))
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
        lanes = len(machines) if f == 7 else len(machines) - len(roles[-1])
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
            m = len(machines) - 1
            ms = [v % m for v in ms]
            # Give every background job a serial at-release feasible path.
            serial("background", ms, list(os))
            bg_g, bg = plans.pop("background")
            early = list(bg.starts)
            ms = list(bg_g.ms)
            ms[:2] = [m, m]
            early[:2] = [0, 1150]
            g = Genotype(tuple(ms), os)
            late = early.copy()
            late[0] = 600 + 45 * machines[m].region
            plans["early"] = (g, Schedule(tuple(early)))
            plans["right_shift"] = (g, Schedule(tuple(late)))
            waiting = [v + 600 for v in early]
            plans["delay_batch"] = (g, Schedule(tuple(waiting)))
        else:
            ends = [starts[2 * i + 1] + job.decode.duration for i, job in enumerate(jobs)]
            tail = sorted(range(n), key=ends.__getitem__)[-n // 10 :]
            elongated = starts.copy()
            for i in tail:
                elongated[2 * i] += 450
                elongated[2 * i + 1] += 450
            plans["compact"] = (g, Schedule(tuple(starts)))
            plans["elongated"] = (g, Schedule(tuple(elongated)))
    params = dict(
        family=f,
        jobs=n,
        seed=seed,
        region_count=count,
        roles=roles,
        observation_s=observations,
        template_revision=3,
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
