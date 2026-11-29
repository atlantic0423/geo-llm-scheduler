"""Real-load coupled blocks and analytic bounds under arbitrary feasible retiming."""

from __future__ import annotations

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

from .ledger import W

H = 14 * W
COL = (0, 1)


def _rates(f: int) -> tuple[Region, Region]:
    # Exactly ten complete cheap windows on A. All later time is billed at 8.
    regions = []
    for r in range(2):
        segments: list[Tariff] = []
        for b in range(15):
            price = (4.0 if b % 3 < 2 and b < 14 else 8.0) if r == 0 else (0.45, 0.85, 1.10)[b % 3]
            if segments and segments[-1].price == price:
                prev = segments.pop()
                segments.append(Tariff(prev.start, (b + 1) * W, price))
            else:
                segments.append(Tariff(b * W, (b + 1) * W, price))
        segments.append(Tariff(15 * W, 2_000_000, 8.0 if r == 0 else 0.9))
        regions.append(Region(str(r), tuple(segments), 4.0 if r == 0 else 1.5 if f == 9 else 7.5))
    return regions[0], regions[1]


def block_instance(
    f: int, n: int, rng: Random, arrivals: Random | None = None
) -> tuple[ProblemInstance, dict, list[int]]:
    """Construct fixed-horizon loads, paired on mixed A or phase-specific B machines."""
    wave = rng if arrivals is None else arrivals
    lanes = n // 50
    machines = tuple(
        ServingInstance(
            str(i),
            int(i >= lanes),
            16,
            0.12,
            1,
            COL if i < lanes else (0,) if i < 2 * lanes else (1,),
        )
        for i in range(3 * lanes)
    )
    jobs: list[Job] = []
    lane_ids = []
    core = []
    for block in range(5):
        t = 3 * W * block
        width = wave.choice((350, 360, 370))
        part = wave.choice((255, 265, 275))
        durations = (width, W - width, width, part, W - width - part)
        for slot, length in enumerate(durations):
            for lane in range(lanes):
                pre = round(length * rng.choice((0.46, 0.50, 0.54)))
                for c in (0.8, 0.2):
                    i = len(jobs)
                    if slot in (0, 2):
                        core.append(i)
                    jobs.append(
                        Job(
                            str(i),
                            t,
                            Profile(pre, c, 16 * (1 - c)),
                            Profile(length - pre, c, 16 * (1 - c)),
                            length * 0.4,
                        )
                    )
                    lane_ids.append(lane)
            t += length
    p = ProblemInstance(tuple(jobs), _rates(f), machines)
    os = tuple(i for i in range(n) for _ in COL)
    plans = {}

    def plan(label: str, moved: set[int], shifts: dict[int, float]) -> None:
        ms: list[int] = []
        starts: list[float] = []
        for i, j in enumerate(jobs):
            lane = lane_ids[i]
            split = i in moved
            ms.extend((lanes + lane, 2 * lanes + lane) if split else (lane, lane))
            ps = shifts.get(i, j.release)
            starts.extend((ps, ps + j.prefill.duration + split * j.kv_delay))
        plans[label] = (Genotype(tuple(ms), os), Schedule(tuple(starts)))

    plan("source", set(), {})
    plan("joint", set(core), {})
    plan("receiver", set(range(n)), {})
    if f == 10:
        # Six complementary pairs move through one B lane. Distinct P/D
        # windows bound the incremental peak without a longer batch horizon.
        shared_peak_jobs = [i for i in core if (i // 2) % lanes == 0][:12]
        source, timing = plans["source"]
        ms, starts = list(source.ms), list(timing.starts)
        for slot, i in enumerate(shared_peak_jobs):
            window = 2 * (slot // 2)
            ms[2 * i : 2 * i + 2] = [lanes, 2 * lanes]
            starts[2 * i : 2 * i + 2] = [window * W, (window + 1) * W]
        plans["shared_peak_12"] = (Genotype(tuple(ms), os), Schedule(tuple(starts)))
    # Take two entire complementary pairs. In the first plan the pairs use
    # different parts of the same cheap window, in the second only one does.
    first = [0, 1]
    second = [4 * lanes, 4 * lanes + 1]
    first_duration = jobs[0].prefill.duration + jobs[0].decode.duration
    for label, second_start in (
        ("valley_concentrated", 3 * W + first_duration),
        ("valley_dispersed", 4 * W),
    ):
        shifts: dict[int, float] = {
            **dict.fromkeys(first, 3 * W),
            **dict.fromkeys(second, second_start),
        }
        plan(label, set(shifts), shifts)
    return p, plans, core


def exclusion(f: int, p: ProblemInstance, books: dict) -> dict:
    """Bound the entire signature space by the work moved, or every one-job route."""
    n = len(p.jobs)
    jobs = p.jobs
    L = [j.prefill.duration + j.decode.duration for j in jobs]
    total = sum(L)
    end_lb = max(j.release + work for j, work in zip(jobs, L, strict=True))
    a, b = p.regions
    machines = p.instances
    ma = [m for m in machines if m.region == 0]
    mb = [m for m in machines if m.region == 1]
    idle = machines[0].idle_kw
    delta = 1 - idle
    assert len(p.regions) == 2 and all(m.active_kw == 1 and m.idle_kw == idle for m in machines)
    assert all(m.vram == 16 for m in machines)
    assert all(m.phases == COL for m in ma) and all(len(m.phases) == 1 for m in mb)
    assert all(
        abs(x.compute + x.vram / 16 - 1) < 1e-12 for j in jobs for x in (j.prefill, j.decode)
    )
    assert all(abs(j.kv_delay - 0.4 * work) < 1e-9 for j, work in zip(jobs, L, strict=True))
    cheap = min(t.price for t in a.tariffs)
    expensive = min(t.price for t in a.tariffs if t.price > cheap)
    bands = [t for t in a.tariffs if t.price == cheap]
    assert all(t.start % W == t.end % W == 0 and t.end <= end_lb for t in bands)
    seconds = sum(t.end - t.start for t in bands)
    assert a.demand_rate / seconds <= (expensive - cheap) / 3600
    bmin = min(t.price for t in b.tariffs)
    idle_cost = sum(
        len(pool)
        * idle
        * sum(max(0, min(t.end, end_lb) - t.start) * t.price / 3600 for t in reg.tariffs)
        for pool, reg in ((ma, a), (mb, b))
    )
    fixed = idle_cost + idle * (len(ma) * a.demand_rate + len(mb) * b.demand_rate)
    # At least half of all assigned stage-seconds are dynamic machine busy
    # seconds: simultaneously allocated (compute + normalized VRAM) <= 2.
    # Outside A's cheap bands, the price premium pays at least the lost
    # peak charge per unit area. Cheap windows are fully before the common
    # end lower bound, hence include their full always-on baseline.
    source_rate = delta * (cheap / 3600 + a.demand_rate / seconds)
    base = fixed + source_rate * total / 2
    assert abs(base - books["source"]["bill"]) < 1e-8 and books["source"]["flow"] == total
    core = [i for i in range(n) if machines[books["joint"]["genotype"]["ms"][2 * i]].region == 1]
    proof = dict(
        result="PASS",
        core_jobs=core,
        core_fraction=len(core) / n,
        common=dict(
            horizon_lb=end_lb,
            work_s=total,
            idle_tou_lb=idle_cost,
            idle_bill_floor=fixed,
            source_dynamic_rate=source_rate,
            cheap_window_seconds=seconds,
            source_tight_bill=base,
            destination_min_price=bmin,
        ),
    )
    if f == 9:
        # x is the share of total stage work assigned to B, including ALL jobs.
        # Each moved request pays exactly 0.4*L KV on B, independently of MS/OS.
        slope = (source_rate - delta * bmin / 3600) * total / 2
        rows = []
        for key in ("source", "joint", "receiver"):
            book = books[key]
            moved = {i for i in range(n) if machines[book["genotype"]["ms"][2 * i]].region == 1}
            x = sum(L[i] for i in moved) / total
            lower = max(0.0, (base - book["bill"]) / slope)
            upper = min(1.0, (book["flow"] - total) / (0.4 * total))
            assert lower - 1e-10 <= x <= upper + 1e-10
            rows.append(
                dict(
                    target=key,
                    weighted_migration_interval=[lower, upper],
                    share=x,
                    job_ids=sorted(moved),
                    flow=book["flow"],
                    bill=book["bill"],
                )
            )
        gaps = [
            v["weighted_migration_interval"][0] - u["weighted_migration_interval"][1]
            for u, v in zip(rows, rows[1:])
        ]
        distances = [
            len(set(u["job_ids"]) ^ set(v["job_ids"])) / n
            for i, u in enumerate(rows)
            for v in rows[i + 1 :]
        ]
        assert min(gaps) > 1e-6 and min(distances) >= 0.25
        proof.update(
            rows=rows,
            interval_gaps=gaps,
            signature_distances=distances,
            flow_lb="total_work + 0.4*total_work*x",
            bill_lb_intercept=base,
            bill_lb_negative_slope=slope,
        )
    else:
        for resource, capacity in (("compute", 1.0), ("vram", 16.0)):
            used = sum(
                getattr(x, resource) * x.duration / capacity
                for j in jobs
                for x in (j.prefill, j.decode)
            )
            assert abs(used - total / 2) < 1e-7
        rows = []
        for i, (j, length) in enumerate(zip(jobs, L, strict=True)):
            # In the original paired placement both resource integrals are
            # tight. Removing one task frees at most its smaller of the two
            # normalized resource integrals from the max-resource lower bound.
            freed = min(
                sum(x.duration * x.compute for x in (j.prefill, j.decode)),
                sum(x.duration * x.vram / 16 for x in (j.prefill, j.decode)),
            )
            saving = source_rate * freed - delta * bmin * length / 3600
            # Let z be the time beyond the common end lower bound (aligned
            # with a window boundary). At most z seconds of this sequential
            # job can be hidden there. Its two stages otherwise intersect
            # at most four full windows. Charge extra idle energy for z.
            assert end_lb % W == 0 and max(j.prefill.duration, j.decode.duration) <= W
            tail_price = min(t.price for t in a.tariffs if t.end > end_lb)
            # If less than a full Prefill is before H, all KV time also
            # follows H. Otherwise at least Prefill's area is in full windows.
            tariff_tail_b = min(t.price for t in b.tariffs if t.end > end_lb)
            idle_per_second = idle * (len(ma) * tail_price + len(mb) * tariff_tail_b) / 3600
            window_rate = b.demand_rate * delta / (4 * W)
            entry = min(
                j.prefill.duration * window_rate,
                (length + j.kv_delay) * min(idle_per_second, window_rate),
            )
            margin = entry - saving
            assert margin > 1e-8
            rows.append(
                dict(
                    job=i,
                    source_saving_upper=saving,
                    entry_plus_tail_lower=entry,
                    source_area_reduction_upper=freed,
                    bill_margin=margin,
                    flow_margin=j.kv_delay,
                    bill_lb=base + margin,
                    flow_lb=total + j.kv_delay,
                    to_paths=len(p.eligible(2 * i, 1)) * len(p.eligible(2 * i + 1, 1)),
                )
            )
        gain = base - books["joint"]["bill"]
        assert gain > 0
        threshold = min(r["entry_plus_tail_lower"] for r in rows)
        max_saving = max(r["source_saving_upper"] for r in rows)
        compact = books["shared_peak_12"]
        compact_ids = [i for i in core if machines[compact["genotype"]["ms"][2 * i]].region == 1]
        assert len(compact_ids) == 12
        assert compact["horizon"] == books["source"]["horizon"]
        assert compact["demand"][1] > books["source"]["demand"][1]
        compact_gain = base - compact["bill"]
        assert compact_gain > 0
        block_saving = sum(rows[i]["source_saving_upper"] for i in compact_ids)
        assert max_saving < threshold < block_saving
        proof.update(
            uniform_D=threshold,
            max_single_q=max_saving,
            block_sum_q=block_saving,
            compact_joint_jobs=compact_ids,
            compact_joint_bill_gain=compact_gain,
            rows=rows,
            moves=n,
            legal_moves=sum(x["to_paths"] for x in rows),
            joint_bill_gain=gain,
            blocked_share=1.0,
        )
    c, d = books["valley_concentrated"], books["valley_dispersed"]
    assert c["horizon"] == d["horizon"] and c["tou"] < d["tou"] and c["demand"][1] > d["demand"][1]
    proof["valley_conflict"] = dict(
        tou_saving=d["tou"] - c["tou"], extra_demand=c["demand"][1] - d["demand"][1]
    )
    return proof
