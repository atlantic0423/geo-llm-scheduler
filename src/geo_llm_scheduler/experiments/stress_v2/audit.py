"""Input-only structure descriptors and mathematical witnesses for the declared mechanisms."""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby
from statistics import median

from geo_llm_scheduler.domain.models import ProblemInstance

from .dev import CAPS
from .ledger import W


def _quantile(values: list[float], q: float) -> float:
    a = sorted(values)
    v = (len(a) - 1) * q
    return a[int(v)] + (v - int(v)) * (a[math.ceil(v)] - a[int(v)])


def features(p: ProblemInstance, params: dict, book: dict) -> dict:
    """Audit task-level paths, eligibility cut loads, compatibility and witness peak shape."""
    n = len(p.jobs)
    h = params["observation_s"]
    machines = p.instances
    counts = [
        [sum(m.region == r and k in m.phases for m in machines) for k in (0, 1)]
        for r in range(len(p.regions))
    ]
    assert all(reg.tariffs[-1].end >= h for reg in p.regions)
    topo = sum(a * b for a, b in counts)
    legal: list[dict] = []
    eligible: dict[int, set[int]] = {}
    co = []
    forced = optional = 0
    for i in range(n):
        by_region = []
        same = 0
        sc = [0, 0]
        eligible[2 * i] = set()
        eligible[2 * i + 1] = set()
        for r in range(len(p.regions)):
            prefill = p.eligible(2 * i, r)
            decode = p.eligible(2 * i + 1, r)
            by_region.append(len(prefill) * len(decode))
            same += len(set(prefill) & set(decode))
            sc[0] += len(prefill)
            sc[1] += len(decode)
            if prefill and decode:
                eligible[2 * i].update(prefill)
                eligible[2 * i + 1].update(decode)
        forced += int(same == 0)
        optional += int(0 < same < sum(by_region))
        co.append(same)
        legal.append(dict(regional=by_region, total=sum(by_region), cartesian=sc[0] * sc[1]))
    actual = (
        max(max(x["regional"]) for x in legal),
        max(x["total"] for x in legal),
        sum(x["total"] for x in legal) / n,
        topo,
        max(x["cartesian"] for x in legal),
    )
    assert (
        all(a <= b for a, b in zip(actual, CAPS, strict=True))
        and min(x["total"] for x in legal) > 0
    )
    pools = {
        "all": set(range(len(machines))),
        "P": {i for i, m in enumerate(machines) if 0 in m.phases},
        "D": {i for i, m in enumerate(machines) if 1 in m.phases},
    }
    rho = {}
    for name, pool in pools.items():
        ops = [p.profile(o) for o, allowed in eligible.items() if allowed <= pool]
        rho[name] = dict(
            machines=len(pool),
            unavoidable_ops=len(ops),
            compute=sum(q.duration * q.compute for q in ops) / len(pool) / h,
            vram=sum(q.duration * q.vram for q in ops) / sum(machines[m].vram for m in pool) / h,
        )
    # Also report stage-specific demand, without double-counting mixed machines.
    for k, name in enumerate(("P", "D")):
        ops = [p.profile(o) for o in range(k, 2 * n, 2)]
        pool = pools[name]
        rho[name]["stage_compute"] = sum(q.duration * q.compute for q in ops) / len(pool) / h
        rho[name]["stage_vram"] = (
            sum(q.duration * q.vram for q in ops) / sum(machines[m].vram for m in pool) / h
        )
    has: set[int] = set()
    matches: set[int] = set()
    overlap = 0.0
    pairs = 0
    for o in range(2 * n):
        a = p.profile(o)
        for u in range(o + 1, 2 * n):
            if o // 2 == u // 2:
                continue
            b = p.profile(u)
            if a.compute + b.compute > 1 + 1e-12 or not any(
                a.vram + b.vram <= machines[m].vram + 1e-10 for m in eligible[o] & eligible[u]
            ):
                continue
            pairs += 1
            has.update((o, u))
            if o in matches or u in matches:
                continue
            if (a.compute - a.vram / machines[0].vram) * (
                b.compute - b.vram / machines[0].vram
            ) < 0:
                overlap += min(a.duration, b.duration)
                matches.update((o, u))
    tariffs = []
    for reg in p.regions:
        slices = sorted(
            (t.price, max(0, min(t.end, h) - t.start)) for t in reg.tariffs if t.start < h
        )

        def weighted(q: float) -> float:
            area = 0.0
            for price, duration in slices:
                area += duration
                if area >= q * h:
                    return price
            return slices[-1][0]

        tariffs.append([weighted(q) for q in (0.1, 0.5, 0.9)])
    shapes = []
    for wins in book["windows"]:
        peak = max(wins)
        near = [v >= 0.99 * peak and peak > 0 for v in wins]
        shapes.append(
            dict(
                peak=peak,
                ties=sum(math.isclose(v, peak, rel_tol=1e-9, abs_tol=1e-9) for v in wins),
                near99_longest=max((sum(1 for _ in g) for k, g in groupby(near) if k), default=0),
            )
        )
    ks = [j.kv_delay / (j.prefill.duration + j.decode.duration) for j in p.jobs]
    return dict(
        paths=legal,
        limits_actual=actual,
        total_scores=sum(x["total"] for x in legal),
        duration_p_to_d=sum(j.prefill.duration for j in p.jobs)
        / sum(j.decode.duration for j in p.jobs),
        tail_job_work_share=(p.jobs[-1].prefill.duration + p.jobs[-1].decode.duration)
        / sum(j.prefill.duration + j.decode.duration for j in p.jobs),
        idle_to_active=machines[0].idle_kw / machines[0].active_kw,
        rho=rho,
        machines=len(machines),
        roles_per_region=counts,
        role_counts=dict(Counter(str(m.phases) for m in machines)),
        order_tie_sizes=sorted(Counter(j.release for j in p.jobs).values(), reverse=True),
        reachable_style0_os_lower_bound=str(
            math.prod(math.factorial(v) for v in Counter(j.release for j in p.jobs).values())
        ),
        exclusive_share=1 - len(has) / (2 * n),
        compatible_pairs=pairs,
        complementary_disjoint_overlap_s=overlap,
        complement_share=overlap / sum(p.profile(o).duration for o in range(2 * n)),
        kappa_quantiles=[_quantile(ks, q) for q in (0, 0.25, 0.5, 0.75, 1)],
        demand_rate_quantiles=[
            _quantile([r.demand_rate for r in p.regions], q) for q in (0, 0.25, 0.5, 0.75, 1)
        ],
        forced_kv_share=forced / n,
        optional_kv_share=optional / n,
        colocation_paths=co,
        price_time_quantiles=tariffs,
        peak_shape=shapes,
        demand_share=sum(book["demand"]) / book["bill"],
    )


def exclusion(f: int, p: ProblemInstance, b: dict) -> dict:
    """Certify disjoint route rectangles or every one-job relocation, allowing arbitrary retiming."""
    assert len(p.regions) == 2 and all(m.idle_kw == 0 and m.active_kw == 1 for m in p.instances)
    assert [m.phases for m in p.instances] == [(0, 1), (0,), (1,)]
    assert all(t.price == 3 for t in p.regions[0].tariffs)
    core_time = sum(j.prefill.duration + j.decode.duration for j in p.jobs)
    price = min(t.price for t in p.regions[1].tariffs)
    assert all(
        j.prefill.duration == j.decode.duration == 1800
        and j.prefill.compute == j.decode.compute == 1
        for j in p.jobs[:2]
    )
    rows = []
    if f == 9:
        for target in (0, 1, 3):
            x = b[f"signature_{target}"]
            for mask in range(4):
                if mask == target:
                    continue
                k = mask.bit_count()
                lb_flow = core_time + sum(p.jobs[i].kv_delay for i in (0, 1) if mask & (1 << i))
                # Exclusive gate jobs consume one kWh each on their selected route.
                # Other jobs can only add nonnegative area. A used gate area
                # also forces a full peak window because each stage spans 2W.
                lb_bill = (
                    (2 - k) * 3
                    + k * price
                    + (p.regions[0].demand_rate if k < 2 else 0)
                    + (p.regions[1].demand_rate if k else 0)
                )
                assert lb_flow > x["flow"] or lb_bill > x["bill"] + 1e-9, (
                    target,
                    mask,
                    lb_flow,
                    lb_bill,
                    x["bill"],
                )
                rows.append(
                    dict(
                        target=target,
                        alternative=mask,
                        flow_lb=lb_flow,
                        bill_lb=lb_bill,
                        flow_margin=lb_flow - x["flow"],
                        bill_margin=lb_bill - x["bill"],
                    )
                )
        return dict(
            result="PASS",
            claim="Three disjoint attainable upper rectangles; all alternative gate signatures excluded allowing arbitrary background routes and times.",
            rows=rows,
        )
    base = b["signature_0"]
    work = sum(p.profile(o).compute * p.profile(o).duration for o in range(p.operation_count))
    assert math.isclose(3 * work / 3600 + p.regions[0].demand_rate, base["bill"], abs_tol=1e-9)
    assert math.isclose(base["flow"], core_time)
    for i, j in enumerate(p.jobs):
        length = j.prefill.duration + j.decode.duration
        removed = j.prefill.compute * j.prefill.duration + j.decode.compute * j.decode.duration
        # A has at least one full-window exclusive gate after ANY one move.
        # B must run the two phases sequentially. At least half of a short
        # contiguous stage lies in one window, or it spans a whole window.
        peak_lb = min(1, max(j.prefill.duration, j.decode.duration) / (2 * W))
        bill = (
            3 * (work - removed) / 3600
            + p.regions[0].demand_rate
            + price * length / 3600
            + p.regions[1].demand_rate * peak_lb
        )
        flow = core_time + j.kv_delay
        assert bill > base["bill"] + 1e-9 and flow >= base["flow"]
        rows.append(
            dict(
                job=i,
                from_path=[0, 0],
                to_path=[1, 2],
                bill_lb=bill,
                flow_lb=flow,
                bill_margin=bill - base["bill"],
                flow_margin=flow - base["flow"],
            )
        )
    both = b["signature_3"]
    assert both["bill"] < base["bill"] and both["flow"] > base["flow"]
    return dict(
        result="PASS",
        claim="All jobs start on A; only legal other-region path is B(P-only,D-only). Each row excludes all retimings with this one route change.",
        moves=len(rows),
        joint_bill_gain=base["bill"] - both["bill"],
        rows=rows,
    )


def mechanism(f: int, p: ProblemInstance, books: dict) -> dict:
    """Check the directional claim of each standard family against its physical witnesses."""
    if f >= 9:
        proof = exclusion(f, p, books)
        concentrated = books["valley_concentrated"]
        dispersed = books["valley_dispersed"]
        assert concentrated["horizon"] == dispersed["horizon"]
        # The two schedules preserve B machine busy durations. Packing the
        # same area into the cheap window increases its mean power.
        assert concentrated["tou"] < dispersed["tou"]
        assert concentrated["demand"][1] > dispersed["demand"][1]
        proof["valley_conflict"] = dict(
            tou_saving=dispersed["tou"] - concentrated["tou"],
            extra_demand=concentrated["demand"][1] - dispersed["demand"][1],
            region=1,
        )
        return proof
    names = list(books)
    a, b = [books[k] for k in names[:2]]
    if f == 1:
        value = a["flow"] - b["flow"]
        assert value > 0
        return dict(
            flow_saved=value,
            per_job_saved=[
                a["starts"][2 * i + 1] - b["starts"][2 * i + 1] for i in range(len(p.jobs))
            ],
        )
    if f == 2:
        assert a["horizon"] == b["horizon"] and b["bill"] < a["bill"]
        return dict(
            equal_end=a["horizon"],
            tou_saved=a["tou"] - b["tou"],
            paired_busy_saving=(a["tou"] - b["tou"]) * 3600 / 0.95,
        )
    if f in (3, 4):

        def slack(book):
            ms = book["genotype"]["ms"]
            s = book["starts"]
            return [
                s[2 * i + 1]
                - s[2 * i]
                - j.prefill.duration
                - j.kv_delay * (ms[2 * i] != ms[2 * i + 1])
                for i, j in enumerate(p.jobs)
            ]

        sl = slack(a)
        assert max(sl) > 0 if f == 3 else min(sl) == 0
        comp = {}
        for key in ("colocated", "separated"):
            z = books[key]
            start = z["starts"]
            j = p.jobs[0]
            comp[key] = dict(
                path=z["genotype"]["ms"][:2],
                p_wait=start[0] - j.release,
                d_start=start[1],
                kv=j.kv_delay if key == "separated" else 0,
                end=start[1] + j.decode.duration,
            )
        shift = books["latest_same_decode"]["starts"][0] - books["colocated"]["starts"][0]
        assert shift > 0 if f == 3 else shift == 0
        assert books["latest_same_decode"]["flow"] == books["colocated"]["flow"]
        return dict(
            fixed_decode_right_shift_s=shift,
            slack_max=max(sl),
            slack_median=median(sl),
            zero_slack=sum(v == 0 for v in sl),
            routes=comp,
        )
    if f in (5, 6):
        u = max(a["windows"][0])
        v = max(b["windows"][0])
        assert u > v and a["horizon"] == b["horizon"]
        if f == 5:
            assert 0.1 <= (u - v) / u <= 0.35 and 0.4 <= sum(a["demand"]) / a["bill"] <= 0.75
        if f == 6:
            assert b["tou"] > a["tou"] and b["bill"] < a["bill"]
        return dict(
            peak_drop=(u - v) / u,
            extra_tou=b["tou"] - a["tou"],
            bill_saved=a["bill"] - b["bill"],
            extra_flow=b["flow"] - a["flow"],
        )
    if f == 7:
        assert b["flow"] == a["flow"] and b["bill"] < a["bill"]
        return dict(
            equal_flow=a["flow"],
            tou_saved=a["tou"] - b["tou"],
            batch_delay_cost=books["delay_batch"]["flow"] - a["flow"],
        )
    assert b["horizon"] - a["horizon"] == 450 and b["bill"] > a["bill"]
    return dict(
        tail_seconds=450,
        idle_tou_saved=450 * sum(m.idle_kw for m in p.instances) / 3600,
        bill_saved=b["bill"] - a["bill"],
    )
