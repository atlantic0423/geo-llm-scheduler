"""Evaluate physical floors on reloaded Dev inputs, then compare all three scales."""

from __future__ import annotations

from statistics import median

from geo_llm_scheduler.domain.models import ProblemInstance

from .audit import features
from .dev import CAPS


def inspect_input(p: ProblemInstance, params: dict, witness: dict, proof: dict) -> dict:
    """Calculate and enforce one G4 row from the serialized input and certified timing."""
    f = params["family"]
    h = params["observation_s"]
    m = features(p, params, witness)
    durations = sorted(j.prefill.duration + j.decode.duration for j in p.jobs)
    kv = [j.kv_delay for j in p.jobs]
    n = len(kv)
    index = (n - 1) * 0.1
    p10 = durations[int(index)] + (index % 1) * (durations[int(index) + 1] - durations[int(index)])
    per_region = [sum(x.region == r for x in p.instances) for r in range(len(p.regions))]
    split_choices = sum(
        any(a != b for a in p.eligible(2 * i, r) for b in p.eligible(2 * i + 1, r))
        for i in range(n)
        for r in range(len(p.regions))
    )
    schedules = [
        [(t.start, min(t.end, h), t.price) for t in region.tariffs if t.start < h]
        for region in p.regions
    ]
    prices = [v for table in schedules for _, _, v in table]
    ratio = max(prices) / min(prices)
    all_load = max(m["rho"]["all"][k] for k in ("compute", "vram"))
    bottleneck = all_load
    if f in (3, 4):
        bottleneck = max(
            m["rho"]["D" if f == 3 else "P"][k] for k in ("stage_compute", "stage_vram")
        )
    region_fees = [r.demand_rate for r in p.regions]
    # Measure simultaneous operations with opposite compute/VRAM orientation,
    # independently of the potential matching reported by the input audit.
    paired_time = 0.0
    for machine in range(len(p.instances)):
        events: list[tuple[float, int, float]] = []
        for op, assigned in enumerate(witness["genotype"]["ms"]):
            if machine != assigned:
                continue
            x = p.profile(op)
            start = witness["starts"][op]
            sign = x.compute - x.vram / p.instances[machine].vram
            events.extend(((start, 1, sign), (start + x.duration, -1, sign)))
        counts = [0, 0]
        prev = 0.0
        for time, step, sign in sorted(events):
            paired_time += (time - prev) * min(counts)
            prev = time
            if sign:
                counts[int(sign > 0)] += step
    real_overlap = paired_time / sum(durations)
    target = witness["demand"]
    active_demand = sum(
        max(0, d - r.demand_rate * per_region[k] * p.instances[0].idle_kw)
        for k, (r, d) in enumerate(zip(p.regions, target, strict=True))
    )
    distances = proof.get("signature_distances", [])
    gaps = proof.get("interval_gaps", [])
    core_fraction = proof.get("core_fraction", 0.0)
    blocked = proof.get("blocked_share", 0.0)
    gates = {
        "work": median(durations) >= 120
        and p10 >= (40 if f == 1 else 45)
        and durations[0] >= (40 if f == 1 else 45),
        "roadblocks": f != 1 or any(300 <= t <= 900 for t in durations),
        "regional_routes": 2 * sum(k >= 2 for k in per_region) >= len(per_region)
        and split_choices >= n,
        "v8": p.power_model.legacy
        and len({(x.idle_kw, x.active_kw, x.vram) for x in p.instances}) == 1
        and p.instances[0].idle_kw > 0,
        "kv": sum(x > 0 for x in kv) >= n / 2
        and all(x == 0 or ((90 <= x <= 450) if f >= 9 else (15 <= x <= 90)) for x in kv),
        "tou": min(map(len, schedules)) >= 3
        and all(len({x[2] for x in table}) >= 2 for table in schedules)
        and len({tuple(t) for t in schedules}) > 1
        and ratio >= 2
        and (f not in (6, 7, 9, 10) or 6 <= ratio <= 25),
        "demand": min(region_fees) > 0 and len(set(region_fees)) >= 2,
        "load": (
            1.15 <= bottleneck <= 1.55
            if f in (1, 3, 4)
            else all_load >= 0.25
            if f in (2, 5, 6, 7, 8)
            else all_load >= 0.20
        ),
        "concurrency": f not in (5, 6) or (m["exclusive_share"] <= 0.3 and real_overlap > 0),
        "paths": all(a <= b for a, b in zip(m["limits_actual"], CAPS, strict=True))
        and m["total_scores"] <= 40 * n,
        "coupled": f < 9
        or (
            0.30 <= core_fraction <= 0.50
            and all(90 <= durations[i] <= 900 for i in range(n))
            and min(m["complement_share"], real_overlap) >= 0.25
            and m["demand_share"] >= 0.20
            and active_demand / witness["bill"] >= 0.20
        ),
        "structure": f < 9
        or (
            min(distances, default=0) >= 0.25 and min(gaps, default=0) > 0
            if f == 9
            else blocked == 1 and proof["moves"] == n and proof["joint_bill_gain"] > 0
        ),
    }
    return dict(
        family=f,
        n=n,
        status="PASS" if all(gates.values()) else "FAIL",
        checks=gates,
        R=len(per_region),
        M=sum(per_region),
        per_region=per_region,
        median_work=median(durations),
        p10_work=p10,
        min_work=min(durations),
        max_work=max(durations),
        observation_s=h,
        idle_kw=p.instances[0].idle_kw,
        tou_segments=list(map(len, schedules)),
        price_ratio=ratio,
        kv_positive=sum(x > 0 for x in kv) / n,
        kv_median=median(kv),
        demand_rates=region_fees,
        complement=m["complement_share"],
        actual_complement=real_overlap,
        demand_share=m["demand_share"],
        dynamic_demand_share=active_demand / witness["bill"],
        rho_all=all_load,
        bottleneck=bottleneck,
        mean_paths=m["limits_actual"][2],
        exclusive_share=m["exclusive_share"],
        core_fraction=proof.get("core_fraction"),
        changed_fraction=min(distances, default=0.0) if f == 9 else proof.get("blocked_share"),
    )


def check_grid(rows: list[dict]) -> dict:
    """Reject incomplete grids, decreasing job sizes, fixed machines or drifting horizons."""
    groups = {}
    for f in range(1, 11):
        group = sorted((r for r in rows if r["family"] == f), key=lambda r: r["n"])
        assert [r["n"] for r in group] == [50, 100, 200]
        med = [r["median_work"] for r in group]
        counts = [r["M"] for r in group]
        ratio = max(med) / min(med)
        passed = (
            ratio <= 1.25
            and counts[0] < counts[1] < counts[2]
            and len({r["observation_s"] for r in group}) == 1
            and all(r["status"] == "PASS" for r in group)
        )
        groups[f] = dict(pass_all=passed, median_max_over_min=ratio, machines=counts)
    return dict(
        status="PASS" if all(g["pass_all"] for g in groups.values()) else "FAIL",
        passed=sum(r["status"] == "PASS" for r in rows),
        rows=rows,
        scale_checks=groups,
    )
