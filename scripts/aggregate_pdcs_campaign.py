"""Pair verified PDCS results with a common comparison frame and no certificate labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from typing import Any

CAPS = (1.05, 1.10, 1.50, 2.00)


def load(path: Path) -> Any:
    """Load a campaign manifest or hashed run."""
    return json.loads(path.read_bytes())


def hv(points: list[tuple[float, float]], low: list, span: list, ref: list) -> float:
    """Compute dominated area after normalization against a fixed reference."""
    xref, yref = ref
    ybest, area = yref, 0.
    for x, y in sorted({((x-low[0])/span[0],(y-low[1])/span[1]) for x,y in points}):
        if x >= xref or y >= ybest:
            continue
        area += (xref-x)*(ybest-y)
        ybest = y
    return area


def blocks(run: dict, base_flow: float) -> dict:
    """Measure discovery without requiring a withheld witness group or ground truth recall."""
    rows = [r for pulse in run["pulses"] for r in pulse["blocks"]]
    archive_ms = {sha256(json.dumps(v["ms"],separators=(",",":")).encode()).hexdigest()
                  for v in run["archive"]}
    candidates = [
        (r, [x for x in (r.get("objectives"), r.get("aligned_objectives")) if x is not None])
        for r in rows if r["outcome"] == "exact"
    ]
    hits = [(r, [x for x in points if x[1] < r["parent_objectives"][1]-1e-7])
            for r,points in candidates]
    savings = [(r, points) for r,points in hits if points]
    accepted = sum(bool(r.get("admitted") or r.get("aligned_admitted")) for r,_ in candidates)
    within = sum(any(x[0] <= base_flow*1.05+1e-7 for x in pts) for _,pts in savings)
    kept = sum(r["ms_id"] in archive_ms for r,_ in savings)
    return dict(block_candidates=len(rows), block_exact=len(candidates),
                size_histogram=json.dumps(dict(sorted(Counter(r["size"] for r in rows).items()))),
                blind_saving_hits=len(savings),
                blind_hit_rate=len(savings)/len(candidates) if candidates else None,
                blind_hits_cap_105=within, block_admissions=accepted,
                blind_hits_skeleton_survived=kept,
                proxy_deficit_prefixes=sum(r["prefix_deficits"] for r in rows),
                proxy_crossings=sum(r["crossed_proxy_barrier"] for r in rows))


def table(campaign: Path) -> list[dict]:
    """Validate identity, then compute paired metrics with base as throughput denominator."""
    manifest = load(campaign/"CAMPAIGN.json")
    configs = manifest["matrix"]
    expected = {(v["case"],v["regime"],v["seed"],v["arm"]):v for v in configs}
    groups = defaultdict(dict)
    for key,cfg in expected.items():
        path = campaign/"runs"/("__".join(map(str,key))+".json")
        if not path.exists():
            raise ValueError(f"Missing scheduled run {path.name}")
        doc = load(path)
        run = doc["result"]
        serialized = json.dumps(run,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        if doc["sha256"] != sha256(serialized).hexdigest() or run["config"] != cfg:
            raise ValueError(f"Invalid run digest or matrix mismatch {path.name}")
        groups[key[:3]][key[-1]] = run
    rows = []
    for (case, regime, seed), group in sorted(groups.items()):
        reference = group.get("base") or next(iter(group.values()))
        if any(r["initial_sha256"] != reference["initial_sha256"] or
               r["physical_frame"] != reference["physical_frame"] or
               r["initial_frame"] != reference["initial_frame"] or
               r["config"]["budget_s"] != reference["config"]["budget_s"]
               for r in group.values()):
            raise ValueError(f"Unmatched initialization, frame or budget for {case}, {regime}, {seed}")
        phys = reference["physical_frame"]
        initial = reference["initial_frame"]
        phys_span = [r-v for v,r in zip(phys["ideal"],phys["reference"],strict=True)]
        shared_flow = min(x[0] for x in reference["initial_front"])
        def rate(r):
            upper = r.get("spatial_cutoff_s", r["config"]["budget_s"]*.94)
            return r["upper_counts"]["evaluated_skeletons"]/upper
        base_rate = rate(group["base"]) if "base" in group else None
        for arm, r in sorted(group.items()):
            q = [(v["flow"], v["bill"]) for v in r["archive"]]
            cap_bills = {}
            for ratio in CAPS:
                name = f"bill_cap_{ratio:.2f}".replace(".","")
                cap_bills[name] = min((b for f,b in q if f <= shared_flow*ratio+1e-7), default=None)
            row = dict(case=case, regime=regime, seed=seed, arm=arm,
                       budget_s=r["config"]["budget_s"], wall_s=r["wall_s"],
                       initial_sha256=r["initial_sha256"], initialized=r["initialized"],
                       initial_s=r["initial_s"], shared_initial_min_flow=shared_flow,
                       hv_physical=hv(q,phys["ideal"],phys_span,[1.,1.]),
                       hv_initial=hv(q,initial["low"],initial["span"],initial["reference"]),
                       skeleton_per_s=rate(r),
                       throughput_retained=rate(r)/base_rate if base_rate else None,
                       pulses=len(r["pulses"]),
                       pulse_lp_s=sum(p["lp_seconds"] for p in r["pulses"]),
                       pulse_certified=sum(v["dual"] is not None for p in r["pulses"]
                                           for v in p["roots"]),
                       pulse_primal_admitted=sum(v["admitted"] for p in r["pulses"]
                                                 for v in p["roots"]),
                       t1_batches=(r["terminal"] or {}).get("batches",0),
                       lp_attempted=sum(bool(s["note"].get("solves")) for s in r["slots"]),
                       lp_certified=sum(s["cert"] is not None for s in r["slots"]),
                       exact_replays=r["verification"]["exact"], exact_errors=r["verification"]["errors"],
                       late=r["verification"]["late"], **cap_bills, **blocks(r,shared_flow))
            rows.append(row)
    return rows


def main() -> None:
    """Publish per-instance paired CSV and a compact machine-readable rollup."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    rows = table(args.campaign)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"PAIRED.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["regime"], r["arm"]].append(r)
    sums = ["exact_replays","exact_errors","late","pulses","pulse_certified","pulse_primal_admitted",
            "pulse_lp_s","t1_batches","lp_attempted","lp_certified","block_candidates","block_exact",
            "blind_saving_hits","blind_hits_cap_105","blind_hits_skeleton_survived","block_admissions",
            "proxy_deficit_prefixes","proxy_crossings"]
    totals = {}
    for (regime,arm), rs in sorted(groups.items()):
        throughput = [r["throughput_retained"] for r in rs if r["throughput_retained"] is not None]
        totals[f"{regime}/{arm}"] = dict(runs=len(rs),
            median_throughput_retained=median(throughput) if throughput else None,
            median_hv_physical=median(r["hv_physical"] for r in rs),
            median_hv_initial=median(r["hv_initial"] for r in rs),
            **{k:sum(r[k] for r in rs) for k in sums})
    (args.out/"SUMMARY.json").write_text(json.dumps(totals,indent=2)+"\n",encoding="utf-8")
    print(f"Aggregated {len(rows)} verified runs across {len(groups)} regime/arm pairs.")


if __name__ == "__main__":
    main()

